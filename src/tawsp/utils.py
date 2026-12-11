"""Small shared helpers: seeding, devices, hashing, atomic JSON I/O, timing."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

# --------------------------------------------------------------------------- seeds


def derive_seed(*keys: Any) -> int:
    """Deterministic 63-bit seed from an arbitrary key path.

    Every random stream in the project is a pure function of a key path such as
    ``(run_seed, "dropout", step)``. That is what lets two training branches that
    start from the same state receive identical minibatches and dropout masks,
    without having to thread RNG objects through the code.
    """
    digest = hashlib.sha256("|".join(repr(k) for k in keys).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def np_rng(*keys: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(*keys))


def torch_gen(*keys: Any) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(derive_seed(*keys))
    return g


def seed_all(seed: int) -> None:
    """Seeds python, numpy and every torch device generator."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators


# --------------------------------------------------------------------------- devices


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def sync(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def configure_determinism(enabled: bool = True, fast_matmul: bool = False) -> None:
    """Best-effort bitwise determinism (exact on CPU; CUDA with deterministic kernels).

    MPS has no deterministic-algorithms switch; ``tawsp selftest`` measures the
    residual nondeterminism on the actual device so it can be reported. ``fast_matmul``
    (Part 4, bfloat16 training on a GPU) lets the remaining float32 products use TF32.
    """
    torch.backends.cuda.matmul.allow_tf32 = fast_matmul
    torch.backends.cudnn.allow_tf32 = fast_matmul
    torch.set_float32_matmul_precision("high" if fast_matmul else "highest")
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


class DeviceTimer:
    """Wall-clock timer that synchronizes the device at both ends."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.seconds = 0.0

    def __enter__(self) -> "DeviceTimer":
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        sync(self.device)
        self.seconds = time.perf_counter() - self._t0


# --------------------------------------------------------------------------- hashing / json


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def finite_or_none(x: float) -> float | None:
    return None if (x is None or not math.isfinite(x)) else float(x)


def write_json(path: str | Path, obj: Any, indent: int | None = 2) -> None:
    """Atomic JSON write (temp file + rename) so crashes never leave half files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=indent, default=_json_default, allow_nan=True)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def read_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def append_jsonl(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")


def read_jsonl(path: str | Path) -> list[Any]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def release_memory() -> None:
    """Give memory freed by a round or a checkpoint back to the machine. On Linux, glibc keeps freed blocks for the
    process to reuse unless asked (malloc_trim), so a run that once needed a lot stays big. On Kaggle's 31 GB, a Claude
    round followed by a checkpoint was enough to get GPT-3 Small killed (Nov 26). Changes no number in a run."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def memory_text() -> str | None:
    """This process's memory in one line: '9.8 GB now, 21.3 GB at most so far (the machine has 31 GB)'. Linux only
    (None elsewhere)."""
    import re

    try:
        status, meminfo = Path("/proc/self/status").read_text(), Path("/proc/meminfo").read_text()
    except OSError:
        return None

    def gb(text: str, key: str) -> float | None:
        m = re.search(rf"^{key}:\s+(\d+) kB", text, re.M)
        return int(m.group(1)) / 2**20 if m else None

    now, peak, total = gb(status, "VmRSS"), gb(status, "VmHWM"), gb(meminfo, "MemTotal")
    if now is None or peak is None or total is None:
        return None
    return f"{now:.1f} GB now, {peak:.1f} GB at most so far (the machine has {total:.0f} GB)"


# --------------------------------------------------------------------------- provenance


def package_root() -> Path:
    return Path(__file__).resolve().parent


def code_fingerprint() -> str:
    """SHA-256 over every source file of the package (the code version stamp)."""
    h = hashlib.sha256()
    root = package_root()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def env_info(device: torch.device | str | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "code_fingerprint": code_fingerprint(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if device is not None:
        dev = torch.device(device)
        info["device"] = str(dev)
        if dev.type == "cuda":
            info["device_name"] = torch.cuda.get_device_name(dev)
        elif dev.type == "mps":
            info["device_name"] = f"Apple MPS ({platform.processor() or platform.machine()})"
        else:
            info["device_name"] = platform.processor() or platform.machine()
            info["torch_threads"] = torch.get_num_threads()
    return info


@contextlib.contextmanager
def eval_mode(module: torch.nn.Module) -> Iterator[None]:
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def parse_seed_list(text: str) -> list[int]:
    """'1-5' -> [1,2,3,4,5]; '1,3,9' -> [1,3,9]."""
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1) if not part.startswith("-") else (part, part)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out
