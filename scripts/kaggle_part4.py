"""Part 4 on Kaggle, driven from the Mac (free T4 x2, 30 GB of memory: enough for Claude's rounds on GPT-3 Small).

    python scripts/kaggle_part4.py code                 # pack the code and put it on Kaggle (private dataset)
    python scripts/kaggle_part4.py push smoke           # send a session: smoke | lr | practice | test_a | test_b
    python scripts/kaggle_part4.py status               # is the session still running?
    python scripts/kaggle_part4.py pull                 # fetch a finished session's results into runs/ (the app shows them)

One private script notebook (huggingface12/tawsp-part4) runs every session, so the Claude token is attached to it once
(kaggle.com: the notebook > Add-ons > Secrets > CLAUDE_CODE_OAUTH_TOKEN). Each session is a plan for
scripts/kaggle_session.py: commands per GPU, run side by side, stopped cleanly before Kaggle's 12-hour limit. The code
travels as part4_code.zip.bin (.bin so Kaggle keeps the archive whole). Reports are built here on the Mac after `pull`.
Sessions never run Claude and the jump rule at the same moment: together they would not fit in 30 GB.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import drive_sync  # noqa: E402

USER = "huggingface12"
CODE_DS = f"{USER}/tawsp-part4-code"
# The owner's own private dataset with one file, claude_token.txt (made by them on kaggle.com; never downloaded here).
# Kaggle does not pass a notebook's Secrets to runs sent through the API, so Claude's sessions read the token there.
SECRET_DS = f"{USER}/tawsp-part4-secret"
SLUG = "tawsp-part4"
C = "configs/gpt3s_part4_t4.json"
KDIR = ROOT / "dist" / "kaggle"


def kaggle(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["uvx", "--with", "six", "kaggle", *args], cwd=ROOT, check=check, text=True,
                          capture_output=capture)


def settings() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from tawsp.config import Config

    c = Config.load(ROOT / C)
    name = c.study.name
    return {"name": name, "lr": repr(c.optim.lr), "pseed": c.study.pilot_seeds[0], "seeds": c.study.eval_seeds,
            "lock": f"protocol/frozen_protocol_{name.removeprefix('gpt3s_')}.json", "grid": [repr(x) for x in c.study.lr_grid]}


def plans() -> dict[str, dict]:
    s = settings()
    name, lr, ps, lock = s["name"], s["lr"], s["pseed"], s["lock"]
    seeds = ",".join(str(x) for x in s["seeds"])
    part = f"PART4_CFG={C} bash scripts/part4.sh"
    plain = lambda r: (f"tawsp run --config {C} --set study.name={name}_lr/lr_{r} --set optim.lr={r} "  # noqa: E731
                       f"--condition adamw --seed {ps}")
    practice = lambda cond: f"tawsp study --config {C} --set study.name={name}_practice --seeds {ps} --conditions {cond}"  # noqa: E731
    test = lambda conds: f"tawsp study --config {C} --protocol {lock} --seeds {seeds} --conditions {conds}"  # noqa: E731
    redo = (f"tawsp study --config {C} --set editor.effort=xhigh --allow-unfrozen --seeds {seeds} "  # see test_b
            "--conditions claude_steer --out-root runs/part4_rerun_fix_xhigh")
    data = [f"STAGES=data {part}"]
    return {
        # one real Claude round at full model size: the token, the tools, and how much memory a round needs here
        "smoke": {"budget_hours": 1, "needs_claude": True, "first": data, "lanes": [[f"STAGES=smoke {part}"]]},
        # the learning-rate check, if Colab cannot finish it: three plain AdamW runs over the two GPUs
        "lr": {"budget_hours": 11, "needs_claude": False, "first": data,
               "lanes": [[plain(s["grid"][1]), plain(s["grid"][0])], [plain(s["grid"][2])]]},
        # practice seed: Claude, then the rule (never with Claude), on GPU 0; plain AdamW at the chosen rate is the lr
        # check's run (runs/<study>_lr/lr_<lr>), so it is not run again (pulling a rerun would overwrite it)
        "practice": {"budget_hours": 11, "needs_claude": True, "first": data,
                     "lanes": [[practice("claude_steer"), practice("rule_steer")]]},
        # the test seed, first half: Claude, with plain AdamW at 1 and 1.5 times the length beside it
        "test_a": {"budget_hours": 11, "needs_claude": True, "first": data,
                   "lanes": [[test("claude_steer")], [test("adamw"), test("adamw_x1.5")]]},
        # second half: the rule, with plain AdamW at twice the length beside it. First on GPU 0, Claude again on the
        # test seed, asked for by the owner after seeing the locked run's result (Nov 27), with two changes: the
        # weight-path fix (in test_a the path tool had no path in four of seven rounds) and effort xhigh instead of the
        # locked high. A changed setting cannot pass the lock check, so this one run goes without it (--allow-unfrozen),
        # to its own folder; the locked test's Claude run stays as it was. See
        # protocol/frozen_protocol_part4_t4_changes_after_lock.md.
        "test_b": {"budget_hours": 11, "needs_claude": True, "first": data,
                   "lanes": [[redo, test("rule_steer")], [test("adamw_x2")]]},
    }


def cmd_code() -> None:
    subprocess.run(["bash", "scripts/bundle_part4.sh"], cwd=ROOT, check=True)
    d = KDIR / "tawsp-part4-code"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "dist" / "part4_code.zip", d / "part4_code.zip.bin")
    sha = hashlib.sha256((d / "part4_code.zip.bin").read_bytes()).hexdigest()
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "tawsp-part4-code", "id": CODE_DS,
                                                         "licenses": [{"name": "unknown"}]}, indent=1))
    exists = kaggle("datasets", "status", CODE_DS, check=False, capture=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(d), "-m", f"code {sha[:12]} {time.strftime('%Y-%m-%d %H:%M')}")
    else:
        kaggle("datasets", "create", "-p", str(d))  # private unless --public is given
    for _ in range(60):  # a new version takes a minute to be ready; a session must not start on the old one
        st = kaggle("datasets", "status", CODE_DS, check=False, capture=True).stdout.strip()
        if "ready" in st.lower():
            break
        time.sleep(5)
    print(f"code on Kaggle: {CODE_DS}, sha256 {sha[:12]} ({st})")


def secret_exists() -> bool:
    return kaggle("datasets", "status", SECRET_DS, check=False, capture=True).returncode == 0


def cmd_push(name: str) -> None:
    plan = {"name": name, **plans()[name]}
    if plan.get("needs_claude") and not secret_exists():
        print(f"note: {SECRET_DS} does not exist yet, so this session will stop at the Claude token step")
    d = KDIR / SLUG
    d.mkdir(parents=True, exist_ok=True)
    (d / "session.py").write_text(
        f"# TA-WSP Part 4 on Kaggle: session {name!r} (written by scripts/kaggle_part4.py on the Mac)\n"
        f"PLAN = {json.dumps(plan)!r}\n"
        "import glob, hashlib, os, subprocess, sys, zipfile\n"
        "z = sorted(glob.glob('/kaggle/input/**/part4_code.zip.bin', recursive=True))\n"
        "assert z, 'the code dataset (tawsp-part4-code) is not attached'\n"
        "print('code:', z[0], hashlib.sha256(open(z[0], 'rb').read()).hexdigest()[:12], flush=True)\n"
        "dst = '/kaggle/temp/tawsp'\n"
        "os.makedirs(dst, exist_ok=True)\n"
        "zipfile.ZipFile(z[0]).extractall(dst)\n"
        "os.chdir(dst)\n"
        "sys.exit(subprocess.call([sys.executable, 'scripts/kaggle_session.py', PLAN]))\n")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{SLUG}", "title": SLUG, "code_file": "session.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [CODE_DS] + ([SECRET_DS] if plan.get("needs_claude") and secret_exists() else []),
        "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}, indent=1))
    kaggle("kernels", "push", "-p", str(d))
    print(f"sent session {name!r}: https://www.kaggle.com/code/{USER}/{SLUG}")
    for i, lane in enumerate(plan["lanes"]):
        for c in lane:
            print(f"  GPU {i}: {c}")


def cmd_status() -> None:
    kaggle("kernels", "status", f"{USER}/{SLUG}")


def cmd_pull() -> None:
    out = ROOT / "dist" / "kaggle_out" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{SLUG}", "-p", str(out))
    got = out / "tawsp_out"
    if not got.exists():
        print(f"no results in the output yet ({out}); the session's log is there")
        return
    n = drive_sync.restore(got, ROOT)
    print(f"{n} files into runs/ and protocol/")
    s = got / "SESSION.json"
    if s.exists():
        j = json.loads(s.read_text())
        print(f"session {j['plan'].get('name')}: {j['hours']} h; largest run used {j['peak_memory_gb_of_a_run']} GB of {j['memory_gb']} GB")
        for row in j["log"]:
            print("  ", row["status"], "|", row.get("hours", ""), "h |", row["cmd"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["code"]:
        cmd_code()
    elif a[:1] == ["push"] and len(a) == 2 and a[1] in plans():
        cmd_push(a[1])
    elif a[:1] == ["status"]:
        cmd_status()
    elif a[:1] == ["pull"]:
        cmd_pull()
    else:
        sys.exit(__doc__)
