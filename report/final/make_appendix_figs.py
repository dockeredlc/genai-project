"""Make the UI screenshots for the report's appendix (section J). The story diagrams (G, H) are drawn in LaTeX
from story_data.tex instead; see make_story_data.py and appendix_story.tex.

    python3 report/final/make_appendix_figs.py

Starts our own UI (tawsp ui) on a spare port from a temporary folder (so the plan view and team
   sync stay off, and a copy of the config is used), opens two finished rounds, screenshots them at 2x, crops the
   panels and stops the server. The UI only reads the run files.

Output: report/final/appendix_figs/*.pdf and *.png.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "appendix_figs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def chrome(*args):
    subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", *args], check=True, capture_output=True, timeout=180)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def ui(tmp: Path):
    cfg = tmp / "wt2_part3.json"
    shutil.copy(ROOT / "configs/wt2_part3.json", cfg)
    port = free_port()
    env = {**os.environ, "TAWSP_NO_TEAM_LIVE": "1", "PYTHONPATH": str(ROOT / "src")}
    py = ROOT / ".venv/bin/python"
    srv = subprocess.Popen([str(py if py.exists() else sys.executable), "-m", "tawsp.cli", "ui", "--config", str(cfg),
                            "--runs", str(ROOT / "runs"), "--protocol", str(ROOT / "protocol/frozen_protocol.json"),
                            "--port", str(port), "--no-browser"], cwd=tmp, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        shots = {"p3": "wt2_part3/claude_steer/seed_6/rounds/step_250", "p1": "wt2_main/tawsp/seed_1/rounds/step_1000"}
        for key, rid in shots.items():
            chrome("--force-device-scale-factor=2", "--window-size=1400,6000", "--virtual-time-budget=20000",
                   f"--screenshot={tmp / (key + '.png')}", f"http://127.0.0.1:{port}/full#round={rid}")
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    p3, p1 = (Image.open(tmp / f"{k}.png").convert("RGB") for k in ("p3", "p1"))
    spans3, spans1 = panels(p3), panels(p1)
    x0, x1 = 2 * 288, 2 * 926
    crop = lambda im, y0, y1, a=x0, b=x1: im.crop((a, y0, b, y1))
    # Part 3 round: header (title down to the stats cards), the run so far, the model map, the transcript
    crop(p3, 2 * 75, spans3[0][1] + 12).save(OUT / "ui_p3_header.png")
    crop(p3, spans3[1][0] - 12, spans3[1][1] + 12).save(OUT / "ui_p3_run.png")
    crop(p3, spans3[2][0] - 12, spans3[2][1] + 12).save(OUT / "ui_p3_map.png")
    tr = crop(p3, 2 * 60, 2 * 2470, 2 * 932, 2 * 1400)
    cut = suggestion_top(tr)
    tr.crop((0, 0, tr.width, cut)).save(OUT / "ui_p3_tools.png")
    tr.crop((0, cut, tr.width, tr.height)).save(OUT / "ui_p3_push.png")
    # Part 1 round: what happened, and which edit survives (chart and verdict)
    crop(p1, 2 * 60, spans1[1][0] + 2 * 600).save(OUT / "ui_p1_round.png")


def panels(im):
    """White panel spans down the middle column (x = 300 CSS px)."""
    col = np.asarray(im)[:, 600, :].astype(int)
    white = col.min(axis=1) >= 250
    spans, start = [], None
    for y, w in enumerate(white):
        if w and start is None:
            start = y
        elif not w and start is not None:
            if y - start > 120:
                spans.append((start, y))
            start = None
    return spans


def suggestion_top(tr):
    """Row where the 'Suggestion submitted' card starts: the first row with its pink badge, a little above it."""
    a = np.asarray(tr)[:, :320, :].astype(int)
    pink = (a[..., 0] > 200) & (a[..., 1] < 130) & (a[..., 2] > 90)
    rows = np.where(pink.sum(axis=1) > 6)[0]
    if not len(rows):
        sys.exit("could not find the 'Suggestion submitted' card in the transcript")
    return max(int(rows[0]) - 40, 0)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        ui(Path(d))
    for f in sorted(OUT.iterdir()):
        print(f.name, f.stat().st_size)
