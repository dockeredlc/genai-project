"""Part 4 live from Kaggle (src/tawsp/ui/kaggle_live.py) and the session's full-text printing (scripts/kaggle_session.py)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

from tawsp.ui import kaggle_live as K

ROOT = Path(__file__).resolve().parents[1]

# real lines from the practice session's log (Nov 26), as the Kaggle CLI streams them (double-encoded)
RAW = """code: /kaggle/input/datasets/huggingface12/tawsp-part4-code/part4_code.zip.bin c227b28049e3
22:53:36 session practice: budget 11 h, 31 GB of memory
22:54:21 [GPU 0] start: tawsp study --config configs/gpt3s_part4_t4.json --set study.name=gpt3s_part4_t4_practice --seeds 301 --conditions claude_steer
[GPU 0] 23:09:13 [Claude, pushes kept (Part 3) Â· seed 301] update 200 of 2,000 Â· perplexity 543.6 on held-out text (lower is better) Â· 14m34s so far, about 2h11m left
[GPU 0] 23:12:41 [Claude, pushes kept (Part 3) Â· seed 301] update 250 of 2,000 Â· perplexity 466.2 on held-out text (lower is better) Â· 18m02s so far, about 2h06m left
[GPU 0] 23:13:12 [Claude, pushes kept (Part 3) Â· seed 301] push round 1 of 7 at update 250: llm pushes or passes; a push is kept, with no judge and no undo
[GPU 0] 23:14:00 [Claude 0m00s] push round at update 250 of 2000, seed 301 Â· editor: Claude claude-opus-5-5 (high) Â· one push or a pass
[GPU 0] 23:14:20 [Claude 0m19s] get_path â\u0086\u0092 error: not enough path yet
[GPU 0] 23:14:57 [Claude 0m57s] Claude is thinking: The update norms are large relative to the weights.
[GPU 0] 23:20:56 [Claude 6m56s] Claude says: I applied one push this round: I built a previous-token attention head in layer 0.
[GPU 0] 23:20:56 [Claude 6m56s] editor finished (done) after 6m56s: a push, applied and kept (no judge)
[GPU 0] 23:21:01 [push] update 250: llm pushed 5 matrices, the largest change 76.5% of its matrix's size; kept (no judge, no undo)
[GPU 0] 23:21:14 [Claude, pushes kept (Part 3) Â· seed 301] update 250 of 2,000 Â· perplexity 499.9 on held-out text (lower is better) Â· 26m35s so far, about 3h06m left
[GPU 0] 23:25:23 [Claude, pushes kept (Part 3) Â· seed 301] update 300 of 2,000 Â· perplexity 374.2 on held-out text (lower is better) Â· 30m44s so far, about 2h54m left
[GPU 0] 23:28:52 [watcher] update 350: training loss 5.7764, -0.3898 since the push at update 250 (alarm level 0.08): fine"""

# plain AdamW on seed 301 from the learning-rate check (selection-text perplexity)
PLAIN = [[0, 57042.3], [50, 1218.4], [100, 796.3], [150, 640.2], [200, 544.1], [250, 474.6], [300, 413.2], [350, 366.2],
         [400, 320.2], [450, 285.0], [500, 250.9]]


def _lines() -> list[str]:
    return [K.fix_text(ln) for ln in RAW.splitlines()]


def test_fix_text_undoes_the_double_encoding() -> None:
    assert K.fix_text("seed 301 Â· update") == "seed 301 · update"
    assert K.fix_text("get_path â\u0086\u0092 error") == "get_path → error"
    assert K.fix_text("plain ascii") == "plain ascii"
    assert K.fix_text("already right · →") == "already right · →"  # not double-encoded: left alone


def test_parse_reads_curves_pushes_watcher_and_rounds() -> None:
    v = K.parse(_lines())
    assert v["session"] == "practice" and v["over"] is None
    (r,) = v["runs"]
    assert (r["cond"], r["seed"], r["gpu"], r["total"], r["label"]) == ("claude_steer", 301, 0, 2000, "Claude")
    assert r["points"] == [[200, 543.6], [250, 466.2], [250, 499.9], [300, 374.2]]  # before and after the push at 250
    assert r["pushes"] == [{"u": 250, "kind": "push", "n": 5, "largest": 76.5, "t": r["pushes"][0]["t"]}]
    assert r["watch"][0]["u"] == 350 and r["watch"][0]["rise"] == -0.3898 and r["watch"][0]["fine"]
    (rnd,) = r["rounds"]
    assert (rnd["k"], rnd["of"], rnd["u"], rnd["wall"], rnd["status"], rnd["full"]) == (1, 7, 250, "6m56s", "done", False)
    assert rnd["result"]["kind"] == "push"
    assert [e["kind"] for e in rnd["events"]] == ["tool", "think", "says"]
    assert rnd["events"][0]["text"].startswith("get_path → error")
    assert rnd["events"][1]["text"] == "The update norms are large relative to the weights."


def test_compare_gives_the_lead_in_percent_and_updates() -> None:
    (r,) = K.parse(_lines())["runs"]
    c = K.compare(r, PLAIN, True)
    ld = c["lead"]
    assert ld["u"] == 300 and ld["plain_ppl"] == 413.2
    assert abs(ld["pct_lower"] - (413.2 - 374.2) / 413.2 * 100) < 0.01
    # plain AdamW reached 374.2 between update 300 (413.2) and 350 (366.2), log-linearly
    want = 300 + (math.log(413.2) - math.log(374.2)) / (math.log(413.2) - math.log(366.2)) * 50
    assert ld["ahead"] == round(want - 300)
    # before the first push the runs were already a few updates apart (run-to-run noise)
    want0 = 250 + (math.log(474.6) - math.log(466.2)) / (math.log(474.6) - math.log(413.2)) * 50
    assert ld["before_first_push"] == {"u": 250, "ahead": round(want0 - 250)}
    assert [g[0] for g in c["gap"]] == [200, 250, 250, 300]
    assert c["gap"][-1][1] == round(ld["pct_lower"], 2)


def test_compare_behind_and_never_reached() -> None:
    r = {"points": [[300, 450.0]], "pushes": []}
    ld = K.compare(r, PLAIN, True)["lead"]
    assert ld["pct_lower"] < 0 and ld["ahead"] < 0  # plain AdamW was this good earlier: behind
    r = {"points": [[500, 100.0]], "pushes": []}
    ld = K.compare(r, PLAIN, True)["lead"]
    assert ld["ahead"] is None and ld["plain_never"]


def _session_module():
    spec = importlib.util.spec_from_file_location("kaggle_session_t", ROOT / "scripts" / "kaggle_session.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def test_session_prints_live_events_in_full_and_the_app_uses_them(tmp_path, monkeypatch, capsys) -> None:
    ks = _session_module()
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "runs" / "gpt3s_part4_t4" / "claude_steer" / "seed_11" / "rounds" / "step_250" / "live.jsonl"
    f.parent.mkdir(parents=True)
    long = "I want to check whether layer 0 has a previous-token head. " * 40  # far longer than 300 characters
    evs = [{"t": 1.0, "dt": 0.0, "kind": "round_start", "steer": True, "step": 250},
           {"t": 2.0, "dt": 30.0, "kind": "thinking", "tokens": 500},  # a progress counter: not printed
           {"t": 3.0, "dt": 57.0, "kind": "reasoning", "text": long},
           {"t": 4.0, "dt": 60.0, "kind": "tool", "tool": "get_path", "line": "looks at the weight path"},
           {"t": 5.0, "dt": 416.0, "kind": "message", "text": "I pushed one head · ok"}]
    f.write_text("".join(json.dumps(e) + "\n" for e in evs) + '{"t": 6.0, "kind": "round_e')  # last line half written
    seen: dict[str, int] = {}
    assert ks.print_new_live(seen) == 4
    assert ks.print_new_live(seen) == 0  # nothing new, and the half line waits
    with open(f, "a") as fh:
        fh.write('nd", "dt": 420.0, "stop": "done", "candidates": 1, "steer": true}\n')
    assert ks.print_new_live(seen) == 1
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 5 and all(p.startswith("[live] runs/gpt3s_part4_t4/claude_steer/seed_11/rounds/step_250/live.jsonl {")
                                     for p in printed)
    assert all(ord(c) < 128 for p in printed for c in p)  # plain ASCII, whatever the Kaggle CLI does to text
    # the app: console lines of the same round (cut), then the full events replace them
    console = [
        "22:54:21 [GPU 0] start: tawsp study --config c --protocol p --seeds 11 --conditions claude_steer",
        "[GPU 0] 23:12:41 [Claude, pushes kept (Part 3) · seed 11] update 250 of 2,000 · perplexity 466.2 on held-out text (lower is better)",
        "[GPU 0] 23:13:12 [Claude, pushes kept (Part 3) · seed 11] push round 1 of 7 at update 250: llm pushes or passes",
        "[GPU 0] 23:14:57 [Claude 0m57s] Claude is thinking: " + long[:240],
    ]
    v = K.parse(console + printed)
    (r,) = v["runs"]
    (rnd,) = r["rounds"]
    assert rnd["full"] and rnd["status"] == "done"
    assert [e["kind"] for e in rnd["events"]] == ["think", "tool", "says"]
    assert rnd["events"][0]["text"] == long.strip() or rnd["events"][0]["text"] == long
    assert rnd["events"][2]["text"] == "I pushed one head · ok" and rnd["events"][2]["at"] == "6m56s"


def test_view_compares_with_local_plain_and_is_stable(tmp_path) -> None:
    kl = K.KaggleLive(tmp_path)
    assert kl.view(lambda s: None) is None  # nothing saved, nothing asked: no card
    kl.lines = _lines()
    kl.status = "running"
    ref = {"points": PLAIN, "source": "plain AdamW from the learning-rate check", "finished": True}
    v1 = kl.view(lambda s: ref if s == 301 else None)
    v2 = kl.view(lambda s: ref if s == 301 else None)
    assert json.dumps(v1, sort_keys=True) == json.dumps(v2, sort_keys=True)  # the page re-draws only on news
    assert v1["compare"]["claude_steer|301"]["lead"]["u"] == 300 and v1["plain"]["301"]["source"].startswith("plain AdamW")
    assert v1["cut_thinking"] is True  # the round comes from the console lines only (no [live] events)
    assert not any(e["cut"] for e in v1["runs"][0]["rounds"][0]["events"])  # and these lines are short: none was cut


def test_start_does_nothing_in_tests(tmp_path) -> None:
    kl = K.KaggleLive(tmp_path)
    kl.start()
    assert kl._thread is None


def test_saved_log_is_loaded_on_start(tmp_path) -> None:
    d = tmp_path / "runs" / "logs" / "kaggle_live"
    d.mkdir(parents=True)
    (d / "session_practice_225336.log").write_text("\n".join(_lines()) + "\n")
    kl = K.KaggleLive(tmp_path)
    assert kl.lines and K._session_id(kl.lines) == "practice_225336"
    assert kl.view(lambda s: None)["runs"][0]["key"] == "claude_steer|301"
