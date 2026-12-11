# Part 4 (Kaggle T4): what changed after the lock

The lock, `protocol/frozen_protocol_part4_t4.json` (protocol hash 11783cdb5fca6dd5), was made on Nov 27 2026 at
01:54 EST, before any run on the test seed. It is left exactly as it was made.

## The weight-path bug

- **What went wrong.** To save memory, Part 4 kept the run's weight-path points only at multiples of 100 updates
  (`steer.path_store_every = 100`). Claude's rounds are at updates 250, 500, ..., 1,750, and the path tool reads the
  points 100, 200, ... updates before the round. So in the rounds at 250, 750, 1,250 and 1,750 the path tool answered
  "not enough path yet", and each such call still used up one of Claude's 20 looks. The R formula variables (the last 100
  updates' movement) were missing in those rounds too. In the rounds at 500, 1,000 and 1,500 the path tool worked, but
  the position embeddings' last-move number (it needs the point 50 updates back) was missing.
- **Where it happened.** Both practice tries on seed 301, and the locked test's Claude run on seed 11. The jump rule and
  plain AdamW never read the path.
- **When it was found.** Nov 27, about 02:40 EST, in the test's logs, while Claude's test run was near update 400. It
  was left in place at first, because the lock and practice had it too.
- **The fix.** Made Nov 27, about 06:15 EST. The owner asked for it after the locked Claude run on seed 11 had finished
  4.7% worse than plain AdamW on the audit text. The run now keeps exactly the points a coming round reads
  (`experiments._path_point_needed`), so every round sees up to 6 stretches, the R variables and the position number.
  It holds up to 11 points (about 3.7 GB) instead of 7.
- **What the fix does not touch.** The config, Claude's instructions, the tools and the path tool's own code are
  unchanged: the config hash and the steering fingerprint still match the lock. Only the code fingerprint differs, so
  runs made after the fix record `code_matches_protocol: false`.

## The rerun's second change: more thinking

- **What changed.** Claude's effort level for the rerun only, from high (the locked setting) to xhigh, one step more
  thinking. The owner asked for it on Nov 27 at about 08:05 EST, after the locked Claude run's result was known and
  before the rerun started.
- **Nothing else changed.** Checked on the Mac before sending: the rerun's settings differ from the lock only in
  `editor.effort`, and with effort at high the fixed code still passes the lock check.
- **What it means for the lock.** A changed setting changes the config hash, so the rerun cannot run under the lock.
  It runs with `--allow-unfrozen`, the study command's flag for a deliberate exception. Its summary records
  `"frozen": false`; its config.json and every round's editor_transcript.json record effort xhigh (checked after the
  run, Nov 27).
- **Checked first.** The Claude Code version the sessions install (2.1.287) accepts `--effort xhigh`, and one short
  call to claude-opus-5-5 at xhigh worked.

## Which code each run used

- **Locked code: session test_a (Kaggle version 8).** Claude on seed 11, plus plain AdamW at 1 and 1.5 times the
  length. These are the locked test's runs.
- **Fixed code: session test_b.**
  - Claude again on seed 11, with the path fix and effort xhigh, outside the lock. This rerun was decided after
    seeing the locked result. It is written to `runs/part4_rerun_fix_xhigh/gpt3s_part4_t4/claude_steer/seed_11`,
    so the locked run stays as it was.
  - The jump rule and plain AdamW at twice the length, under the lock as planned. The fix cannot change these runs,
    because neither reads the path, and neither uses Claude.

## How to report it

Report the locked test's Claude run as the planned test. Show Claude's rerun next to it, labelled as a rerun on the
same seed, made after the locked result was known, with the path fixed and effort xhigh. It changes two things at
once, so a difference cannot be put down to either one alone. With one rerun, it also cannot be told apart from how
much Claude's runs vary from one try to the next.
