# DeepSeek on two cards: pool against split with PR 1055 (2026-12-01)

One window, four legs, each on a fresh server. The question: on current Basalt main, is the DeepSeek `gpu-mode pool` line worth carrying, or does split with upstream PR 1055 (2-stage split microbatch pipelining) do better?

## Setup

- **Builds:**
  - **P** (legs a–c): `local/ds-pool-main` at 705e0b32 in `~/dev/basalt-builds/basalt-ds-pool2`, pin md5 171a0b4a. This is upstream main c4556f21 plus the DeepSeek pool line replayed (9757ec56), the card-worker race fixes S1–S3 (7ebf5aca), PR 1055 merged at ea14739c (d109618c), and `ckd_finish()` first in the park_prompt lambda (705e0b32).
  - **U** (leg d): upstream main c4556f21, pin md5 17abf44f. It has no 1055.
- **Legs:**
  - a: pool;
  - b: pool with `--exp card_worker=1`;
  - c: split on P, which contains 1055. 1055 needs the drafter on card 0, and the engine log shows it there; the pipelining itself is not logged, so the evidence it ran is c's speed over d. (The run log's "1055 NOT ENGAGED" line is a false alarm: the script searched the server log, not the engine log.)
  - d: split on U.
- **Server:** `basalt serve --config` on :8001. Pack DeepSeek-V4.1-Flash-1017 UD-Q2_K_XL. `gpu: "0,1"`, `parallel: 4`, `max-context: 786432`. Qwen was stopped for the window and restored afterwards.
- **Load:** `bench/loadtest.py`, 1 round per cell, 1/2/4/8 sessions at 2k and 50k context, 1,500 new tokens. Then 4 agent sessions: 20k context, 6 turns, 400 tokens each, 2 s think time.
- **Script and raw outputs:** in the session notes (`gpu-results/window-ds-pool2.sh`, `gpu-results/ds-pool2/run-1201/`). They are not in the repo.

## Results (total tok/s)

| Leg | 2k: 1 / 2 / 4 / 8 | 50k: 1 / 2 / 4 / 8 | Agent gen median | Agent TTFT median | Ready | Host RAM |
|---|---|---|---|---|---|---|
| a pool | 104.5 / 165 / 116 / 108 | 102 / 71 / 90 / 98 | 25.4 | 0.4 s | 43 s | 153 GiB |
| b pool + card worker | 105 / 194.5 / 172 / 140 | 100 / 132 / 126 / 106 | 35.2 | 0.5 s | 36 s | 153 GiB |
| **c split + 1055** | **157.5 / 220 / 236** / n/a | **146 / 138 / 213** / n/a | **57.7** | **0.2 s** | 26 s | 77 GiB |
| d upstream split | 145.5 / 164 / 153 / n/a | 137 / 158 / 118 / n/a | 37.5 | 0.4 s | 26 s | 76 GiB |

- No leg had server errors or load-test errors.
- **n/a** means the cell has no valid round. Split has 4 slots, so with 8 sessions requests queue behind each other and the harness flags them.
- Each cell is one round, so single cells are noisy. The 50k / 2-session cell has c below d (138 against 158).

## What it shows

- **Split with 1055 is the fastest leg in every measured cell except 50k / 2 sessions.** Against upstream split it is 7–81% faster in the other five cells, and agent generation runs at 57.7 against 37.5 tok/s.
- **The pool trails split with 1055 in every measured cell.** With the card worker it beats upstream split only at 2k with 2 and 4 sessions and at 50k with 4 sessions (194.5, 172 and 126 against 164, 153 and 118). It also uses twice the host RAM (153 against 77 GiB) and is slower to become ready. The card worker helps the pool (+8–86% from 2 sessions up) but does not close the gap.
- **The cause is the same as on 2026-11-30.** Each pool card holds every layer's experts in about 60 GiB, so more expert work goes to RAM. A split card holds most of the experts for its own half of the layers.
- **Suggested decision:** for this pack on two 96 GB cards, run DeepSeek split with 1055, and stop carrying the DeepSeek pool line.
- **Not measured:**
  - identity of c's replies against d;
  - more than one round per cell;
  - the 8-session row for split.
