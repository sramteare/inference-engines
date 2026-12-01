# Split stage times per card, and what a pipelined split would give (2026-11-29)

Step 1 of the two-card plan ([plan doc](https://claude.ai/artifact/8pAN8yfjN7UfL7wCZYhrKT), "Prototype: pipelined split, beside the pool").

Today, `gpu-mode split` runs the two cards one after the other on every decode window:
- card 0 runs layers 0–23;
- it hands off to card 1, which runs layers 24–47 and the head;
- then the next window starts.

This run measures each card's stage time and the handoff for Qwen3.8-Flash-Next. That gives the speed a pipelined split could reach: two groups of sessions in flight, so each card works on one group while the other card works on the other. The pipelined speed is set by the slower stage per step, against today's sum of both stages.

The run also covers DeepSeek-V4.1-Flash. DeepSeek refuses split, so peer mode is measured instead. Both models are compared against one card alone.

## Setup

- **Engine:** a frozen snapshot of basalt-trace at 325e14b9, with the decode-trace layer (NVTX ranges per decode window). It is in `~/dev/basalt-builds/basalt-trace-ss`, bin md5 `ad8b09e5…`.
- **Servers:** a test server on port 8010; the live :8000/:8001 servers were stopped for the run (01:42–02:44).
  - **Flash-Next:** `kv: int8`, `parallel: 4`, `kv-pool: false` (each slot gets 131,072 tokens), `max-context: 131072`, `resident-experts`. Drafting on unless the row says `spec 0`.
  - **Flash-Next on two cards:** `gpu-mode split`, `gpu: "0,1"`. The engine chose the cut by memory shares (0.51 / 0.49): **layers 0–23 on CUDA0 and 24–47 plus the head on CUDA1**, with a 12,288-slot expert cache (35.9 GiB) per card.
  - **Flash-Next on one card:** GPU 0 alone.
  - **DeepSeek:** `parallel: 3` and `max-context: 786432`, with drafting on.
    - Two cards: `gpu-mode peer` on 0,1. Card 1 holds 193 expert homes per layer, RAM 191, and card 0 holds copies of 165.
    - One card: GPU 1 alone, with 130 of 384 experts per layer in VRAM and 254 in RAM.
- **Machine:** card 1 also drives the desktop, which uses about 3.6 GB on it.
- **Load:**
  - **Speed:** `bench/loadtest.py` as committed at HEAD (b9f40fb), with 1,500 output tokens. It ran 2 rounds per point, or 1 at 250k context. Totals are the median of the server's `live` total while every session was generating.
  - **Per-card times:** a separate pass, one `nsys` capture per point (`--trace=cuda,nvtx --cuda-graph-trace=graph`). Each capture fired 1–4 sessions together with the same prompts. The analysis covers only the stretch where every session was generating. A "cycle" runs from one decode window's start to the next.
- **Script and raw outputs:** the side-session notes folder, `gpu-results/split-stage/`:
  - the scripts: `run-ss.sh`, `sreq.py`, `analyze.py`;
  - the outputs: `*.nsys-rep`, `*.sqlite`, `*.stage.json`, `prediction.txt`, `peer-cards*.txt`.

  They may not survive.

## Flash-Next: per-card times in today's split (ms per cycle, medians, drafting on)

| Context | Sessions | Cycle | CUDA0 stage | CUDA0 other | CUDA1 stage | CUDA1 other | Handoff | Host gap |
|---|---|---|---|---|---|---|---|---|
| 2k | 1 | 7.35 | 3.30 | 0.42 | 3.41 | — | overlapped | 0.6 |
| 2k | 2 | 12.25 | 5.10 | 0.92 | 5.24 | 0.30 | 0.058 | 0.93 |
| 2k | 3 | 16.03 | 6.60 | 1.53 | 6.64 | 0.41 | 0.050 | 1.21 |
| 2k | 4 | 17.54 | 7.03 | 2.22 | 7.05 | 0.43 | 0.042 | 1.20 |
| 8k | 1 | 7.48 | 3.36 | 0.51 | 3.44 | — | overlapped | 0.6 |
| 8k | 2 | 12.30 | 5.17 | 0.95 | 5.29 | 0.29 | 0.056 | 0.83 |
| 8k | 3 | 16.33 | 6.75 | 1.59 | 6.79 | 0.40 | 0.048 | 1.15 |
| 8k | 4 | 17.48 | 7.06 | 2.12 | 7.07 | 0.43 | 0.042 | 1.18 |
| 32k | 1 | 7.82 | 3.58 | 0.58 | 3.47 | — | overlapped | 0.8 |
| 32k | 2 | 13.02 | 5.35 | 1.21 | 5.50 | 0.29 | 0.056 | 0.91 |
| 32k | 3 | 16.47 | 6.73 | 1.75 | 6.73 | 0.40 | 0.051 | 1.21 |
| 32k | 4 | 17.96 | 7.16 | 2.60 | 7.16 | 0.43 | 0.042 | 1.01 |
| 125k | 1 | 7.76 | 3.48 | 0.61 | 3.53 | — | overlapped | 0.7 |
| 125k | 2 | 13.16 | 5.47 | 1.16 | 5.58 | 0.30 | 0.052 | 0.89 |
| 125k | 3 | 17.66 | 7.19 | 2.04 | 7.20 | 0.40 | 0.044 | 1.18 |
| 125k | 4 | 18.75 | 7.54 | 2.44 | 7.50 | 0.43 | 0.041 | 1.22 |

How to read the columns:
- **Stage:** the card's layer graph for the window.
- **Other:** the rest of that card's GPU work in the cycle. On CUDA0 that is mostly the drafter; on CUDA1 the head.
- **Host gap:** the time in the cycle when neither card's main stage is running and the drafter isn't either. It is mostly CPU time between windows.

**One session** takes another path (`decode_window`): card 1's graph launches at once and picks up each layer as card 0 rings it.
- So card 1's stage overlaps card 0's, and the CUDA1 stage shown is its own work: graph end − card 0's end.
- The two stages still run one after the other in effect: 3.30 + 3.41 ≈ the 6.74 ms window.

**Drafting off, one session** (cycle / CUDA0 stage / CUDA1 stage):

| Context | Cycle | CUDA0 stage | CUDA1 stage |
|---|---|---|---|
| 2k | 6.10 | 2.70 | 2.93 |
| 8k | 6.10 | 2.69 | 2.94 |
| 32k | 6.12 | 2.70 | 2.96 |
| 125k | 6.26 | 2.77 | 3.02 |

## Flash-Next: measured speed, split against one card (tok/s, total while all sessions generate)

| Context | Sessions | Split today | One card | Split / one card |
|---|---|---|---|---|
| 2k | 1 | 257.3 | 251.0 | 1.02 |
| 2k | 2 | 349.5 ¹ | 316.0 | 1.11 |
| 2k | 3 | 383.0 | 345.5 | 1.11 |
| 2k | 4 | 402.5 | 365.5 | 1.10 |
| 8k | 1 | 276.5 | 238.0 | 1.16 |
| 8k | 2 | 315.8 | 300.3 | 1.05 |
| 8k | 3 | 375.5 | 320.5 | 1.17 |
| 8k | 4 | 391.0 | 352.5 | 1.11 |
| 32k | 1 | 256.8 | 234.5 | 1.09 |
| 32k | 2 | 291.0 | 269.3 | 1.08 |
| 32k | 3 | 376.5 | 312.5 | 1.20 |
| 32k | 4 | 353.5 | 349.0 | 1.01 |
| 125k | 1 | 242.8 | 231.0 | 1.05 |
| 125k | 2 | 250.5 | 294.0 ² | 0.85 |
| 125k | 3 | 264.3 | 319.0 ² | 0.83 |
| 125k | 4 | 285.5 | 331.0 ² | 0.86 |
| 2k, drafting off | 1 | 166.0 | 162.3 | 1.02 |
| 125k, drafting off | 1 | 161.8 | 155.5 | 1.04 |

¹ One valid round; the other was flagged as interference.

² One valid round.

Ranges by round are wide at 125k with 2–4 sessions: 188–313, 186–343 and 206–365 for split. In the traced pass, the 125k cycle is only 5–7% longer than at 2k. So the low 125k split totals more likely come from the harness's rounds than from the decode step. Treat that row as unsettled.

## Prediction: pipelined split with two groups

Each card would run its stage once per group per cycle:
- Group sizes: 2 sessions → 1 + 1, 3 → 2 + 1, 4 → 2 + 2.
- The group stage times are taken from the table above.
- Each card's "other" work is kept at the full session count.
- The predicted cycle is the slower card's total.
- The predicted speed is today's split total × (today's cycle / predicted cycle).

"Two cards as a pool" is one card's measured total at each group size, added together.

| Context | Sessions | Today's cycle | Pipelined cycle (CUDA0 / CUDA1) | Gain | Predicted tok/s | Two cards as a pool |
|---|---|---|---|---|---|---|
| 2k | 2 | 12.25 | 7.52 / 7.12 | 1.63× | 569 | 502 |
| 2k | 3 | 16.03 | 9.93 / 9.06 | 1.61× | 618 | 567 |
| 2k | 4 | 17.54 | 12.42 / 10.91 | 1.41× | 569 | 632 |
| 8k | 2 | 12.30 | 7.68 / 7.17 | 1.60× | 506 | 476 |
| 8k | 3 | 16.33 | 10.13 / 9.12 | 1.61× | 606 | 538 |
| 8k | 4 | 17.48 | 12.47 / 11.00 | 1.40× | 548 | 600 |
| 32k | 2 | 13.02 | 8.37 / 7.23 | 1.56× | 453 | 469 |
| 32k | 3 | 16.47 | 10.68 / 9.37 | 1.54× | 581 | 504 |
| 32k | 4 | 17.96 | 13.30 / 11.43 | 1.35× | 478 | 538 |
| 125k | 2 | 13.16 | 8.12 / 7.36 | 1.62× | 406 | 462 |
| 125k | 3 | 17.66 | 11.00 / 9.51 | 1.61× | 424 | 525 |
| 125k | 4 | 18.75 | 13.39 / 11.60 | 1.40× | 400 | 588 |

Assumptions behind this table:
- **The host gap is hidden.** It assumes the 0.8–1.2 ms host gap per window is hidden behind the other group's GPU work. If it is not, each cycle gains about 2 ms (one gap per group), and the gain falls to roughly 1.2–1.35×.
- **One-session groups use the one-session path's stage times.** Those come from a different code path than the batch path.

## DeepSeek: peer against one card (tok/s, total while all sessions generate)

DeepSeek refuses split. The engine says: `gpu-mode split: DeepSeek-V4.1-Flash does not run it; it runs peer` (deepseek41 `gpu_modes()`).

| Context | Sessions | Peer (0,1) | One card (GPU 1) | Peer / one card |
|---|---|---|---|---|
| 2k | 1 | 144.0 | 117.5 | 1.23 |
| 2k | 2 | 155.0 | 122.0 | 1.27 |
| 2k | 3 | 144.5 | 125.8 | 1.15 |
| 32k | 1 | 124.0 | 108.0 | 1.15 |
| 32k | 2 | 124.5 | 130.0 | 0.96 |
| 32k | 3 | 138.8 | 118.8 | 1.17 |
| 125k | 1 | 125.0 | 123.8 | 1.01 |
| 125k | 2 | 116.0 | 103.0 | 1.13 |
| 125k | 3 | 141.5 | 112.0 | 1.26 |
| 250k | 1 | 120.0 ¹ | 117.5 ¹ | 1.02 |
| 250k | 2 | 88.0 ¹ | 70.0 ¹ | 1.26 |
| 250k | 3 | 56.5 ¹ ³ | 121.5 ¹ | 0.47 |

¹ One round.

³ Per session 16.8–119.6; probably a prompt still being read during the window. Treat it as an outlier.

**Per card in peer (nsys, ms per cycle, drafting on):**

| Context | Sessions | Cycle | CUDA0 busy | CUDA1 real work | CUDA1 spin-wait |
|---|---|---|---|---|---|
| 2k | 1 | 18.6 | 18.2 | 2.5 | 11.0 |
| 2k | 2 | 35.9 | 34.2 | 4.4 | 17.0 |
| 2k | 3 | 43.1 | 41.3 | 4.8 | 20.1 |
| 32k | 1 | 19.2 | 18.8 | 2.6 | 11.9 |
| 32k | 2 | 38.2 | 36.7 | 4.6 | 16.8 |
| 32k | 3 | 44.1 | 42.3 | 4.9 | 19.3 |

Card 1's GPU time is mostly `wait_word_kernel`, which spins until card 0 hands it rows.

## What it shows

- **The stages are already balanced at today's cut** (24 / 24 layers). CUDA0's and CUDA1's stage graphs are within 3% of each other at every point: 5.10 / 5.24, 6.60 / 6.64, 7.03 / 7.05 ms at 2k.
- **The handoff is negligible:** 0.04–0.06 ms on the batch path. On the one-session path it overlaps layer by layer.
- **Today's split is strictly serial.** The cycle equals CUDA0 stage + CUDA1 stage + CUDA0's drafter + about 1 ms of host gap. So each card sits idle about half the time: its busy time is 43–53% of the cycle at 2–4 sessions.
- **Today's split is only 1–20% faster than one card**, and slower at 125k with 2–4 sessions (that row is unsettled; see above). Most of that edge probably comes from each card holding only half the layers' expert cache.
- **A pipelined split would gain about 1.6× with 2–3 sessions and 1.4× with 4.** That assumes the host gap is hidden behind the other group's work. Against two cards as a pool, the prediction is ahead at 2–3 sessions for 2k–8k (+6–13%), mixed at 32k (−3 to +15%), and behind at 4 sessions and at 125k (−9 to −32%).
- **So within the noise, a pipelined split matches the pool; it does not clearly beat it.** That agrees with the interim estimate from the live pool's logs: in both, each card pays its fixed per-window cost once per group.
- **The bound is CUDA0, because the drafter runs there.**
  - Moving the cut wouldn't help today's serial split, whose step is the sum of both stages.
  - In a pipelined split, CUDA0 is the slower card by 0.4 ms (2 sessions), 0.9 ms (3) and 1.5–1.9 ms (4).
  - One layer is about 0.14 ms per one-session group and 0.21 ms per two-session group. With two groups per cycle, that is 0.28–0.43 ms per cycle, and moving a layer closes the gap by twice that. So moving the cut **1 layer (2–3 sessions) to 2 layers (4 sessions) toward CUDA1** (CUDA0 runs 0–21 or 0–22) would balance it.
  - That would gain about 3% at 2 sessions and 6–7% at 4. Moving the drafter to CUDA1 would do about the same.
- **DeepSeek in peer is limited by card 0.** Card 0 is busy 95–98% of each cycle, while card 1 does real work for only 2.5–4.9 ms per cycle (about 11–14%) and spins in between. Peer gains −4% to +27% over one card (leaving out the 250k three-session outlier), which has to keep 254 of 384 experts per layer in RAM. A pipelined scheme can't help while card 1 has so little to do. Spreading the work would need card 1 to run whole layers, which DeepSeek's engine doesn't support.

## Not measured

- A real pipelined split: the prediction is arithmetic on measured stage times. Whether the host gap hides is the main unknown.
- Stage times with `--profile`: those runs printed per-stage lines only when the batch went idle (2 lines per 3-session case, none for one session), so the nsys numbers are used instead.
- DeepSeek per-card times at 125k and 250k (traced only at 2k and 32k).
- Flash-Next with the cut moved (`--diag-gpu-cut`).
