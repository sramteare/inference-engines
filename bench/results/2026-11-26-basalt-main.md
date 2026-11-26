# The fresh-recheck measurements on Basalt main (2026-11-26)

[2026-11-26-fresh-recheck.md](2026-11-26-fresh-recheck.md) and [2026-11-26-split-0.5.7.md](2026-11-26-split-0.5.7.md) were measured on 0.5.6 and on a 0.5.7 test build. These measurements repeat them on the build the live servers now run, so every number for the upstream issue comes from one version.

## Setup

- **Engine:** upstream Basalt main at 7f3ecb7b (0.5.7 plus 148 commits, including PR #481 for DeepSeek's UD-Q2_K_XL pack), with one local commit on top (one model served answers any model name). It is built with Flash-Next and DeepSeek in `~/dev/basalt-builds/basalt-main`.
- **Servers:** `llm-serve` now defaults to that build and writes `gpu-mode` (peer for DeepSeek, split for Qwen) when `GPUS` names two or more cards.
- **Machine:** same hardware as before. Nothing else ran during the measurements; the HDD copy from earlier in the day had finished.
- **Load:** `bench/loadtest.py`, 3 rounds per setting, fixed prompts at 2k and 50k context, 1,500 output tokens.
  - Flash-Next totals are the median of the server's `live` total while every session was generating.
  - DeepSeek figures are the median per-request speed, as in the earlier file.
  - Draft acceptance was 61–76% for Flash-Next and 59–82% for DeepSeek.
- **Script and raw outputs:** the session scratchpad (`main/main-tests.sh`, `main/*.txt`). They may not survive.

## Flash-Next

| Setting | 2k | 50k |
|---|---|---|
| Live profile (`PARALLEL=2`, int8 K/V), one card: 1 session | 235 | 232 |
| Same, 2 sessions | 290 (+23%) | 283 (+22%) |
| Two servers, one per card: 2 sessions on GPU 0, 1 on GPU 1 | 546 (+88% over 2 on one card) | 513 (+81%) |
| `parallel: 3`, one card: 1 / 2 / 3 sessions | 236 / 310 / 349 | 238 / 267 / 326 |
| `parallel: 3`, `gpu-mode split` over both cards: 1 / 2 / 3 sessions | 258 / 302 / 372 | 240 / 188 / 326 |

Ranges by round:
- live 1 session 235–257 / 232–254; 2 sessions 281–302.5 / 276–288;
- two servers 486–568.5 / 502.5–527.5;
- `split` 3 sessions 341–374 / 212–329;
- one card 3 sessions 316–352.5 / 320.5–332 (2 rounds at 50k had a live line with all three generating).

The test servers for the `parallel: 3` rows ran on port 8010 with the live config, minus the conversation cache.

**What it shows:**
- **For three sessions, `split` over both cards gives what one card gives.** At 2k it reached 372 against 349 (+7%); at 50k, 326 for both.
- **Two servers reach about the sum of each alone:** 546 against 290 + 235, and 513 against 283 + 232.
- **With two sessions at 50k, `split` is slower than one card: 188 against 267.** While one session reads its prompt, the other's decode waits, as in the 0.5.7 run.
- **One session ran faster on `split` than on one card, by 9% at 2k (258 against 236) and 1% at 50k (240 against 238).** The 0.5.7 run showed 6–8%; I haven't looked into why.
- **Agreement with the earlier runs:**
  - These numbers agree with 0.5.6 and the 0.5.7 test build within run-to-run noise. For example, one session was 225–260 on 0.5.6.
  - Main's two-server totals are a little lower than 0.5.6's (546 / 513 against 556.5 / 538).

## DeepSeek, one session

| Setting | 2k | 50k | Hit rate |
|---|---|---|---|
| `GPUS=1` (one card) | 115.9 | 117.4 | 94.7–95.2% |
| `GPUS=0,1`, `gpu-mode peer` (GPU 0 main) | 131.7 (+14%) | 136.2 (+16%) | 97.9–99.7% |
| `GPUS=1,0`, `gpu-mode peer` (GPU 1 main) | 138.1 (+19%) | 149.4 (+27%) | 99.5–99.8% |
| `GPUS=1` with `diag-tier-ram: 155` (96 of 384 experts per layer on SSD) | 85.8 (−26%) | 92.4 (−21%) | 86.2–88.2% |

**Start lines:**
- **`GPUS=1`:**
  - "expert homes of 384 per layer: main card 133, second card 0, RAM 251, file 0; main card copies 0";
  - "RAM expert tier 116.4 GiB (251 of 384 experts per layer)".
- **`GPUS=0,1`:**
  - "main card 0, second card 196, RAM 188, file 0; main card copies 170";
  - "gpus: … dense, KV, 170 of 384 experts per layer (78.8 GiB); … 7840 experts, layers 0-39".
- **`GPUS=1,0`:** "main card 0, second card 200, RAM 184, file 0; main card copies 165".
- **SSD cap:**
  - "main card 133, second card 0, RAM 155, file 96; main card copies 0";
  - "RAM expert tier 71.9 GiB (155 of 384 experts per layer)".
- **Context:** "context 524288 tokens (caches of a full context: 0.48 GiB, --kv fp8)".

**Notes:**
- **The `GPUS=0,1` 2k row** has 2 valid rounds. The first request after the start got an HTTP 503, and the log was overwritten by the later restarts before it could be read.
- **Two copies of the RAM expert tier** would take about 233 GiB (2 × 116.4), against 235 GiB on 0.5.6.

## DeepSeek hit rate, two sessions taking turns: `hitrate.py 8001 ENGINE_LOG AAABBBABABAB 1000`

On one card (`GPUS=1`), a code session (A) and a Chinese-prose session (B) took turns. The hit rate was 92.2–97.1% per request, including right after each switch. On 0.5.6 it was 92.0–96.9%.

## Not re-measured

The link and refill numbers (`gpulinks.cu`) measure the hardware, not the engine, so they stand as measured in [2026-11-26-fresh-recheck.md](2026-11-26-fresh-recheck.md). The frozen-tier hit rate was not repeated.
