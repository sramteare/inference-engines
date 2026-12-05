# inference-engines

Scripts, build recipes and benchmarks for running and tuning local LLM inference
engines (llama.cpp and vLLM) on one workstation. The engines themselves are not
committed: this repo records how to rebuild them exactly, how each model is
launched, and what the tuning runs measured.

## Machine

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q (compute 12.0), driver 620.70 |
| CPU | AMD Ryzen Threadripper PRO 9955WX (16 cores) |
| RAM | 128 GB |
| CUDA | 13.5 (`/usr/local/cuda`) |

The llama.cpp build is native (`GGML_NATIVE=ON`, `CMAKE_CUDA_ARCHITECTURES=native`),
so its binaries are tuned to this CPU and GPU and are not portable.

## Layout

```
bin/llm-serve        start/stop/inspect llama-server profiles (qwen, deepseek)
bin/llm-stats        live metrics dashboard for running llama-server(s), one block per --port
bin/llm-bench        reproducible benchmark suite (cold, warm, long context, MoE cache)
bin/llm-stop         stop llama-server instance(s)
build-llama.sh       check out the pinned llama.cpp tag and build it natively
setup-vllm.sh        recreate vllm-env/ from vllm/requirements.lock
vllm/                pinned vLLM environment
opencode/            opencode provider config matching the llm-serve profiles
bench/results/       benchmark runs worth keeping
```

Not tracked: `llama.cpp/` (clone of ggml-org/llama.cpp), `vllm-env/` (uv venv),
`logs/`. Models live outside the repo in `~/dev/models` (override with `MODELS=`).

## Setup

```bash
./build-llama.sh            # pinned tag (currently v1.0.0); pass another ref to try it
./setup-vllm.sh             # vLLM 0.33.0 + torch 2.14 (cu130)
ln -s "$PWD"/bin/llm-* ~/.local/bin/
```

## Serving

```bash
llm-serve qwen              # Qwen UD-Q4_K_XL on Basalt: faster, closer to BF16 (default)
llm-serve -d deepseek       # DeepSeek UD-Q2_K_XL on Basalt: same quality as Maya, ~37% faster generation, reuses multi-turn prompts, background
llm-serve deepseek-maya     # DeepSeek UD-Q2_K_XL on Project Maya: faster to the first token of a long new prompt
llm-serve qwen-llama        # Qwen3.8-Flash-Next UD-Q4_K_XL + MTP draft, 256k ctx (llama.cpp fallback)
llm-serve deepseek-llama    # DeepSeek-V4.1-Flash UD-Q2_K_XL + DSpark draft, 512k ctx (llama.cpp fallback)
llm-serve -d router         # both models in one Basalt server on one port: DeepSeek with image input, Qwen twice (off, -vision), needs -d
llm-serve load deepseek-v4.1-flash   # ask that router which entry is to answer the next request
llm-serve --status
llm-serve --stop
DRY_RUN=1 llm-serve qwen    # print the full launch command, start nothing
```

All profiles serve on port 8000, one at a time. `qwen` and `deepseek` run the
models on the Basalt engine and `deepseek-maya` on Project Maya instead of
llama.cpp (`qwen-basalt` and `deepseek-basalt` are kept as aliases of
`qwen` and `deepseek`, and `qwen-pair` starts one Qwen server per card — GPU 0
on `PORT`, GPU 1 on `PORT2`, default `PORT`+1 — because two single-card Qwen
servers each run at full speed while one on two cards does not, so it needs
`-d`); `llm-serve`
generates their config into `$LOG_DIR` (from
`$MAYA_DIR/maya-ds4.json`, minus the refusal-direction ablation args and the
`ablate` keys, for Maya) and `--status` / `--stop` cover them too: `--stop`
verifies each pid file still belongs to one of our servers (recorded start time
+ cmdline) before signalling anything, and stops servers by session, so engine
children go with them. `duo` runs Qwen on GPU 0 at `PORT` and DeepSeek on GPU 1
at `PORT2` (default `PORT`+1), also needs `-d`, and clients reach DeepSeek on
`PORT2`. `router` puts both models in one Basalt server on `PORT` instead: a
version 2 config with three entries — one DeepSeek entry with its image encoder
on (the GPU test measured the same t/s with and without it, so a second entry
bought nothing but a 24–34 s reload on every switch between them), and Qwen
twice: encoder off under its plain alias, on under a `-vision` alias. So a
request picks image input or none with the `model` field it already sends. One
entry is loaded at a time and `MODEL_CACHE_MIB` parks the one the router
switched away from in RAM together with its conversations, so every switch is a
swap rather than a reload. The two Qwen entries keep their conversations apart
(the `-vision` entry gets its own `conversation-cache-dir`, because two entries
of one pack file may not share one), so switching variants does not mix
contexts. `VISION` says how the encoder works, on the DeepSeek entry and the
Qwen `-vision` entry; `VISION=off` leaves all three without image input, and a card
number there has to be one of both entries' cards.
`llm-serve load <model>` asks for a swap before the first request that needs it
(it posts `{"model": NAME}` to the router's `/v1/load` and prints the reply, and
`NAME` may be the `-vision` alias). `duo` stays available for the two models
running at the same time, on two ports.
Environment overrides: `PORT`, `HOST`,
`CTX`, `SPEC=0` (no speculative decoding), `MODELS`, `LLAMA_BIN`, `LOG_DIR`,
`MAYA_DIR` (default `~/dev/maya-src`),
`BASALT_DIR` (default `~/dev/basalt-builds/basalt-056`, Basalt 0.5.6),
`GPUS` (qwen and deepseek: the nvidia-smi cards Basalt uses, comma-separated, the first is the main card; default `0` for qwen, `0,1` for deepseek, or `auto` for every Blackwell card),
`BASALT_DS_DIR` (default `~/dev/basalt-builds/basalt-ds41-056`; the Basalt build the
`deepseek` profile runs: 0.5.6 with the MXFP4/IQ3_S expert support of upstream
PR #481, which `BASALT_DIR` lacks), `BASALT_DS_PYTHON` (default
`$BASALT_DIR/.venv/bin/python`; the Python that runs the `BASALT_DS_DIR`
server; both default builds' `.venv` is a link to `~/dev/basalt-src/.venv`,
so that checkout must stay),
`BASALT_ROUTER_DIR` (default `~/dev/basalt-builds/basalt-qwen4-router`; the Basalt
build the `router` profile runs — the one whose router serves several models from one
version 2 config. `~/dev/basalt-builds/basalt-062` (v0.6.2) is the rollback: it runs
without Qwen4-35B-A3B),
`ROUTER_DS_GPUS` and `ROUTER_QWEN_GPUS` (router: the cards each entry gets, nvidia-smi
numbers like `0,1` — the first is the main card — or `all`; default: every card
nvidia-smi lists for DeepSeek, the first card for Qwen, so nothing machine-tuned is
hard-coded, and a start is refused with a named variable when nvidia-smi cannot answer
at all. `gpu-mode: split` is written for an entry only when its list has two or more
cards — on Basalt 0.6.2 a split Qwen entry is never parked and has no on-disk
conversation cache, so every swap back reloads it and its conversations are lost),
`ROUTER_DS_PARALLEL` and `ROUTER_QWEN_PARALLEL` (router: DeepSeek and Qwen batch slots,
1-8, default 4 each on a tree whose `bin/basalt` lists `--max-running`, else 3 and 2;
`PARALLEL` is ignored), `ROUTER_DS_CTX` (default 716800) and
`ROUTER_QWEN_CTX` (default 262144) are the two contexts, one per model (the two Qwen
entries share `ROUTER_QWEN_CTX`), so `CTX` does not apply to `router`; `MODEL_CACHE_MIB`
(MiB of RAM that parks the entry the router switched away from with its
conversations, `0` turns that off; default: half of the machine's RAM, `MemTotal/2`
— the other half stays for the running model's RAM experts and its conversation
cache, and Basalt does not park a model bigger than the budget: it reloads it, and
its conversations come back from the disk cache) and `IDLE_SLEEP_S` (default 0 = off;
Basalt's `idle-sleep`, seconds, written under `engine` where Basalt 0.6 expects it)
round out the router's settings. `ROUTER_QWEN4_35B` (default `auto`) adds a fourth entry,
Qwen4-35B-A3B (alias `qwen4-35b-a3b`), first in the list — the entry loaded at start
and opencode's default when the sync runs: its batch slots are
`ROUTER_QWEN4_35B_PARALLEL` (default 4), its context
`ROUTER_QWEN4_35B_CTX` (default 262144) and `QWEN4_35B_PACK` names its model file. It needs a
Basalt tree that runs Qwen4-35B-A3B — one whose `bin/basalt` lists `--max-running` — and the
pack file: `auto` puts the entry in when both are there and leaves it out otherwise
with one line saying why, `1` is strict and refuses a missing tree or pack before any
start, `0` is off. `router` reads the
`CONV_CACHE_*` knobs per model: each entry carries the budget of its own model - the
deepseek profile's numbers for DeepSeek, the qwen profile's for each Qwen entry - and an
explicit `CONV_CACHE_*` is written into all three entries, so nothing about the
conversation cache sits under `engine`.
`DRY_RUN=1` (print the command — plus the generated config for the engine
profiles — and exit; no server, no opencode sync, nothing written to `$LOG_DIR`). Extra arguments after the
profile go to `llama-server` (or to `maya.py` / `basalt serve`).
`PARALLEL=N` gives the `qwen` profile N Basalt batch slots (1-8, default 1); above 1 the slots share
int8 K/V (Basalt rates it lossless for this model) and every slot gets the full context. It also gives the `deepseek` profile N slots (`duo` always runs 2), each with the full context: 716800 tokens (700k) by default.
`HOST` defaults to `0.0.0.0`, except `qwen`, `deepseek`, `deepseek-maya` and `router`
(the Basalt and Maya profiles),
which bind to `127.0.0.1` unless `HOST` is set explicitly.

The GPU also drives the desktop, so both profiles leave VRAM headroom:

| Env | Default | Effect |
|---|---|---|
| `VRAM_RESERVE_MIB` | 3072 | VRAM kept free for the desktop; qwen-llama passes it to `-fitt` |
| `MOE_CACHE_MIB` | computed | deepseek-llama MoE cache size; default = free VRAM (GPU 0) − `VRAM_RESERVE_MIB` − `DS_NONCACHE_MIB`, min 8000 (60000 if `nvidia-smi` fails) |
| `DS_NONCACHE_MIB` | 23000 | deepseek-llama's measured non-cache VRAM at 512k ctx with DSpark |
| `MOE_CPU_SHARE` | 0.85 | share of MoE cache misses computed on CPU from RAM experts instead of uploaded to GPU |

qwen-llama runs with f16 KV cache, `-ub 1024 -b 2048` and `-fitt $VRAM_RESERVE_MIB`;
deepseek-llama runs `-ngl 99 -cmoe`: the experts stay in RAM and a GPU cache holds the
most-used ones (`--moe-cache-mib`, sized from the free VRAM at startup); the CPU
computes most cache misses (`MOE_CPU_SHARE`).

### opencode

llama-server answers with whatever model is loaded, whatever name a request
uses. So that opencode always shows (and budgets context for) the loaded model,
`llm-serve` sets `model` and `small_model` in `~/.config/opencode/opencode.json`
to the profile's alias, and that model's context limit to the `-c` in use, every
time it starts a server. Each profile's `--alias` must have a matching entry
under the `llamacpp` provider: see `opencode/llamacpp-provider.json`.
`router` is the one profile with several aliases on one port: it sets the default to
the entry the router loads at start - `qwen4-35b-a3b` with the Qwen4-35B-A3B entry in, else
`qwen3.8-flash-next` (the router runs one model at a time, and any other default would make
opencode's small_model swap models on every run) - and gives every alias the context limit of its model
(`ROUTER_DS_CTX` for DeepSeek, `ROUTER_QWEN_CTX` for both Qwen aliases, `ROUTER_QWEN4_35B_CTX`
for Qwen4-35B-A3B), so picking the `-vision` alias in opencode asks that router for image input.
The `router` aliases normally need an entry under the provider: only a missing default alias
stops the sync (nothing is written, and `llm-serve` names it), while an extra alias missing
from every provider on the port is created in each provider on the port holding the default
alias, copied from that provider's default-alias entry. The one exception is `router` with the
Qwen4-35B-A3B entry in and opencode not yet knowing `qwen4-35b-a3b`: the sync creates it (and any
other missing alias) in every provider on the port that holds `qwen3.8-flash-next`, copied
from that provider's entry, with the created `qwen4-35b-a3b` given `limit.output` 65536 (it
thinks long at xhigh) instead of inheriting one. An alias any provider on the port already
has is never created anywhere.
Sessions already open keep their model until restarted. `OPENCODE_SYNC=0` turns
this off. `OPENCODE_SYNC=limit` changes no default model, only the context limits of
the aliases served on that port - all of them on `router` - and duo and qwen-pair use
it for their second server.

## Benchmarks

```bash
llm-bench --url http://127.0.0.1:8000 --out-md bench/results/$(date +%F)-<profile>-<change>.md
llm-bench --suite deepseek-ab        # managed A/B: -fit on vs -cmoe --moe-cache-mib
```

Record with each result the llama.cpp ref (`git -C llama.cpp describe --tags`),
the profile and any flags that differ from `llm-serve`, so a speedup can be
traced to a launch flag or a rebuild.

## License

MIT. See [LICENSE](LICENSE).
