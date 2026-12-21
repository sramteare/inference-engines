"""The Flowtilla router view of bin/llm-stats, layout E, against the fixtures in tests/data/router/.

The router fetch and layout are kept apart: router_rows()/router_lines() take the fetched dict
(router_fetch()'s shape) and never touch HTTP, so every test here builds `data` straight from the
fixture files and recomputes its expected strings with its own formula -- never copied from the
code's output. One end-to-end test runs the real script as a subprocess against a stub server
serving the fixtures; one test proves a /metrics without a "models" key still takes the old
(single-resident) view."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "bin" / "llm-stats"
DATA = ROOT / "tests" / "data" / "router"

DEEPSEEK = "deepseek-v4.1-flash"
QWEN = "qwen4-35b-a3b"
MUSE = "muse-glimmer-1.5"
MODELS = [DEEPSEEK, QWEN, MUSE]
POLL = 0.01   # stub server serve_forever poll: shutdown() waits one poll at most
NOW = 1797740000.0   # a fixed epoch for every header clock, so the tests are deterministic


def load_stats_module(port=8000, host="127.0.0.1", engine="basalt"):
    """Import llm-stats in-process (the SourceFileLoader pattern of tests/test_llm_stats.py's
    load_stats_module) and configure() it the way main() does. Importing alone fetches nothing;
    configure() only sets the globals (HOST/PORT the header reads), so router_rows/router_lines
    stay pure functions of the `data` dict handed to them."""
    import importlib.util
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader("llm_stats_router_under_test", str(SCRIPT))
    spec = importlib.util.spec_from_loader("llm_stats_router_under_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    mod.configure(mod.p.parse_args(["--engine", engine, "--host", host, "--port", str(port)]))
    return mod


def fixture(name):
    return json.loads((DATA / name).read_text())


def build_data():
    """The router_fetch() shape built straight from the fixture files: metrics (the unqualified
    /metrics), models (/v1/models data), cards (server_cards()'s {idx: {...}}), blocks (every
    configured model's own /metrics?model= answer, unloaded ones too) and the /slots rows.
    Fresh dicts every call, so a derived case can mutate its own copy."""
    cards = {}
    for c in fixture("v1_cards.json")["cards"]:
        cards[c["card"]] = {"reserved_by": c["reserved_by"], "residents": c["residents"],
                            "free_mib": c.get("free_mib")}
    return {"metrics": fixture("metrics.json"),
            "models": fixture("v1_models.json")["data"],
            "cards": cards,
            "blocks": {mid: fixture(f"metrics_{mid}.json") for mid in MODELS},
            "slots": fixture("slots.json")}


# ---- the tests' own recomputation of the layout, from the fixture JSON, never from the code ----

def is_num(v):
    """The module's notion, copied here so the tests never import it from the code under test."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e18 and \
        (v == v) and abs(v) != float("inf")


def fmt_rate_exp(v):
    """The router table's rate format, from the spec: below 1000 a whole figure, else one-decimal k."""
    return f"{v:.0f}/s" if v < 1000 else f"{v / 1000:.1f}k/s"


def cut(text, room):
    """The "~"-tail cut, recomputed here."""
    return text if len(text) <= room else text[:max(room, 0) - 1] + "~"


def expect_prefill(block):
    """Fresh prompt tok/s: (totals.prompt - totals.reused) over totals.prompt_ms/1000."""
    t = block["totals"]
    if not is_num(t.get("prompt_ms")) or t["prompt_ms"] <= 0:
        return "-"
    return fmt_rate_exp((t["prompt"] - (t.get("reused") or 0)) / (t["prompt_ms"] / 1000))


def expect_generate(block):
    """Generated tok/s: totals.written over totals.decode_ms/1000."""
    t = block["totals"]
    if not is_num(t.get("decode_ms")) or t["decode_ms"] <= 0:
        return "-"
    return fmt_rate_exp(t["written"] / (t["decode_ms"] / 1000))


def expect_cache(block):
    """round(reused/prompt*100) percent, a dash when prompt is 0 or missing."""
    t = block["totals"]
    if not is_num(t.get("prompt")) or t["prompt"] <= 0:
        return "-"
    return f"{round((t.get('reused') or 0) / t['prompt'] * 100)}%"


def expect_tags(models):
    """The tag rule reimplemented here: in /v1/models order, the first letter of the name upper
    case, when taken the next letter of the name not yet taken, else the first unused digit."""
    used, tags = set(), {}
    for m in models:
        name = m.get("id")
        if not (isinstance(name, str) and name) or name in tags:
            continue
        tag = next((c.upper() for c in name if c.isalpha() and c.upper() not in used), None)
        if tag is None:
            tag = next((str(d) for d in range(10) if str(d) not in used), None)
        if tag is None:
            continue
        used.add(tag)
        tags[name] = tag
    return tags


def expect_state(mid, data, swap=None):
    """The state word for one model: a running swap names the model it loads "loading" only while its
    phase is "loading" and the model it unloads "unloading" only while its phase is "unloading";
    then asleep, then the /v1/models status, then the model's own live.state under Basalt's names."""
    mdl = next(m for m in data["models"] if m["id"] == mid)
    blk = data["blocks"].get(mid)
    blk = blk if isinstance(blk, dict) else None
    status = (mdl.get("status") or {}).get("value")
    loaded = status == "loaded"
    live = (blk or {}).get("live") or {}
    if swap and swap.get("to") == mid and swap.get("phase") == "loading":
        return "loading"
    if swap and swap.get("from") == mid and swap.get("phase") == "unloading":
        return "unloading"
    if mdl.get("asleep"):
        return "asleep"
    if not loaded:
        return status
    if blk is None:
        return "-"
    ls = live.get("state")
    return {"generating": "decode", "reading": "prefill"}.get(ls, ls if isinstance(ls, str) else "-")


SYM = {"decode", "prefill", "idle", "loading", "unloading"}   # the filled-dot state words


def expect_gpu_cell(mid, data):
    """The MODE GPU cell for one model, rebuilt from the fixtures: the cards text as before --
    joined card indices, or first card + "+N" when the joined list is longer than 5 chars --
    prefixed with the gpu_mode of the model's FIRST /slots row (in list order) whose "resident"
    equals the model id and whose "gpu_mode" is a non-empty str: "split 0,1". "mode cards" longer
    than 10 shortens to "mode first+N", and still longer is cut to 10 with the "~" tail; no mode
    known (no row, an older router's rows without the field, rows that are not dicts, a slots that
    is not a list) leaves the cards text alone, "-" when no card holds the model."""
    on = sorted(i for i, c in data["cards"].items() if mid in (c.get("residents") or []))
    cards = ",".join(str(i) for i in on) if on else "-"
    if len(cards) > 5:   # a longer card list shows first card + "+N"
        cards = f"{on[0]}+{len(on) - 1}"
    slots = data.get("slots")
    mode = None
    if isinstance(slots, list):
        for s in slots:
            if isinstance(s, dict) and s.get("resident") == mid:
                gm = s.get("gpu_mode")
                if isinstance(gm, str) and gm:
                    mode = gm
                    break
    if mode and on:
        gpu = f"{mode} {cards}"
        if len(gpu) > 10:
            gpu = f"{mode} {on[0]}+{len(on) - 1}"
        if len(gpu) > 10:
            gpu = cut(gpu, 10)
    else:
        gpu = cards
    return gpu


def expect_row(mid, data, swap=None):
    """The table row the layout-E spec describes for one model, rebuilt here from the fixtures:
    the tag plus 1 space, the name cut/ljust 19 plus 1 space, the state cell cut/ljust 10 plus
    1 space ("○ unloaded" is exactly 10), the MODE GPU cell ljust 10, then BUSY rjust 5 and the
    rest of the columns exactly as before."""
    tags = expect_tags(data["models"])
    state = expect_state(mid, data, swap)
    state = state if isinstance(state, str) else "-"
    sym = "●" if state in SYM else "○"
    mdl = next(m for m in data["models"] if m["id"] == mid)
    loaded = (mdl.get("status") or {}).get("value") == "loaded"
    blk = data["blocks"].get(mid)
    blk = blk if isinstance(blk, dict) else None
    sl = (blk or {}).get("live", {}).get("slots", {}) if blk else {}
    busy = (f"{sl['active']}/{sl['total']}"
            if loaded and blk is not None and is_num(sl.get("active")) and is_num(sl.get("total"))
            else "-")
    if blk is not None and loaded:
        prefill, generate, cache = expect_prefill(blk), expect_generate(blk), expect_cache(blk)
    else:
        prefill = generate = cache = "-"
    reqs = f"{int(blk['totals']['requests'])}" if blk is not None else "-"
    return (f"[{tags[mid]}] {cut(mid, 19).ljust(19)} {cut(sym + ' ' + state, 10).ljust(10)} "
            f"{expect_gpu_cell(mid, data).ljust(10)}{busy.rjust(5)} {prefill.rjust(8)} "
            f"{generate.rjust(8)} {cache.rjust(5)} {reqs.rjust(5)}")


TABLE_HEADER = ("    " + "MODEL".ljust(20) + "STATE".ljust(11) + "MODE GPU".ljust(10)
                + "BUSY".rjust(5) + " " + "PREFILL".rjust(8) + " " + "GEN".rjust(8) + " "
                + "CACHE".rjust(5) + " " + "REQS".rjust(5))
SEP = "-" * 72
FOOTER = "Router view: PREFILL/GEN = per-request avg since router start. Ctrl+C to exit."


def expect_header(data, now, port=8000):
    """The header line: busy A/T summed over the loaded models' own blocks, queue = the router's own
    waiting turns (the unqualified /metrics live.queue's length) plus every model's engine-side queue
    (its block's live.queued minus the router turns that block lists in its own live.queue), the
    startup summary of the unqualified /metrics, the clock from `now`."""
    act = tot = 0
    qsum = 0.0
    for m in data["models"]:
        mid = m["id"]
        blk = data["blocks"].get(mid)
        blk = blk if isinstance(blk, dict) else None
        live = (blk or {}).get("live") or {}
        if (m.get("status") or {}).get("value") == "loaded" and blk is not None:
            sl = live.get("slots") or {}
            if is_num(sl.get("active")):
                act += sl["active"]
            if is_num(sl.get("total")):
                tot += sl["total"]
        if blk is not None and is_num(live.get("queued")):
            qlist = live.get("queue")
            qlen = len(qlist) if isinstance(qlist, list) else 0
            qsum += max(0, live["queued"] - qlen)
    ulive = data["metrics"].get("live")
    ulive = ulive if isinstance(ulive, dict) else {}
    uq = ulive.get("queue")
    qsum += len(uq) if isinstance(uq, list) else 0
    q = f"{int(qsum)}" if float(qsum).is_integer() else f"{qsum}"
    st = data["metrics"].get("startup") or {}
    failed = st.get("failed") or []
    word = "ready" if st.get("state") == "ready" else "starting"
    tail = f"{word} {int(st['checked'])}/{int(st['total'])}" if is_num(st.get("checked")) \
        and is_num(st.get("total")) else (word if st else "")
    if failed:
        tail = f"{tail} ({len(failed)} failed)" if tail else f"{len(failed)} failed"
    hhmmss = time.strftime("%H:%M:%S", time.localtime(now))
    return f"Router :{port}  {hhmmss}  busy {act}/{tot}  queue {q}  {tail}".rstrip()


def expect_gpu_line(data):
    """The GPU line: one segment per /v1/cards card in index order -- util, used/total GiB (whole)
    from the unqualified /metrics hardware entry, then the residents' tags (or the holder) -- and the
    swap part appended when the whole line still fits 80 columns."""
    tags = expect_tags(data["models"])
    gpus = {g["index"]: g for g in (data["metrics"].get("hardware") or {}).get("gpus", [])
            if isinstance(g, dict) and is_num(g.get("index"))}
    parts = []
    for idx in sorted(data["cards"]):
        c = data["cards"][idx] or {}
        g = gpus.get(idx) or {}
        util = f"{int(g['util'])}%" if is_num(g.get("util")) else "-"
        mu, mt = g.get("mem_used"), g.get("mem_total")
        mem = f"{int(mu / 2 ** 30)}/{int(mt / 2 ** 30)}G" if is_num(mu) and is_num(mt) else "-"
        held = f"held:{c['reserved_by']}" if c.get("reserved_by") else ""
        tg = "".join(tags[n] and f"[{tags[n]}]" or cut(n, 12)
                     for n in (c.get("residents") or [])
                     if isinstance(n, str) and n and not n.startswith("hold:"))
        mark = held + tg if (held or tg) else "-"
        parts.append(f"GPU{idx} {util} {mem} {mark}")
    return "  ".join(parts)


def expect_swap_lines(data, text):
    """The GPU line plus the swap text, as the 80-column rule lays them out: on one line when the
    whole thing fits ("   swap <text>"), the swap part alone on the next line when it does not."""
    gp = expect_gpu_line(data)
    if len(gp) + 3 + len("swap " + text) <= 80:
        return [gp + "   swap " + text]
    return [gp, "swap " + text]


def expect_k4(v):
    """k4()'s figure, recomputed from the written rule: below 1000 the whole number, below 10000
    one decimal plus "k", below a million the whole k, else one decimal plus "M"; "-" when the
    value is missing or not a number."""
    if not is_num(v):
        return "-"
    if v < 1000:
        return str(int(v))
    if v < 10000:
        return f"{v / 1000:.1f}k"
    if v < 1000000:
        return f"{v / 1000:.0f}k"
    return f"{v / 1000000:.1f}M"


def expect_bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    n = int(frac * width)
    return "[" + "#" * n + "-" * (width - n) + "]"


def expect_ttft(t):
    """The old slot_last tiers in the 5-char column: "0.02s", "12.3s", "123s", ">999s"; None when
    the value is missing or not a number."""
    if not is_num(t):
        return None
    t = max(0.0, t)
    return (f"{t:.2f}s" if t < 10 else f"{t:.1f}s" if t < 100
            else f"{t:.0f}s" if t < 999.5 else ">999s")


def expect_rate(v):
    """The slot rate column: one decimal below 1000, whole from there up; None when missing."""
    if not is_num(v):
        return None
    v = max(0.0, v)
    return f"{v:.1f}" if v < 1000 else f"{v:.0f}"


def expect_cell5(v):
    """A 5-char value column: the figure right-aligned, a dash when there is none."""
    return f"{v:>5}" if v is not None else f"{'-':>5}"


def expect_slot_line(tag, sid, s, rec=None, replica=False):
    """An in-use slot's one line, rebuilt from the /slots row and its newest finished record
    (rec, or None when the slot holds context but has no record): the gutter, s<id> (@<cards> for
    a replica) left-aligned in 4, the state in 7, used/ctx right-aligned in 9, the 8-cell bar,
    in/cached, then the record's figures (idle) or the row's (decoding) / the read progress
    (prefill). The " ttft <t>" part drops when the whole line would pass 80 columns."""
    busy = bool(s.get("is_processing"))
    st = s.get("state")
    if not busy:
        word = "○ idle"
    else:
        word = "● " + {"decoding": "gen", "prefill": "pre"}.get(st, "busy")
    idtxt = f"s{sid}"
    if replica and s.get("cards"):
        idtxt += "@" + ",".join(str(c) for c in s["cards"])
    idfield = idtxt.ljust(max(4, len(idtxt) + 1))   # one space always after the slot field
    used, n_ctx = s.get("ctx_used"), s.get("n_ctx")
    frac = min(max(0.0, used), n_ctx) / n_ctx if is_num(used) and is_num(n_ctx) and n_ctx > 0 else 0.0
    ctx = expect_k4(used) + "/" + expect_k4(n_ctx)
    rec = rec if isinstance(rec, dict) else {}
    if busy:   # a busy slot's in/cached/ttft come from its own /slots row
        pt, ru = s.get("prompt_tokens"), s.get("reused")
    else:
        pt, ru = rec.get("prompt_tokens"), rec.get("reused")
    if is_num(pt) and pt > 0 and is_num(ru):   # reused can briefly pass prompt_tokens: cap at 100%
        c = f"{round(max(0.0, min(100.0, ru / pt * 100)))}%"
    else:
        c = "-"
    head = (f"┃{tag} {idfield}{word:<7} {ctx:>9} {expect_bar(frac, 8)} "
            f"{expect_k4(pt):>4} in {c:>4}")
    if busy and st == "decoding":
        gen = f"{max(0, int(s.get('generated')))}" if is_num(s.get("generated")) else None
        tseg = f" ttft {expect_cell5(expect_ttft(s.get('ttft_s')))}"
        tail = f"{expect_cell5(gen)} tok {expect_cell5(expect_rate(s.get('tok_s')))} tok/s"
    elif not busy:   # idle: the record's figures, dashes in every column when it has none
        o = f"{max(0, int(rec['output_tokens']))}" if is_num(rec.get("output_tokens")) else None
        tseg = f" ttft {expect_cell5(expect_ttft(rec.get('ttft_s')))}"
        tail = (f"{expect_cell5(o)} out "
                f"{expect_cell5(expect_rate(rec.get('decode_tok_s')))} tok/s")
    elif busy and st == "prefill":
        tseg = ""
        tail = (f" read {expect_k4(s.get('prefill_done'))}/"
                f"{expect_k4(s.get('prompt_tokens'))}")
    else:   # busy, neither decoding nor prefill: in/cached, then nothing
        tseg = tail = ""
    line = head + tseg + tail
    if len(line) > 80 and tseg:   # the fit rule: the ttft part goes first
        line = head + tail
    return line


class RouterRowsTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()
        self.data = build_data()

    def rows_by_name(self, data=None):
        return {r["name"]: r for r in self.mod.router_rows(data if data is not None else self.data)}

    def test_display_order(self):
        """Loaded models in card order (qwen sits on card 0, deepseek on card 1), then the rest in
        /v1/models order: muse is the only one left."""
        names = [r["name"] for r in self.mod.router_rows(self.data)]
        self.assertEqual(names, [QWEN, DEEPSEEK, MUSE])

    def test_every_configured_model_has_a_row(self):
        names = [r["name"] for r in self.mod.router_rows(self.data)]
        self.assertEqual(sorted(names), sorted(MODELS))

    def test_reqs_are_each_models_own(self):
        """The fixtures' totals.requests differ per model (1/190/5), so a row showing another
        model's figures fails here. The unloaded model keeps its REQS; the figure columns dash."""
        by_name = self.rows_by_name()
        for mid in MODELS:
            own = self.data["blocks"][mid]["totals"]["requests"]
            self.assertEqual(int(by_name[mid]["reqs"]), own, mid)
        for key in ("prefill", "generate", "cache"):
            self.assertEqual(by_name[MUSE][key], "-", key)   # not loaded: dashes, REQS kept

    def test_prefill_generate_cache_recomputed(self):
        by_name = self.rows_by_name()
        for mid in (QWEN, DEEPSEEK):   # loaded models: their own block's averages
            blk = self.data["blocks"][mid]
            self.assertEqual(by_name[mid]["prefill"], expect_prefill(blk), mid)
            self.assertEqual(by_name[mid]["generate"], expect_generate(blk), mid)
            self.assertEqual(by_name[mid]["cache"], expect_cache(blk), mid)

    def test_busy_state_cards(self):
        by_name = self.rows_by_name()
        self.assertEqual(by_name[QWEN]["busy"], "0/6")
        self.assertEqual(by_name[DEEPSEEK]["busy"], "0/4")
        self.assertEqual(by_name[MUSE]["busy"], "-")    # not loaded
        self.assertEqual(by_name[MUSE]["cards"], "-")   # no card holds it
        self.assertEqual(by_name[QWEN]["cards"], "0")
        self.assertEqual(by_name[DEEPSEEK]["cards"], "1")
        self.assertEqual(by_name[QWEN]["state"], "idle")
        self.assertEqual(by_name[DEEPSEEK]["state"], "idle")
        self.assertEqual(by_name[MUSE]["state"], "unloaded")

    def test_block_missing_dashes_the_row(self):
        def m(data):
            data["blocks"][DEEPSEEK] = None
        data = build_data()
        m(data)
        rows = {r["name"]: r for r in self.mod.router_rows(data)}   # must not raise
        row = rows[DEEPSEEK]
        for key in ("busy", "prefill", "generate", "reqs", "cache"):
            self.assertEqual(row[key], "-", key)
        self.assertEqual(row["state"], "-")   # loaded but its own block cannot be read
        self.assertEqual(row["cards"], "1")   # the card map still names it
        self.assertEqual(int(rows[QWEN]["reqs"]), 190)   # the other models are untouched

    def test_router_rows_leaves_the_shared_rate_state_alone(self):
        """CHANGE (round 4, fix 4): router_rows used to call rate(), which writes
        PREV["prompt_tokens_total"] and friends -- the very keys the old single-resident view keeps,
        so the router's per-model figures would mix into it (and the models into each other). The two
        averages are now computed straight from each block's totals; router_rows writes nothing to
        PREV, so none of those keys appear after it runs."""
        before = set(self.mod.PREV)
        self.mod.router_rows(self.data)
        for k in ("prompt_tokens_total", "prompt_seconds_total", "prompt_tokens_total_last",
                  "tokens_predicted_total", "tokens_predicted_seconds_total",
                  "tokens_predicted_total_last"):
            self.assertNotIn(k, self.mod.PREV, k)
        self.assertEqual(set(self.mod.PREV), before)   # router_rows added no PREV key at all

    def test_malformed_block_figures_dash_the_row_never_crash(self):
        """CHANGE (round 4, fix 5): a malformed block -- a totals field that is a string where a
        figure belongs, e.g. totals.prompt or totals.reused -- used to raise out of router_rows and
        kill the dashboard. Any block whose figures raise is now treated as missing for its row:
        dashes in every figure column; the other models are untouched and nothing is raised."""
        def m(data):
            data["blocks"][QWEN]["totals"]["reused"] = "many"    # a string figure trips the division
            data["blocks"][DEEPSEEK]["totals"]["prompt"] = "41"  # the review's example: prompt a string
        data = build_data()
        m(data)
        rows = {r["name"]: r for r in self.mod.router_rows(data)}   # must not raise
        for key in ("prefill", "generate", "cache", "reqs"):
            self.assertEqual(rows[QWEN][key], "-", key)   # the throwing block dashes its whole row
        self.assertIsNone(rows[QWEN]["cache_pct"])
        self.assertEqual(rows[DEEPSEEK]["prefill"], "-")   # prompt a string: no figure, dashes
        self.assertEqual(rows[DEEPSEEK]["cache"], "-")
        self.assertEqual(int(rows[MUSE]["reqs"]), 5)       # the untouched model keeps its REQS

    def test_router_functions_survive_non_dict_and_non_list_data(self):
        """CHANGE (round 4, fix 11): router_rows and router_lines are pure functions of the fetched
        dict and must never raise on a malformed one: metrics/cards/blocks that are not dicts and
        models/slots that are not lists are treated as empty."""
        for bad in ([], 5, "x", {}):
            data = {"metrics": bad, "cards": bad, "blocks": bad, "models": bad, "slots": bad}
            self.assertEqual(self.mod.router_rows(data), [], repr(bad))   # must not raise
            self.assertTrue(self.mod.router_lines(data, now=NOW), repr(bad))
        for key in ("metrics", "cards", "blocks", "models", "slots"):   # one bad key at a time
            data = build_data()
            data[key] = 5
            self.mod.router_rows(data)                                   # must not raise
            self.mod.router_lines(data, now=NOW)

    def test_non_string_state_is_unknown_not_a_dict_key(self):
        """CHANGE (round 4, fix 11): a live.state or a slot "state" that is not a string -- a list,
        say -- is treated as unknown ("-" for the model row, "busy" for the slot) and never used as a
        dict key, which would raise TypeError on an unhashable value."""
        data = build_data()
        data["blocks"][QWEN]["live"]["state"] = ["generating"]     # an unhashable live.state
        for s in data["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s.update(is_processing=True, state=["decoding"])   # an unhashable slot state
        rows = {r["name"]: r for r in self.mod.router_rows(data)}   # must not raise
        self.assertEqual(rows[QWEN]["state"], "-")
        lines = self.mod.router_lines(data, now=NOW)                # must not raise
        self.assertTrue(any("● busy" in ln for ln in lines), lines)

    def test_duplicate_model_ids_keep_the_first(self):
        """CHANGE (round 4, fix 15): duplicate model ids in /v1/models -- keep the first entry and
        drop the rest, in the table and the slot groups: exactly one row per model id."""
        self.mod.COLOR_ON = False
        def m(data):
            data["models"].append(dict(data["models"][0]))   # a second copy of the first model
        data = build_data()
        m(data)
        rows = self.mod.router_rows(data)
        names = [r["name"] for r in rows]
        self.assertEqual(len(names), len(set(names)), names)   # one row per model id
        self.assertEqual(sorted(names), sorted(MODELS))
        lines = self.mod.router_lines(data, now=NOW)
        hi = lines.index(TABLE_HEADER)
        table = [ln for ln in lines[hi + 1:] if ln.startswith("[")]   # the model rows
        self.assertEqual(len(table), len(MODELS))
        tags = expect_tags(data["models"])
        for t in set(tags.values()):
            self.assertEqual(sum(1 for ln in table if ln.startswith(f"[{t}] ")), 1, t)

    # ---- the MODE GPU column (round 6): the gpu_mode of the model's /slots rows with its cards ----

    def test_mode_split_two_cards(self):
        """CHANGE (round 6): the 5-wide GPU column became a 10-wide MODE GPU column naming how the
        model sits on its cards. /slots rows with the model's resident and gpu_mode "split", the
        model on cards 0 and 1: the cell reads "split 0,1", in the row and in the row dict."""
        self.mod.COLOR_ON = False
        def m(data):
            data["cards"][1]["residents"] = list(data["cards"][1]["residents"]) + [QWEN]
            for s in data["slots"]:
                if s["resident"] == QWEN:
                    s["gpu_mode"] = "split"
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["cards"], "0,1")
        self.assertEqual(by_name[QWEN]["gpu"], "split 0,1")
        lines = self.mod.router_lines(data, now=NOW)
        row = next(ln for ln in lines if ln.startswith("[Q] "))
        self.assertIn("split 0,1", row)
        self.assertEqual(row, expect_row(QWEN, data))

    def test_mode_pool_two_cards_and_single_one_card(self):
        """CHANGE (round 6): a model pooled on cards 0 and 1 reads "pool 0,1"; a single-card model
        whose /slots rows carry gpu_mode "single" reads "single 1" -- the mode before the cards."""
        self.mod.COLOR_ON = False
        def m(data):
            data["cards"][1]["residents"] = list(data["cards"][1]["residents"]) + [QWEN]
            for s in data["slots"]:
                if s["resident"] == QWEN:
                    s["gpu_mode"] = "pool"
                elif s["resident"] == DEEPSEEK:
                    s["gpu_mode"] = "single"   # the fixtures already say so; set it explicitly
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["gpu"], "pool 0,1")
        self.assertEqual(by_name[DEEPSEEK]["gpu"], "single 1")
        lines = self.mod.router_lines(data, now=NOW)
        self.assertEqual(next(ln for ln in lines if ln.startswith("[Q] ")),
                         expect_row(QWEN, data))
        self.assertEqual(next(ln for ln in lines if ln.startswith("[D] ")),
                         expect_row(DEEPSEEK, data))

    def test_no_mode_leaves_the_cards_alone(self):
        """CHANGE (round 6): no mode means the cards text alone, as today -- an older router's
        /slots rows without the "gpu_mode" field, or no rows for the model at all: "0,1" for a
        model on cards 0 and 1, "1" for one on card 1, "-" for one no card holds."""
        def m(data):
            data["cards"][1]["residents"] = list(data["cards"][1]["residents"]) + [QWEN]
            for s in data["slots"]:
                s.pop("gpu_mode", None)
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["gpu"], "0,1")
        self.assertEqual(by_name[DEEPSEEK]["gpu"], "1")
        self.assertEqual(by_name[MUSE]["gpu"], "-")   # no card holds it, no /slots row names it

    def test_mode_tensor_four_cards(self):
        """CHANGE (round 6): four cards shorten the card list to first card + "+N" before the mode
        is prefixed, so gpu_mode "tensor" reads "tensor 0+3" -- exactly the 10-column cell -- and
        the row stays within 80 columns."""
        self.mod.COLOR_ON = False
        def m(data):
            for idx in (2, 3):   # two more cards, both holding qwen
                data["cards"][idx] = {"reserved_by": None, "residents": [QWEN], "free_mib": 1}
            data["cards"][0]["residents"] = [QWEN]
            data["cards"][1]["residents"] = [DEEPSEEK, QWEN]
            for s in data["slots"]:
                if s["resident"] == QWEN:
                    s["gpu_mode"] = "tensor"
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["gpu"], "tensor 0+3")
        lines = self.mod.router_lines(data, now=NOW)
        row = next(ln for ln in lines if ln.startswith("[Q] "))
        self.assertIn("tensor 0+3", row)
        self.assertLessEqual(len(row), 80)
        self.assertEqual(row, expect_row(QWEN, data))

    def test_malformed_slots_fall_back_to_the_cards(self):
        """CHANGE (round 6): the MODE GPU cell never raises on malformed /slots data: a slots that
        is not a list, rows that are strings or not dicts, a gpu_mode that is not a non-empty
        string (5, "", None) all leave the cards text alone -- "0", "1", "-" -- in the rows and in
        the rendered lines, which stay within 80."""
        cases = [None, 5, "split", {}, {"resident": QWEN, "gpu_mode": "split"},
                 ["split 0,1", None, 5],
                 [{"resident": QWEN, "gpu_mode": 5}],
                 [{"resident": QWEN, "gpu_mode": ""}],
                 [{"resident": QWEN, "gpu_mode": None}],
                 [{"resident": QWEN}, {"resident": DEEPSEEK}],
                 [{"gpu_mode": "split"}]]
        for bad in cases:
            data = build_data()
            data["slots"] = bad
            rows = {r["name"]: r for r in self.mod.router_rows(data)}   # must not raise
            self.assertEqual(rows[QWEN]["gpu"], "0", repr(bad))
            self.assertEqual(rows[DEEPSEEK]["gpu"], "1", repr(bad))
            self.assertEqual(rows[MUSE]["gpu"], "-", repr(bad))
            lines = self.mod.router_lines(data, now=NOW)   # must not raise
            for ln in lines:
                self.assertLessEqual(len(ln), 80, (repr(bad), ln))

    def test_mode_takes_the_first_row_that_names_the_model(self):
        """CHANGE (round 6): the mode is the gpu_mode of the FIRST /slots row (in list order) whose
        "resident" equals the model id and whose "gpu_mode" is a non-empty string: a row of another
        model, and a row of this model without a usable gpu_mode, never name it."""
        def m(data):
            data["slots"] = [
                {"resident": DEEPSEEK, "gpu_mode": "tensor"},      # another model's row, first
                {"resident": QWEN, "gpu_mode": 5},                 # this model, no usable mode
                {"resident": QWEN, "gpu_mode": ""},                # this model, an empty mode
                {"resident": QWEN, "gpu_mode": "peer"},            # the first usable one
            ]
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["gpu"], "peer 0")
        self.assertEqual(by_name[DEEPSEEK]["gpu"], "tensor 1")
        self.assertEqual(by_name[MUSE]["gpu"], "-")

    def test_mode_cell_cuts_when_it_still_does_not_fit(self):
        """CHANGE (round 6): the MODE GPU cell is 10 wide. Cards "10,11" with gpu_mode "tensor"
        would read "tensor 10,11" (12 chars): the first-card + "+N" form brings it to
        "tensor 10+1" (11), still over, so the "~" cut takes it to "tensor 10~"."""
        def m(data):
            data["cards"] = {10: {"reserved_by": None, "residents": [QWEN], "free_mib": 1},
                             11: {"reserved_by": None, "residents": [QWEN], "free_mib": 1}}
            for s in data["slots"]:
                if s["resident"] == QWEN:
                    s["gpu_mode"] = "tensor"
        data = build_data()
        m(data)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["gpu"], "tensor 10~")
        self.assertEqual(len(by_name[QWEN]["gpu"]), 10)


class RouterTagsTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()

    def test_fixture_tags(self):
        """The fixtures' three models in /v1/models order take their first free letters:
        deepseek -> D, muse-glimmer-1.5 -> M, qwen4-35b-a3b -> Q."""
        data = build_data()
        tags, order = self.mod.router_tags(data["models"])
        self.assertEqual(tags, expect_tags(data["models"]))
        self.assertEqual(order, [DEEPSEEK, MUSE, QWEN])   # the order picks the colours
        self.assertEqual(tags[DEEPSEEK], "D")
        self.assertEqual(tags[MUSE], "M")
        self.assertEqual(tags[QWEN], "Q")

    def test_collision_gets_the_next_letter(self):
        models = [{"id": "qwen4-35b-a3b"}, {"id": "quick-think"}]
        tags, _ = self.mod.router_tags(models)
        self.assertEqual(tags["qwen4-35b-a3b"], "Q")
        self.assertEqual(tags["quick-think"], "U")   # q taken, u is the next free letter

    def test_digit_fallback_when_letters_run_out(self):
        models = [{"id": "a"}, {"id": "ab"}, {"id": "ba"}]
        tags, _ = self.mod.router_tags(models)
        self.assertEqual((tags["a"], tags["ab"], tags["ba"]), ("A", "B", "0"))

    def test_tags_stable_when_the_loaded_set_changes(self):
        data = build_data()
        tags0, _ = self.mod.router_tags(data["models"])
        for m in data["models"]:   # nothing loaded any more
            m["status"] = {"value": "unloaded"}
        tags1, _ = self.mod.router_tags(data["models"])
        self.assertEqual(tags0, tags1)


class K4Test(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()

    def test_boundaries(self):
        """The written rule at its boundaries: whole below 1000, one decimal k below 10000, whole
        k below a million, one decimal M above; a dash for missing or not-a-number."""
        cases = [(999, "999"), (1000, "1.0k"), (9999, "10.0k"), (10000, "10k"),
                 (999999, "1000k"), (1000000, "1.0M"), (1500000, "1.5M"),
                 (0, "0"), (None, "-"), ("x", "-"), (True, "-")]
        for v, want in cases:
            self.assertEqual(self.mod.k4(v), want, v)


class RouterLinesTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()
        self.data = build_data()
        self.lines = self.mod.router_lines(self.data, now=NOW)

    def test_every_line_within_80(self):
        for ln in self.lines:
            self.assertLessEqual(len(ln), 80, ln)

    def test_header(self):
        """busy 0/4 + 0/6 = 0/10 over the two loaded models' blocks, queue 0+0+0, ready 3/3,
        the clock from the now argument."""
        self.assertEqual(self.lines[0], expect_header(self.data, NOW))
        self.assertIn("busy 0/10", self.lines[0])
        self.assertIn("queue 0", self.lines[0])
        self.assertIn("ready 3/3", self.lines[0])

    def test_header_queue_counts_the_router_queue_once(self):
        """CHANGE (round 4): the header's queue is the router's own waiting turns -- the unqualified
        /metrics live.queue's length, 0 when that is not a list -- plus every model's engine-side
        queue (its block's live.queued minus the router turns that block lists in its own
        live.queue), never the router queue counted once per model block."""
        def m(data):
            turn = {"model": QWEN, "id": "t1"}
            data["metrics"]["live"]["queue"] = [turn]   # one router turn, unqualified
            for mid in MODELS:
                live = data["blocks"][mid].setdefault("live", {})
                live["queued"] = 1
                live["queue"] = [turn]   # every block lists the same one router turn

        def m2(data):
            m(data)
            live = data["blocks"][QWEN]["live"]
            live["queued"] = 2
            live["queue"] = []   # an engine-side turn of its own, no router turn listed

        data = build_data()
        m(data)
        self.assertRegex(self.mod.router_lines(data, now=NOW)[0], r"queue 1(?:\s|$)")
        data2 = build_data()
        m2(data2)
        self.assertRegex(self.mod.router_lines(data2, now=NOW)[0], r"queue 3(?:\s|$)")

    def test_table(self):
        self.assertIn(TABLE_HEADER, self.lines)
        hi = self.lines.index(TABLE_HEADER)
        rows = self.lines[hi + 1:hi + 1 + len(MODELS)]
        self.assertEqual([r[:24].strip() for r in rows],
                         [f"[Q] {QWEN}".strip(), f"[D] {DEEPSEEK}", f"[M] {MUSE}"])
        for mid in MODELS:
            self.assertIn(expect_row(mid, self.data), rows, mid)

    def test_table_numbers_right_aligned(self):
        """CHANGE 3: BUSY, PREFILL, GEN, CACHE, REQS right-aligned in their columns, the headings
        right-aligned over them; MODEL, STATE, MODE GPU stay left; the rows stay within 80. The
        MODE GPU column is 10 wide between STATE and the figure fields (round 6)."""
        self.assertIn(TABLE_HEADER, self.lines)
        hi = self.lines.index(TABLE_HEADER)
        rows = self.lines[hi + 1:hi + 1 + len(MODELS)]
        self.assertEqual(TABLE_HEADER[45:50], " BUSY")     # the headings sit right-aligned over
        self.assertEqual(TABLE_HEADER[51:59], " PREFILL")  # the 5/8/8/5/5-column figure fields
        self.assertEqual(TABLE_HEADER[60:68], "     GEN")
        self.assertEqual(TABLE_HEADER[69:74], "CACHE")
        self.assertEqual(TABLE_HEADER[75:80], " REQS")
        tags = expect_tags(self.data["models"])
        for row in rows:   # the rows come in display order, not MODELS order
            mid = next(m for m in MODELS if row[1] == tags[m])
            self.assertEqual(row, expect_row(mid, self.data), mid)
            self.assertLessEqual(len(row), 80)
            self.assertTrue(row[4:23].startswith(mid[:19]), mid)   # MODEL stays left-aligned
            for edge in (49, 58, 67, 73, 79):   # every figure reaches its column's right edge
                self.assertNotEqual(row[edge], " ", (mid, edge))

    def test_gpu_column_truncates_many_cards(self):
        """CHANGE (round 4, fix 7): a model on many cards overflowed the row -- its card list ran
        past the column and the "~" cut took the tail off (REQS was lost). The card list shows its
        first card plus "+N" when the joined list is longer than 5 chars: four cards read 0+3, and
        inside the 10-wide MODE GPU column (round 6) with the model's gpu_mode they read
        "single 0+3"."""
        def m(data):
            for idx in (2, 3):   # two more cards, both holding qwen
                data["cards"][idx] = {"reserved_by": None, "residents": [QWEN], "free_mib": 1}
            data["cards"][0]["residents"] = [QWEN]
            data["cards"][1]["residents"] = [DEEPSEEK, QWEN]
        data = build_data()
        m(data)
        lines = self.mod.router_lines(data, now=NOW)
        row = next(ln for ln in lines if ln.startswith("[Q] "))
        self.assertIn("0+3", row)             # four cards -> first card + "+3"
        self.assertNotIn("0,1,2,3", row)
        self.assertLessEqual(len(row), 80)
        self.assertFalse(row.endswith("~"), row)   # the row is no longer cut

    def test_gpu_line_recomputed(self):
        """GPU0: util 0, 46/95 GiB whole, resident qwen -> [Q]; GPU1: util 6, 90/95 GiB,
        resident deepseek -> [D]; the two segments two spaces apart, no swap event in the fixtures."""
        self.assertIn(expect_gpu_line(self.data), self.lines)
        self.assertFalse(any("swap" in ln for ln in self.lines))

    def test_footer(self):
        self.assertEqual(self.lines[-1], FOOTER)
        self.assertTrue(self.lines[-1].endswith("Ctrl+C to exit."))

    def test_header_is_the_target_header_and_every_line_fits(self):
        """CHANGE (round 6): the MODE GPU column re-lays the table -- "MODE GPU" ljust 10 between
        STATE and the figure columns -- and the header is exactly the target header of the spec;
        every table line and the footer stay within 80 columns."""
        self.mod.COLOR_ON = False
        target = ("    MODEL               STATE      MODE GPU   BUSY  PREFILL      GEN CACHE  REQS")
        self.assertEqual(TABLE_HEADER, target)
        lines = self.mod.router_lines(self.data, now=NOW)
        self.assertIn(target, lines)
        hi = lines.index(target)
        table = [ln for ln in lines[hi + 1:] if ln.startswith("[")]   # the model rows
        self.assertEqual(len(table), len(MODELS))
        for ln in (lines[hi], *table, lines[-1]):
            self.assertLessEqual(len(ln), 80, ln)
        self.assertEqual(lines[-1], FOOTER)

    def test_separators(self):
        self.assertEqual(self.lines.count(SEP), 2)   # one before the slot groups, one before the footer


class RouterSwapTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()

    def lines(self, mutate=None, history=None, now=NOW):
        data = build_data()
        if mutate:
            mutate(data)
        return self.mod.router_lines(data, history=history, now=now), data

    def swap_ops_from_sample(self):
        """The swaps-sample.jsonl file through the module's own reader: a temp dir with the
        fixture copied under the swaps.*.jsonl name, newest first."""
        d = Path(tempfile.mkdtemp(prefix="router-swaps-test-"))
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "swaps.2026-12-20.jsonl").write_text((DATA / "swaps-sample.jsonl").read_text())
        return self.mod.swap_history(d, 8)

    @staticmethod
    def hhmm(at):
        return time.strftime("%H:%M", time.localtime(at))

    # ---- a swap running in the unqualified /metrics ----

    def test_swap_running_from_metrics(self):
        def m(data):
            data["metrics"]["swap"] = {"from": MUSE, "to": QWEN, "phase": "loading",
                                       "elapsed_s": 8.2, "waiting": 2}
        lines, data = self.lines(m)
        text = "now [M]→[Q] loading 8.2s, 2 waiting"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[QWEN]["state"], "loading")    # swap.to names the model being loaded
        self.assertEqual(by_name[MUSE]["state"], "unloaded")   # phase is loading, not unloading

    def test_swap_running_without_from_and_without_waiting(self):
        def m(data):
            data["metrics"]["swap"] = {"to": QWEN, "phase": "loading", "elapsed_s": 8.2,
                                       "waiting": 0}
        lines, data = self.lines(m)
        self.assertIn(expect_gpu_line(data) + "   swap now →[Q] loading 8.2s", lines)
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)

    def test_swap_unloading_state_column(self):
        def m(data):
            data["metrics"]["swap"] = {"from": MUSE, "to": QWEN, "phase": "unloading"}
        lines, data = self.lines(m)
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertEqual(by_name[MUSE]["state"], "unloading")   # swap.from unloading
        hi = lines.index(TABLE_HEADER)
        # muse is the third row; the state cell is cut/ljust 10 now (round 6), so the 11-char
        # "● unloading" shows cut: "● unloadi~"
        self.assertIn("● unloadi~", lines[hi + 3])

    def test_swap_target_keeps_its_own_state_while_unloading(self):
        """CHANGE (round 4, fix 12): the swap target reads "loading" only while swap.phase is
        "loading". During "unloading" the target keeps its own state (its /v1/models status), not
        "loading"; the from model still reads "unloading"."""
        def m(data):
            data["metrics"]["swap"] = {"from": DEEPSEEK, "to": MUSE, "phase": "unloading"}
        data = build_data()
        m(data)
        swap = data["metrics"]["swap"]
        by_name = {r["name"]: r for r in self.mod.router_rows(data)}
        self.assertNotEqual(by_name[MUSE]["state"], "loading")                 # the target is not loading
        self.assertEqual(by_name[MUSE]["state"], expect_state(MUSE, data, swap))   # it keeps its own
        self.assertEqual(by_name[MUSE]["state"], "unloaded")                   # muse's /v1/models status
        self.assertEqual(by_name[DEEPSEEK]["state"], "unloading")              # swap.from still unloads

    def test_swap_line_moves_to_its_own_line_when_too_long(self):
        def m(data):   # four cards make the GPU part long enough to push a swap part over 80
            for i in (2, 3):
                data["cards"][i] = {"reserved_by": None, "residents": [], "free_mib": None}
            data["metrics"]["swap"] = {"from": MUSE, "to": QWEN, "phase": "loading",
                                       "elapsed_s": 8.2, "waiting": 2}
        lines, data = self.lines(m)
        gp = expect_gpu_line(data)
        self.assertIn(gp, lines)
        self.assertIn("swap now [M]→[Q] loading 8.2s, 2 waiting", lines)
        self.assertFalse(any(ln.startswith(gp + "   swap") for ln in lines))
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)

    # ---- the newest op from the swap history, passed in as an argument ----

    def test_swap_history_plain_load(self):
        ops = self.swap_ops_from_sample()   # newest: the ok load of qwen on card 0, 14.1 s
        lines, data = self.lines(history=ops)
        text = f"{self.hhmm(ops[0]['at'])} [Q] load →0 14.1s"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_swap_history_replace(self):
        ops = self.swap_ops_from_sample()
        window = ops[2:6]   # newest here: the ok load of deepseek on card 1 after its unload
        replace = self.mod.swap_replace_of(window)
        self.assertIsNotNone(replace)
        lines, data = self.lines(history=window)
        total = round(replace["duration_s"] + window[0]["duration_s"], 1)
        text = f"{self.hhmm(window[0]['at'])} [D] 0,1→1 for [M] {total}s"
        self.assertEqual(text, f"{self.hhmm(window[0]['at'])} [D] 0,1→1 for [M] 30.9s")
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_swap_history_unload_with_for(self):
        ops = self.swap_ops_from_sample()
        window = ops[1:2]   # the ok unload of muse on card 0 for qwen, 1.0 s
        lines, data = self.lines(history=window)
        text = f"{self.hhmm(window[0]['at'])} [M] unload 0 for [Q] 1.0s"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_swap_history_failed(self):
        ops = self.swap_ops_from_sample()
        window = ops[7:]   # the failed load of deepseek on card 0, 29.7 s
        lines, data = self.lines(history=window)
        text = f"{self.hhmm(window[0]['at'])} [D] load →0 29.7s FAILED"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_swap_history_running_op(self):
        at = NOW - 25.0
        ops = [{"at": at, "kind": "load", "model": QWEN, "cards": (1,), "for": None,
                "duration_s": None, "result": None, "running": True},
               {"at": at - 60, "kind": "load", "model": MUSE, "cards": (0,), "for": None,
                "duration_s": 2.0, "result": "ok", "running": False}]
        lines, data = self.lines(history=ops, now=NOW)
        text = f"{self.hhmm(at)} [Q] loading →1 25.0s so far"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])
        ops[0]["kind"] = "unload"
        lines, data = self.lines(history=copy.deepcopy(ops), now=NOW)
        text = f"{self.hhmm(at)} [Q] unloading 1 25.0s so far"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_swap_history_untagged_long_name(self):
        at = NOW - 10.0
        ops = [{"at": at, "kind": "load", "model": "z" * 40, "cards": (0,), "for": None,
                "duration_s": 3.0, "result": "ok", "running": False}]
        lines, data = self.lines(history=ops)
        text = f"{self.hhmm(at)} {'z' * 11}~ load →0 3.0s"
        self.assertEqual(expect_swap_lines(data, text),
                         [ln for ln in lines if "GPU0" in ln or ln.startswith("swap ")])

    def test_no_event_leaves_the_swap_part_out(self):
        lines, _ = self.lines()
        self.assertFalse(any("swap" in ln for ln in lines))


class RouterSlotsTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()
        self.mod.COLOR_ON = False   # the byte-exact expected lines are plain; the colour tests opt in

    def lines(self, mutate=None):
        data = build_data()
        if mutate:
            mutate(data)
        return self.mod.router_lines(data, now=NOW), data

    def test_one_line_idle_slot_with_record(self):
        """deepseek slot 0: ctx_used 56 of 716800, idle, the block's one finished record -- one
        line under the ┃D gutter carrying the record's figures, and no "last" line any more."""
        data = build_data()
        lines = self.mod.router_lines(data, now=NOW)
        row = next(s for s in data["slots"] if s["resident"] == DEEPSEEK and s["id"] == 0)
        rec = next(r for r in data["blocks"][DEEPSEEK]["requests"] if r["slot"] == 0)
        want = expect_slot_line("D", 0, row, rec)
        self.assertIn(want, lines)
        self.assertTrue(want.startswith("┃D s0  ○ idle"))
        self.assertIn("56/717k", want)          # k4(56) = "56", k4(716800) = "717k"
        self.assertIn("  41 in   0%", want)       # the record: prompt 41, reused 0
        self.assertIn(" ttft 0.03s   20 out  74.1 tok/s", want)
        self.assertFalse(any("last" in ln for ln in lines))   # the second line is gone
        self.assertLessEqual(len(want), 80)

    def test_idle_slot_without_record_draws_dashes(self):
        """qwen slot 1 holds context (ctx_used 136138) but no finished record: the line is still
        drawn, with a dash in every figure column."""
        lines, data = self.lines()
        row = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 1)
        want = expect_slot_line("Q", 1, row)
        self.assertIn(want, lines)
        self.assertTrue(want.startswith("┃Q s1  ○ idle"))
        self.assertIn("136k/524k", want)
        self.assertIn("   - in    - ttft     -    - out     - tok/s", want)
        self.assertLessEqual(len(want), 80)

    def test_record_goes_to_the_slot_that_ran_it_by_start_time(self):
        """CHANGE (round 4, fix 2): Basalt's record "slot" field is often only the lowest free index,
        so a finished record can name another slot's row. A busy row carries its start time as
        "started" and the record's "time" equals that start, so the record belongs to the row that
        really ran it. Frame 1 has qwen s2 busy with started=T; frame 2 has s2 idle and a record with
        time=T and slot=0: s2 shows it, s0 (the lowest free index) does not."""
        T = 1797739999.0
        data1 = build_data()
        for blk in data1["blocks"].values():   # nothing to hold from frame 1
            blk["requests"] = []
        for s in data1["slots"]:
            if s["resident"] == QWEN and s["id"] == 2:
                s.update(is_processing=True, state="decoding", started=T, tok_s=10.0, generated=5,
                         prompt_tokens=100, reused=0, ctx_used=1000)
        self.mod.router_lines(data1, now=NOW)   # frame 1 learns s2's start time

        data2 = build_data()
        rec = {"id": "r_time", "slot": 0, "time": T, "prompt_tokens": 200, "reused": 50,
               "ttft_s": 0.1, "output_tokens": 30, "decode_tok_s": 20.0}
        data2["blocks"][QWEN]["requests"] = [rec]
        lines = self.mod.router_lines(data2, now=NOW)
        row2 = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 2)
        want = expect_slot_line("Q", 2, row2, rec)
        self.assertIn(want, lines)                       # s2 ran it: it shows the record
        row0 = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 0)
        self.assertNotIn(expect_slot_line("Q", 0, row0, rec), lines)   # s0 never ran it
        self.assertLessEqual(len(want), 80)

    def test_record_lands_on_the_idle_row_its_size_fits_not_its_slot_number(self):
        """CHANGE (round 5, fix 1): Basalt's record "slot" field is often only the lowest free slot
        index, so the slot-number fallback puts a request on the wrong idle row. The context of an
        idle slot after a request is about that request's prompt_tokens + output_tokens: the
        fixture's qwen record r_0189 (slot 0 in the JSON, 177184 + 252 = 177436) fits slot 2
        (ctx_used 177430, diff 6 <= max(256, 2%)) but not slot 0 (ctx_used 173351, diff 4085 over
        the 3467 tolerance): it lands on s2, and s0 keeps its own newest fitting record instead."""
        lines, data = self.lines()
        recs = {r["id"]: r for r in data["blocks"][QWEN]["requests"]}
        rec = recs["r_0189"]
        row2 = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 2)
        row0 = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 0)
        total = rec["prompt_tokens"] + rec["output_tokens"]
        ctx2, ctx0 = row2["ctx_used"], row0["ctx_used"]
        self.assertLessEqual(abs(total - ctx2), max(256, 0.02 * ctx2))   # fits s2 ...
        self.assertGreater(abs(total - ctx0), max(256, 0.02 * ctx0))     # ... but not s0
        want = expect_slot_line("Q", 2, row2, rec)
        self.assertIn(want, lines)                       # s2's context is the record's
        self.assertNotIn(expect_slot_line("Q", 0, row0, rec), lines)   # s0 does not show it
        newest = recs["r_0190"]   # 173190 + 167 = 173357 fits s0's ctx_used 173351: s0's own newest
        self.assertIn(expect_slot_line("Q", 0, row0, newest), lines)
        self.assertLessEqual(len(want), 80)

    def test_record_that_fits_no_idle_row_is_placed_nowhere(self):
        """CHANGE (round 5, fix 1): the slot-number fallback places a record on the row it names
        only when the record actually fits that row. A 50000-token record naming slot 0, with no
        idle row whose context is within max(256, 2%) of 50000, is shown nowhere: the rows keep
        their context and draw dashes."""
        rec = {"id": "r_nowhere", "slot": 0, "time": 1797739200.0, "prompt_tokens": 50000,
               "reused": 0, "ttft_s": 0.1, "output_tokens": 0, "decode_tok_s": 10.0}
        def m(data):
            data["blocks"][QWEN]["requests"] = [rec]
        lines, data = self.lines(m)
        for sid in (0, 1, 2):
            row = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == sid)
            self.assertIn(expect_slot_line("Q", sid, row), lines)   # context kept, dashes
            self.assertNotIn(expect_slot_line("Q", sid, row, rec), lines)

    def test_two_equal_size_records_take_two_idle_rows_the_named_row_first(self):
        """CHANGE (round 5, fix 1): two idle rows whose context both fit two equal-size records:
        each record lands on one row -- the row its own slot number names while that row is still
        free, else the first fitting row in /slots order. Both records name slot 0 (Basalt's
        record "slot" is often only the lowest free index), so the second record fills the other
        fitting row instead of going unplaced as the old slot-number fallback left it."""
        a = {"id": "r_a", "slot": 0, "time": 1797739300.0, "prompt_tokens": 99900,
             "reused": 0, "ttft_s": 0.2, "output_tokens": 100, "decode_tok_s": 10.0}
        b = {"id": "r_b", "slot": 0, "time": 1797739290.0, "prompt_tokens": 99800,
             "reused": 0, "ttft_s": 0.3, "output_tokens": 200, "decode_tok_s": 12.0}
        def m(data):
            for s in data["slots"]:
                if s["resident"] == QWEN and s["id"] in (0, 1):
                    s["ctx_used"] = 100000
            data["blocks"][QWEN]["requests"] = [a, b]   # newest first
        lines, data = self.lines(m)
        row0 = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 0)
        row1 = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 1)
        self.assertIn(expect_slot_line("Q", 0, row0, a), lines)   # a on the row it names
        self.assertIn(expect_slot_line("Q", 1, row1, b), lines)   # b on the other fitting row
        self.assertNotIn(expect_slot_line("Q", 1, row1, a), lines)
        self.assertNotIn(expect_slot_line("Q", 0, row0, b), lines)

    def test_start_time_match_still_beats_the_size_match(self):
        """CHANGE (round 5, fix 1): the start-time match keeps priority over the new size match: a
        record whose "time" is a start time the map learned from a busy row belongs to that row
        even when its size fits another idle row. Frame 1 has qwen s2 busy with started=T; frame 2
        has s2 idle, s1's context set to the record's size (200 + 30 = 230), and a record with
        time=T: s2 shows it, s1 -- the row the size alone would pick -- keeps its dashes."""
        T = 1797739999.0
        data1 = build_data()
        for blk in data1["blocks"].values():   # nothing to hold from frame 1
            blk["requests"] = []
        for s in data1["slots"]:
            if s["resident"] == QWEN and s["id"] == 2:
                s.update(is_processing=True, state="decoding", started=T, tok_s=10.0, generated=5,
                         prompt_tokens=100, reused=0, ctx_used=1000)
        self.mod.router_lines(data1, now=NOW)   # frame 1 learns s2's start time
        data2 = build_data()
        for s in data2["slots"]:
            if s["resident"] == QWEN and s["id"] == 1:
                s["ctx_used"] = 230   # the record's size fits s1, but its start time names s2
        rec = {"id": "r_time_size", "slot": 0, "time": T, "prompt_tokens": 200, "reused": 50,
               "ttft_s": 0.1, "output_tokens": 30, "decode_tok_s": 20.0}
        data2["blocks"][QWEN]["requests"] = [rec]
        lines = self.mod.router_lines(data2, now=NOW)
        row2 = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 2)
        row1 = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 1)
        self.assertIn(expect_slot_line("Q", 2, row2, rec), lines)   # the start time names s2
        self.assertNotIn(expect_slot_line("Q", 1, row1, rec), lines)   # s1's size fit loses
        self.assertIn(expect_slot_line("Q", 1, row1), lines)   # s1 keeps context, dashes

    def test_rec_fits_row_boundaries(self):
        """rec_fits_row()'s tolerance: max(256, 2% of ctx_used), both numbers present. At a small
        ctx the 256 floor rules -- a diff of 256 fits, 257 does not. At a large ctx the 2% rules --
        a diff of exactly 2% fits, one token more does not. A missing prompt_tokens, output_tokens
        or ctx_used never fits."""
        fits = self.mod.rec_fits_row
        small = {"ctx_used": 1000}
        self.assertTrue(fits({"prompt_tokens": 1256, "output_tokens": 0}, small))    # diff 256
        self.assertFalse(fits({"prompt_tokens": 1257, "output_tokens": 0}, small))   # diff 257
        big = {"ctx_used": 100000}
        self.assertTrue(fits({"prompt_tokens": 98000, "output_tokens": 0}, big))     # diff 2000 = 2%
        self.assertFalse(fits({"prompt_tokens": 97999, "output_tokens": 0}, big))    # diff 2001
        self.assertFalse(fits({"output_tokens": 5}, small))            # no prompt_tokens
        self.assertFalse(fits({"prompt_tokens": 5}, small))            # no output_tokens
        self.assertFalse(fits({"prompt_tokens": 5, "output_tokens": 5}, {}))   # no ctx_used

    def test_qwen_slots_and_unused_fold(self):
        """qwen's three cached slots are in use, its three empty ones fold into one line at the
        end of the group; deepseek's empty slots fold the same way."""
        lines, _ = self.lines()
        self.assertIn("┃Q s3 s4 s5  · · ·", lines)
        self.assertIn("┃D s1 s2 s3  · · ·", lines)
        self.assertFalse(any(ln.startswith("┃M") for ln in lines))   # muse is not loaded: no group
        q, d = next(i for i, ln in enumerate(lines) if ln.startswith("┃Q")), \
            next(i for i, ln in enumerate(lines) if ln.startswith("┃D"))
        self.assertLess(q, d)   # groups follow the table order: qwen sits on card 0

    def test_replica_slot_ids_carry_their_cards(self):
        def m(data):
            for s in data["slots"]:
                if s["resident"] == DEEPSEEK:
                    s["cards"] = [0] if s["id"] == 0 else [1]
        lines, data = self.lines(m)
        row = next(s for s in data["slots"] if s["resident"] == DEEPSEEK and s["id"] == 0)
        rec = next(r for r in data["blocks"][DEEPSEEK]["requests"] if r["slot"] == 0)
        want = expect_slot_line("D", 0, row, rec, replica=True)
        self.assertIn(want, lines)
        self.assertTrue(want.startswith("┃D s0@0"), want)
        self.assertLessEqual(len(want), 80)

    def test_one_space_always_follows_the_slot_field(self):
        """CHANGE (round 4, fix 6): a replica slot id of four characters or more ran straight into the
        state word ("s0@0,1○ idle"), because ljust(4) pads nothing once the id fills the field. The
        slot field now always carries one space after it: the id is left-aligned in 4 when shorter and
        gets a single trailing space when longer."""
        def m(data):
            for s in data["slots"]:
                if s["resident"] == QWEN and s["id"] == 0:
                    s["cards"] = [0, 1]   # a two-card replica: the id reads "s0@0,1", six chars
        lines, data = self.lines(m)
        ln = next((ln for ln in lines if ln.startswith("┃Q s0@0,1")), None)
        self.assertIsNotNone(ln, lines)
        self.assertIn("s0@0,1 ○ idle", ln)     # one space between the id field and the state word
        self.assertNotIn("s0@0,1○ idle", ln)
        row = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 0)
        rec = next(r for r in data["blocks"][QWEN]["requests"] if r["slot"] == 0)
        self.assertIn(expect_slot_line("Q", 0, row, rec, replica=True), lines)

    def test_held_record_survives_the_requests_list(self):
        """The router keeps only ~12 records per model: qwen slot 0 (ctx emptied here, its record
        kept in PREV["router_last"]) keeps its one line even once the block lists no record. The
        record is a 240-token one -- the most an emptied slot's ctx_used 0 can fit, since round 5
        places a record only where it fits."""
        rec = {"id": "r_held", "slot": 0, "time": 1797739000.0, "prompt_tokens": 200, "reused": 0,
               "ttft_s": 0.2, "output_tokens": 40, "decode_tok_s": 30.0}
        def m(data):
            for s in data["slots"]:
                if s["resident"] == QWEN and s["id"] == 0:
                    s["ctx_used"] = 0
        data = build_data()
        m(data)
        data["blocks"][QWEN]["requests"] = [rec]
        row = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 0)
        want = expect_slot_line("Q", 0, row, rec)
        first = self.mod.router_lines(data, now=NOW)
        self.assertIn(want, first)
        data2 = build_data()
        m(data2)
        for blk in data2["blocks"].values():   # the record drops out of every block
            blk["requests"] = []
        second = self.mod.router_lines(data2, now=NOW)
        self.assertIn(want, second)        # the held record keeps the slot's line
        self.assertIn("┃Q s3 s4 s5  · · ·", second)
        for ln in second:
            self.assertLessEqual(len(ln), 80, ln)

    def test_held_records_cleared_when_the_model_moves(self):
        """CHANGE (round 4, fix 8): a model's held records outlive a re-place. When its set of cards
        changes from the last frame, the held records are from the previous placement: clear them, so
        the slot falls back to dashes instead of showing the old record."""
        rec = {"id": "r_move", "slot": 0, "time": 1797739000.0, "prompt_tokens": 300, "reused": 0,
               "ttft_s": 0.2, "output_tokens": 40, "decode_tok_s": 30.0}
        data1 = build_data()
        data1["blocks"][QWEN]["requests"] = [rec]
        for s in data1["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s["ctx_used"] = 300
        first = self.mod.router_lines(data1, now=NOW)
        row0 = next(s for s in data1["slots"] if s["resident"] == QWEN and s["id"] == 0)
        self.assertIn(expect_slot_line("Q", 0, row0, rec), first)   # shown, and held
        data2 = build_data()
        data2["blocks"][QWEN]["requests"] = []
        for c in data2["cards"].values():   # qwen no longer sits on card 0 ...
            res = c.get("residents")
            if isinstance(res, list) and QWEN in res:
                c["residents"] = [n for n in res if n != QWEN]
        data2["cards"][1]["residents"] = (data2["cards"][1].get("residents") or []) + [QWEN]
        for s in data2["slots"]:            # ... it was re-placed on card 1
            if s["resident"] == QWEN and s["id"] == 0:
                s["ctx_used"] = 300
        second = self.mod.router_lines(data2, now=NOW)
        row0b = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 0)
        self.assertNotIn(expect_slot_line("Q", 0, row0b, rec), second)   # the old record is gone
        self.assertIn(expect_slot_line("Q", 0, row0b), second)           # s0 draws its dashes

    def test_held_records_cleared_when_the_block_restarts(self):
        """CHANGE (round 4, fix 8): a model's held records outlive a router restart. When its block's
        totals.since changes, the held records are from the previous run: clear them."""
        rec = {"id": "r_restart", "slot": 0, "time": 1797739000.0, "prompt_tokens": 300, "reused": 0,
               "ttft_s": 0.2, "output_tokens": 40, "decode_tok_s": 30.0}
        data1 = build_data()
        data1["blocks"][QWEN]["requests"] = [rec]
        for s in data1["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s["ctx_used"] = 300
        first = self.mod.router_lines(data1, now=NOW)
        row0 = next(s for s in data1["slots"] if s["resident"] == QWEN and s["id"] == 0)
        self.assertIn(expect_slot_line("Q", 0, row0, rec), first)
        data2 = build_data()
        data2["blocks"][QWEN]["requests"] = []
        data2["blocks"][QWEN]["totals"]["since"] = 1797739528   # the router restarted: a new since
        for s in data2["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s["ctx_used"] = 300
        second = self.mod.router_lines(data2, now=NOW)
        row0b = next(s for s in data2["slots"] if s["resident"] == QWEN and s["id"] == 0)
        self.assertNotIn(expect_slot_line("Q", 0, row0b, rec), second)
        self.assertIn(expect_slot_line("Q", 0, row0b), second)

    def test_busy_row_does_not_claim_a_slot_number_record(self):
        """CHANGE (round 4, fix 13): a BUSY row never claims a slot-number record -- it shows its own
        live figures -- so the record falls to the first IDLE row of that model with the slot id. A
        busy slot-0 replica on card 0 and an idle slot-0 replica on card 1: the idle one shows it."""
        rec = {"id": "r_busy", "slot": 0, "time": 1797739000.0, "prompt_tokens": 300, "reused": 0,
               "ttft_s": 0.2, "output_tokens": 40, "decode_tok_s": 30.0}
        def m(data):
            data["blocks"][QWEN]["requests"] = [rec]
            qr = [s for s in data["slots"] if s["resident"] == QWEN]
            qr[0].update(id=0, cards=[0], is_processing=True, state="decoding", tok_s=50.0,
                         generated=10, prompt_tokens=1000, reused=0, ctx_used=1000)
            qr[1].update(id=0, cards=[1], is_processing=False, state="idle", ctx_used=500)
        data = build_data()
        m(data)
        lines = self.mod.router_lines(data, now=NOW)
        row_idle = next(s for s in data["slots"] if s["resident"] == QWEN and s.get("cards") == [1])
        self.assertIn(expect_slot_line("Q", 0, row_idle, rec, replica=True), lines)
        self.assertEqual(sum(1 for ln in lines if "300 in" in ln), 1)   # exactly one row shows it

    def test_record_appears_on_exactly_one_row_across_an_order_flip(self):
        """CHANGE (round 4, fix 13): a record already shown on one row this frame is never shown on
        another, and held records are keyed per row. Two idle replicas share slot id 0 on cards 0 and
        1; flip their /slots order between frames -- the record moves to the new first idle row and
        appears on exactly one row, never on both."""
        rec = {"id": "r_flip", "slot": 0, "time": 1797739000.0, "prompt_tokens": 400, "reused": 100,
               "ttft_s": 0.3, "output_tokens": 50, "decode_tok_s": 40.0}

        def setup(data, flip):
            data["blocks"][QWEN]["requests"] = [rec]
            qr = [s for s in data["slots"] if s["resident"] == QWEN]
            a, b = qr[0], qr[1]
            a.update(id=0, cards=[0], is_processing=False, state="idle", ctx_used=500)
            b.update(id=0, cards=[1], is_processing=False, state="idle", ctx_used=600)
            if flip:
                i, j = data["slots"].index(a), data["slots"].index(b)
                data["slots"][i], data["slots"][j] = b, a

        data1 = build_data()
        setup(data1, flip=False)
        first = self.mod.router_lines(data1, now=NOW)
        rowA = next(s for s in data1["slots"] if s["resident"] == QWEN and s.get("cards") == [0])
        self.assertIn(expect_slot_line("Q", 0, rowA, rec, replica=True), first)

        data2 = build_data()
        setup(data2, flip=True)
        second = self.mod.router_lines(data2, now=NOW)
        rowB = next(s for s in data2["slots"] if s["resident"] == QWEN and s.get("cards") == [1])
        self.assertIn(expect_slot_line("Q", 0, rowB, rec, replica=True), second)   # moved to card 1
        rowA2 = next(s for s in data2["slots"] if s["resident"] == QWEN and s.get("cards") == [0])
        self.assertNotIn(expect_slot_line("Q", 0, rowA2, rec, replica=True), second)
        self.assertEqual(sum(1 for ln in second if "400 in" in ln), 1)   # exactly one row shows it

    def test_decoding_slot_line_from_the_row(self):
        """A decoding slot's figures come from its own /slots row, not from any record: prompt,
        reused, ttft_s, generated and tok_s of the mutated row."""
        def m(data):
            for s in data["slots"]:
                if s["resident"] == DEEPSEEK and s["id"] == 0:
                    s.update(is_processing=True, state="decoding", tok_s=470.5, generated=1388,
                             prompt_tokens=163840, reused=81920, ttft_s=0.03, ctx_used=134144)
        lines, data = self.lines(m)
        row = next(s for s in data["slots"] if s["resident"] == DEEPSEEK and s["id"] == 0)
        want = expect_slot_line("D", 0, row)
        self.assertIn(want, lines)
        self.assertTrue(want.startswith("┃D s0  ● gen"))
        self.assertIn("164k in  50%", want)          # k4(163840) = "164k", cached 50%
        self.assertIn(" ttft 0.03s 1388 tok 470.5 tok/s", want)
        self.assertLessEqual(len(want), 80)

    def test_prefill_slot_line(self):
        """A prefill slot shows the read progress -- " read " + k4(prefill_done)/k4(prompt_tokens)
        of the row -- and no ttft part."""
        def m(data):
            for s in data["slots"]:
                if s["resident"] == DEEPSEEK and s["id"] == 0:
                    s.update(is_processing=True, state="prefill", prefill_done=12000,
                             prompt_tokens=40000, reused=8000, ctx_used=12000)
        lines, data = self.lines(m)
        row = next(s for s in data["slots"] if s["resident"] == DEEPSEEK and s["id"] == 0)
        want = expect_slot_line("D", 0, row)
        self.assertIn(want, lines)
        self.assertTrue(want.startswith("┃D s0  ● pre"))
        self.assertIn(" 40k in  20%", want)
        self.assertIn(" read 12k/40k", want)
        self.assertNotIn("ttft", want)
        self.assertLessEqual(len(want), 80)

    def test_busy_other_state_is_in_cached_only(self):
        """A slot processing under any other state shows "● busy" and in/cached, then nothing."""
        def m(data):
            for s in data["slots"]:
                if s["resident"] == DEEPSEEK and s["id"] == 0:
                    s.update(is_processing=True, state="swapping", ctx_used=1024)
        lines, data = self.lines(m)
        row = next(s for s in data["slots"] if s["resident"] == DEEPSEEK and s["id"] == 0)
        want = expect_slot_line("D", 0, row)
        self.assertIn(want, lines)
        self.assertIn("● busy", want)
        self.assertNotIn("ttft", want)
        self.assertTrue(want.endswith("   0 in    -"), want)   # the row's prompt_tokens 0, no reused
        self.assertLessEqual(len(want), 80)

    def test_long_values_stay_within_80_via_the_fit_rule(self):
        """prompt 1.5M, out 120000, ttft 2000 s, rate 12000: the six-char out overflows the
        80-column line, so the fit rule drops the " ttft <t>" part and the line still fits. The
        record totals 1620000 tokens, so slot 0's context is set to that -- since round 5 a record
        is placed only where it fits."""
        rec = {"id": "r_x", "slot": 0, "prompt_tokens": 1500000, "reused": 1500000,
               "ttft_s": 2000.0, "output_tokens": 120000, "decode_tok_s": 12000.0}
        data = build_data()
        for s in data["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s["ctx_used"], s["n_ctx"] = 1620000, 2097152
        data["blocks"][QWEN]["requests"] = [rec] + data["blocks"][QWEN]["requests"]
        lines = self.mod.router_lines(data, now=NOW)
        row = next(s for s in data["slots"] if s["resident"] == QWEN and s["id"] == 0)
        want = expect_slot_line("Q", 0, row, rec)
        self.assertIn(want, lines)
        self.assertLessEqual(len(want), 80)
        self.assertNotIn("ttft", want)     # the fit rule dropped it
        self.assertIn("1.5M in 100%", want)
        self.assertIn("120000 out 12000 tok/s", want)

    def test_slot_lines_within_80_in_colour(self):
        """Every slot line stays within 80 columns after stripping ANSI in colour mode too, for
        every kind of slot line at once."""
        self.mod.COLOR_ON = True
        data = build_data()
        for s in data["slots"]:
            if s["resident"] == DEEPSEEK and s["id"] == 0:
                s.update(is_processing=True, state="decoding", tok_s=88.4, generated=512,
                         prompt_tokens=8192, reused=4096, ttft_s=0.5, ctx_used=4096)
            elif s["resident"] == DEEPSEEK and s["id"] == 1:
                s.update(is_processing=True, state="prefill", prefill_done=2048,
                         prompt_tokens=8192, ctx_used=2048)
        colored = self.mod.router_lines(data, now=NOW)
        for ln in colored:
            self.assertLessEqual(len(ANSI.sub("", ln)), 80, ln)
        plain = [ANSI.sub("", ln) for ln in colored if ANSI.sub("", ln).startswith("┃")]
        self.assertTrue(any("● gen" in ln for ln in plain), plain)
        self.assertTrue(any("● pre" in ln for ln in plain), plain)
        self.assertTrue(any("○ idle" in ln for ln in plain), plain)


ANSI = re.compile(r"\033\[[0-9;]*m")


class RouterColorTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_stats_module()
        self.data = build_data()

    def test_colour_on_wraps_segments_and_strips_to_the_plain_line(self):
        self.mod.COLOR_ON = False
        plain = self.mod.router_lines(self.data, now=NOW)
        self.mod.COLOR_ON = True
        colored = self.mod.router_lines(self.data, now=NOW)
        self.assertTrue(any("\033" in ln for ln in colored))
        self.assertEqual(len(colored), len(plain))
        for c, p in zip(colored, plain):
            self.assertEqual(ANSI.sub("", c), p)   # colour never changes a visible character
            self.assertLessEqual(len(p), 80)
            self.assertLessEqual(len(ANSI.sub("", c)), 80)

    def test_colour_off_has_no_escape_at_all(self):
        self.mod.COLOR_ON = False
        for ln in self.mod.router_lines(self.data, now=NOW):
            self.assertNotIn("\033", ln)

    def test_tag_colour_comes_from_the_list_in_model_order(self):
        """qwen is the third model in /v1/models order: the third colour, #CC79A7 = 204;121;167."""
        self.mod.COLOR_ON = True
        colored = self.mod.router_lines(self.data, now=NOW)
        self.assertTrue(any("\033[38;2;204;121;167m" in ln for ln in colored))
        self.assertTrue(any("\033[38;2;86;180;233m" in ln for ln in colored))   # deepseek: #56B4E9

    def test_busy_style_is_activity_alone(self):
        """CHANGE 2: the #F0E442 busy style colours decode/prefill/gen/pre/busy/loading/unloading
        only. An idle model's STATE cell and an idle slot's state carry no busy escape -- a dim
        symbol and a plain word; a decoding model's and slot's do."""
        busy = "\033[38;2;240;228;66m"
        self.mod.COLOR_ON = True
        lines = self.mod.router_lines(self.data, now=NOW)
        tags = expect_tags(self.data["models"])
        for mid in MODELS:   # qwen and deepseek idle, muse unloaded: no busy escape in any row
            row = next(ln for ln in lines if ANSI.sub("", ln).startswith(f"[{tags[mid]}] "))
            self.assertNotIn(busy, row, mid)
        for ln in lines:   # every idle slot state: dim symbol, plain word, no busy escape
            if "○ idle" in ANSI.sub("", ln):
                self.assertNotIn(busy, ln, ln)
        data = build_data()   # a decoding model and a decoding slot do carry it
        data["blocks"][QWEN]["live"]["state"] = "generating"
        for s in data["slots"]:
            if s["resident"] == QWEN and s["id"] == 0:
                s.update(is_processing=True, state="decoding", tok_s=88.4, generated=512,
                         prompt_tokens=8192, reused=4096, ttft_s=0.5)
        lines2 = self.mod.router_lines(data, now=NOW)
        row = next(ln for ln in lines2 if ANSI.sub("", ln).startswith("[Q] "))
        self.assertIn(busy, row)                       # the STATE cell of a decoding model
        slotln = next(ln for ln in lines2 if "● gen" in ANSI.sub("", ln))
        self.assertIn(busy, slotln)                    # the state of a decoding slot

    def test_configure_color_option(self):
        from unittest import mock
        base = ["--engine", "basalt", "--host", "127.0.0.1", "--port", "8000"]
        mod = load_stats_module()
        mod.configure(mod.p.parse_args(base + ["--color", "never"]))
        self.assertFalse(mod.COLOR_ON)
        mod.configure(mod.p.parse_args(base + ["--color", "always"]))
        self.assertTrue(mod.COLOR_ON)
        old = os.environ.get("NO_COLOR")
        os.environ["NO_COLOR"] = "1"
        try:
            mod.configure(mod.p.parse_args(base + ["--color", "auto"]))
            self.assertFalse(mod.COLOR_ON)   # NO_COLOR set: auto stays off
        finally:
            if old is None:
                os.environ.pop("NO_COLOR", None)
            else:
                os.environ["NO_COLOR"] = old
        # CHANGE (round 4, fix 10): auto follows the terminal, and that is what this test now pins
        # down. sys.stdout.isatty is patched explicitly -- to False (a pipe: auto stays off) and to
        # True (a terminal: auto comes on) -- so the result never depends on how the test runner's own
        # stdout happens to be connected (it passed only by luck under a pipe, and failed on a tty).
        os.environ.pop("NO_COLOR", None)
        with mock.patch.object(sys.stdout, "isatty", return_value=False):
            mod.configure(mod.p.parse_args(base + ["--color", "auto"]))
            self.assertFalse(mod.COLOR_ON)   # a pipe: auto stays off
        with mock.patch.object(sys.stdout, "isatty", return_value=True):
            mod.configure(mod.p.parse_args(base + ["--color", "auto"]))
            self.assertTrue(mod.COLOR_ON)    # a terminal: auto comes on


class RouterStubHandler(BaseHTTPRequestHandler):
    """The stub-handler idea of tests/test_llm_stats.py: answer the routes dict, 404 everything
    else, never log. self.path carries the query string, so /metrics?model=<id> is a route."""

    def do_GET(self):
        routes = getattr(self.server, "routes", {})
        bad = self.path not in routes
        self.send_response(404 if bad else 200)
        if not bad:
            body = routes[self.path]
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_header("Content-Type",
                             "text/plain" if isinstance(body, str) else "application/json")
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not bad:
            self.wfile.write(data)

    def log_message(self, *args):
        pass


def serve_routes(routes):
    server = HTTPServer(("127.0.0.1", 0), RouterStubHandler)
    server.routes = routes
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
    return server


def fixture_routes(metrics=None, slots=None, cards=True):
    """The stub routes serving the fixture files; metrics/slots/cards can be replaced or dropped."""
    routes = {
        "/health": fixture("health.json"),
        "/metrics": metrics if metrics is not None else fixture("metrics.json"),
        f"/metrics?model={DEEPSEEK}": fixture(f"metrics_{DEEPSEEK}.json"),
        f"/metrics?model={QWEN}": fixture(f"metrics_{QWEN}.json"),
        f"/metrics?model={MUSE}": fixture(f"metrics_{MUSE}.json"),
        "/slots": slots if slots is not None else fixture("slots.json"),
        "/v1/models": fixture("v1_models.json"),
        "/props": fixture("props.json"),
    }
    if cards:
        routes["/v1/cards"] = fixture("v1_cards.json")
    return routes


def fake_nvidia_smi_dir():
    """A PATH dir whose nvidia-smi fails and whose ss lists no listener goes first on PATH for the
    subprocess runs, like tests/test_llm_stats.py's setUpModule: the frame then never touches the
    host's GPUs or sockets. The caller registers the rmtree cleanup (addCleanup is a TestCase
    method, so this helper only builds the dir)."""
    d = Path(tempfile.mkdtemp(prefix="llm-stats-router-test-bin-"))
    for name, body in (("nvidia-smi", "exit 1"), ("ss", "exit 0")):
        (d / name).write_text(f"#!/bin/sh\n{body}\n")
        (d / name).chmod(0o755)
    return d


class RouterEndToEndTest(unittest.TestCase):
    def run_once(self, routes, extra=None):
        server = serve_routes(routes)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        d = fake_nvidia_smi_dir()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        ev = Path(tempfile.mkdtemp(prefix="llm-stats-router-events-"))   # an empty swap dir: the
        self.addCleanup(shutil.rmtree, ev, ignore_errors=True)           # host's real history stays out
        env = {**os.environ, "PYTHONIOENCODING": "utf-8",
               "FLOWTILLA_EVENTS_DIR": str(ev),
               "PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}
        out = subprocess.run([sys.executable, str(SCRIPT), "--port", str(server.server_address[1]),
                              "--host", "127.0.0.1", "--once"] + (extra or []),
                             capture_output=True, text=True, env=env, timeout=30)
        return out, server.server_address[1]

    def test_router_view_end_to_end(self):
        out, port = self.run_once(fixture_routes())
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        self.assertNotIn("\033", out.stdout)   # auto colour on a pipe stays off
        self.assertRegex(lines[0],
                         rf"^Router :{port}  \d{{2}}:\d{{2}}:\d{{2}}  busy 0/10  queue 0  ready 3/3$")
        data = build_data()
        tags = expect_tags(data["models"])
        for mid in MODELS:   # the three table rows, each with its own recomputed figures
            self.assertIn(expect_row(mid, data), lines, mid)
        self.assertIn(expect_gpu_line(data), lines)
        self.assertIn("┃Q s3 s4 s5  · · ·", lines)
        self.assertIn(FOOTER, lines)
        self.assertNotIn("Basalt @", out.stdout)

    def test_color_always_end_to_end(self):
        out, port = self.run_once(fixture_routes(), extra=["--color", "always"])
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        self.assertIn("\033", out.stdout)   # --color always colours even on a pipe
        for ln in lines:
            self.assertLessEqual(len(ANSI.sub("", ln)), 80, ln)
        self.assertIn(FOOTER, lines)

    def test_metrics_without_models_keeps_the_old_view(self):
        """The trigger needs the unqualified /metrics to name two or more models: a stub answering
        without that key (every existing stub) keeps the old view, even with /v1/cards served."""
        metrics = fixture("metrics.json")
        metrics.pop("models")
        out, port = self.run_once(fixture_routes(metrics=metrics, slots=[]))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout.splitlines()[0].startswith("Basalt @"), out.stdout.splitlines()[0])
        self.assertNotIn("Router view:", out.stdout)   # the router view's footer: never in the old one


if __name__ == "__main__":
    unittest.main()