#!/usr/bin/env python3
"""loadtest.py - measure concurrent generation speed of local LLM servers.

Sessions are fired at one or more OpenAI-compatible endpoints at the same
moment; the speeds are read back from each server's own log (done / live
lines), never from client-side timing.  Standard library only.
"""

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

WORDS = (
    "the cache keeps recent entries and drops old ones when the limit is reached while each lookup moves an entry to the front so that frequently used keys stay resident and expired keys are removed on read"
).split()

TASKS = (
    "Write a Python module that implements an LRU cache with TTL expiry, with docstrings, type hints and unittest tests.",
    "Write a Python command-line tool that parses a CSV of sales records and prints monthly totals per region, with argparse and tests.",
    "Write a Python asyncio web crawler limited to one domain, with a concurrency limit, retries and tests.",
)

FOLLOWUPS = (
    "Now add error handling for bad input.",
    "Add two more unit tests for edge cases.",
    "Summarise the design in three sentences.",
)

CODE_TASKS = (
    "In bench/loadtest.py, add a --seed option that makes the filler prompt depend on it. Show the full changed functions and a unit test.",
    "Refactor the log parsing in bench/loadtest.py (parse_done and parse_live) into one small class with the same behaviour. Show the full code.",
    "Write a pytest test module for the Target class in bench/loadtest.py covering every error message it raises.",
)

CODE_FOLLOWUPS = (
    "Now apply the same change to the tests and show the diff.",
    "Fix the failing edge case where the input is empty; show only the changed function.",
    "Rename the new helper to something clearer and show every place it changes.",
)

DONE_RE = re.compile(r"\bs(\d+)\s+done\b")
READ_RE = re.compile(r"\]\s*s(\d+)\s+read\s")
PP_RE = re.compile(r"\bpp=(\d+)/(\d+)c\b")
TG_RE = re.compile(r"\btg=(\d+)\s+([\d.]+)t/s")
ACC_RE = re.compile(r"\bacc=([\d.]+)%")
HIT_RE = re.compile(r"\bhit=([\d.]+)%")
PCIE_RE = re.compile(r"\bpcie=([\d.]+)%")
LIVE_SLOT_RE = re.compile(r"\bs(\d+)\s+tg=(\d+)/(\d+)(?:\s+([\d.]+)t/s)?")
LIVE_TOTAL_RE = re.compile(r"\btotal\s+([\d.]+)t/s")
TTFT_RE = re.compile(r"\bttft=([\d.]+)s\b")

DONE_WAIT_S = 10.0
POLL_S = 0.25
REQUEST_TIMEOUT_S = 600.0
IDLE_POLL_S = 2.0
IDLE_WAIT_S = 600.0


class Target:
    def __init__(self, spec):
        parts = spec.split(":")
        if len(parts) < 4:
            raise ValueError(f"bad --target {spec!r}, want PORT:LOGFILE:MODEL:COUNT")
        try:
            self.port = int(parts[0])
            self.count = int(parts[-1])
        except ValueError:
            raise ValueError(f"bad --target {spec!r}, PORT and COUNT must be integers")
        if self.count < 1:
            raise ValueError(f"bad --target {spec!r}, COUNT must be >= 1")
        self.model = parts[-2]
        self.log = ":".join(parts[1:-2])


def _code_files_from_git(root):
    try:
        proc = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    rel_paths = []
    for raw in proc.stdout.split(b"\0"):
        rel = raw.decode("utf-8", "replace")
        if rel.startswith("bench/results/"):
            continue
        if rel.endswith(".py") or rel.endswith(".sh") or rel == "bin/llm-serve":
            rel_paths.append(rel)
    rel_paths.sort()
    return rel_paths


def collect_code_files(code_dir):
    root = os.path.abspath(code_dir)
    rel_paths = _code_files_from_git(root)
    if rel_paths is None:
        skip_names = {".git", ".venv", "__pycache__"}
        rel_paths = []
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            if rel_dir == ".":
                rel_dir = ""
            dirnames[:] = [d for d in dirnames if d not in skip_names]
            if rel_dir == "bench":
                dirnames[:] = [d for d in dirnames if d != "results"]
            for fn in filenames:
                rel = fn if rel_dir == "" else rel_dir + "/" + fn
                if rel.endswith(".py") or rel.endswith(".sh") or rel == "bin/llm-serve":
                    rel_paths.append(rel)
        rel_paths.sort()
    contents = []
    for rel in rel_paths:
        try:
            with open(os.path.join(root, *rel.split("/")), "r", encoding="utf-8", errors="replace") as fh:
                contents.append((rel, fh.read()))
        except OSError:
            continue
    return contents


def build_code_system(session_index, ctx_tokens, code_dir):
    intro = "You are a coding assistant working in this repository. Here are the files:\n"
    files = collect_code_files(code_dir)
    if not files:
        return intro
    n = len(files)
    start = (session_index * 7) % n
    limit = ctx_tokens * 4
    parts = []
    total = 0
    k = 0
    while total < limit:
        rel, content = files[(start + k) % n]
        header = "=== " + rel + " ===\n"
        block = header + content + "\n"
        if total + len(block) > limit:
            room = limit - total
            cut = room - len(header)
            if cut >= 0:
                block = header + content[:cut]
            else:
                block = header[:room]
            parts.append(block)
            total += len(block)
            break
        parts.append(block)
        total += len(block)
        k += 1
    return intro + "".join(parts)


def build_prompt(session_index, ctx_tokens, prompt_set="notes", code_dir=None):
    if prompt_set == "code":
        system = build_code_system(session_index, ctx_tokens, code_dir)
        user = CODE_TASKS[session_index % 3]
        return system, user
    x = session_index * 7919 + 1
    words = []
    for _ in range(ctx_tokens):
        words.append(WORDS[x % len(WORDS)])
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    system = "Reference notes: " + " ".join(words)
    user = TASKS[session_index % 3]
    return system, user


def chat(port, model, system, user, max_tokens, session_id):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.6,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-session-id": session_id,
        },
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        body = json.loads(resp.read().decode("utf-8", "replace"))
    usage = body.get("usage") or {}
    choices = body.get("choices") or [{}]
    return {
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "finish_reason": choices[0].get("finish_reason"),
        "model": body.get("model"),
    }


def session_worker(session, barrier, prompt, max_tokens, label, results, stamps=None):
    i = session["index"]
    try:
        barrier.wait(timeout=120)
        released = time.monotonic()
        system, user = prompt
        sent = time.monotonic()
        res = chat(
            session["port"],
            session["model"],
            system,
            user,
            max_tokens,
            f"{label}-s{i}",
        )
        done = time.monotonic()
        res["session"] = i
        res["target"] = session["tidx"]
        res["client_total_s"] = done - sent
        if stamps is not None:
            stamps[i] = (released, done)
        results[i] = res
    except Exception as exc:
        results[i] = {
            "session": i,
            "target": session["tidx"],
            "error": f"{type(exc).__name__}: {exc}",
        }


def tail_lines(path, count=3):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            fh.seek(max(0, size - 65536))
            data = fh.read()
    except OSError:
        return []
    lines = [ln for ln in data.decode("utf-8", "replace").split("\n") if ln.strip()]
    return lines[-count:]


def log_is_busy(path):
    tail = tail_lines(path, 50)
    last_done = last_busy = None
    for i, ln in enumerate(tail):
        if DONE_RE.search(ln):
            last_done = i
        elif " live | " in ln or READ_RE.search(ln):
            last_busy = i
    return last_busy is not None and (last_done is None or last_done < last_busy)


def wait_until_idle(targets):
    deadline = time.monotonic() + IDLE_WAIT_S
    announced = set()
    while True:
        busy = [t for t in targets if log_is_busy(t.log)]
        if not busy:
            return
        if time.monotonic() >= deadline:
            ports = ", ".join(str(t.port) for t in busy)
            raise SystemExit(f"error: {ports} never went idle within {IDLE_WAIT_S:g} s")
        for t in busy:
            if t.port not in announced:
                print(f"waiting for {t.port} to go idle", flush=True)
                announced.add(t.port)
        time.sleep(IDLE_POLL_S)


def read_new_lines(path, offset):
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return []
    text = data.decode("utf-8", "replace")
    cut = text.rfind("\n")
    if cut < 0:
        return []
    return [ln for ln in text[:cut].split("\n") if ln.strip()]


def wait_for_done(target, offset, timeout=DONE_WAIT_S):
    deadline = time.monotonic() + timeout
    lines = []
    while True:
        lines = read_new_lines(target.log, offset)
        if sum(1 for ln in lines if DONE_RE.search(ln)) >= target.count:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(POLL_S)
    time.sleep(0.25)
    lines = read_new_lines(target.log, offset)
    dones = [ln for ln in lines if DONE_RE.search(ln)]
    return dones, [ln for ln in lines if " live | " in ln]


def parse_done(line):
    m = DONE_RE.search(line)
    if not m:
        return None
    d = {"raw": line.strip(), "slot": "s" + m.group(1)}
    p = PP_RE.search(line)
    d["prompt_tokens"] = int(p.group(1)) if p else None
    d["reused_tokens"] = int(p.group(2)) if p else None
    t = TG_RE.search(line)
    d["generated_tokens"] = int(t.group(1)) if t else None
    d["tps"] = float(t.group(2)) if t else None
    a = ACC_RE.search(line)
    d["acc"] = float(a.group(1)) if a else None
    h = HIT_RE.search(line)
    d["hit"] = float(h.group(1)) if h else None
    c = PCIE_RE.search(line)
    d["pcie"] = float(c.group(1)) if c else None
    return d


def parse_live(line):
    slots = {}
    slot_tg = {}
    for m in LIVE_SLOT_RE.finditer(line):
        slots["s" + m.group(1)] = float(m.group(4)) if m.group(4) else None
        slot_tg["s" + m.group(1)] = int(m.group(2))
    tm = LIVE_TOTAL_RE.search(line)
    return {
        "raw": line.strip(),
        "slots": slots,
        "slot_tg": slot_tg,
        "total": float(tm.group(1)) if tm else None,
    }


def median(vals):
    return statistics.median(vals) if vals else None


def percentile(vals, pct):
    if not vals:
        return None
    ordered = sorted(vals)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def fmt(v, suffix="", spec="g"):
    return "n/a" if v is None else f"{v:{spec}}{suffix}"


def fmt_request(port, d):
    return (
        f"  {port} {d['slot']} pp={fmt(d['prompt_tokens'])}/"
        f"{fmt(d['reused_tokens'])} tg={fmt(d['generated_tokens'])} "
        f"{fmt(d['tps'], 't/s')} acc={fmt(d['acc'], '%')} "
        f"hit={fmt(d['hit'], '%')} pcie={fmt(d['pcie'], '%')}"
    )


def run_round(rnum, targets, sessions, prompts, args):
    wait_until_idle(targets)
    offsets = []
    reasons = []
    for t in targets:
        try:
            offsets.append(os.path.getsize(t.log))
        except FileNotFoundError:
            offsets.append(0)
        except OSError as exc:
            msg = f"round {rnum}: INVALID: cannot read log {t.log}: {exc}"
            print(msg, flush=True)
            reasons.append(msg)
            offsets.append(0)

    results = [None] * len(sessions)
    stamps = [None] * len(sessions)
    barrier = threading.Barrier(len(sessions))
    threads = [
        threading.Thread(
            target=session_worker,
            args=(
                s,
                barrier,
                prompts[s["index"]],
                args.max_tokens,
                args.label,
                results,
                stamps,
            ),
        )
        for s in sessions
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    stamp_pairs = [st for st in stamps if st]
    if stamp_pairs:
        round_wall = max(d for _, d in stamp_pairs) - min(r for r, _ in stamp_pairs)
    else:
        round_wall = None
    rec = {
        "round": rnum,
        "round_wall_s": round_wall,
        "valid": not reasons,
        "invalid_reasons": list(reasons),
        "targets": [],
        "pool_total": None,
    }

    for ti, t in enumerate(targets):
        dones_raw, lives_raw = wait_for_done(t, offsets[ti])
        dones = [parse_done(ln) for ln in dones_raw]
        dones = [d for d in dones if d]
        lives = [parse_live(ln) for ln in lives_raw]
        tresp = [res for res in results if res and res["target"] == ti]
        trec = {
            "port": t.port,
            "log": t.log,
            "model": t.model,
            "count": t.count,
            "offset_start": offsets[ti],
            "done_lines": [d["raw"] for d in dones],
            "requests": dones,
            "responses": tresp,
            "interference": None,
            "live": None,
        }

        try:
            grew = os.path.getsize(t.log) > offsets[ti]
        except OSError:
            grew = False
        if not grew:
            msg = (
                f"round {rnum}: INVALID on {t.port}: log {t.log} did not grow "
                "during the round (wrong log file?)"
            )
            print(msg, flush=True)
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)
            rec["targets"].append(trec)
            continue

        if len(dones) != t.count:
            msg = (
                f"round {rnum}: INTERFERENCE on {t.port}: expected "
                f"{t.count} done lines, saw {len(dones)}"
            )
            print(msg, flush=True)
            trec["interference"] = {"expected": t.count, "saw": len(dones)}
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)
            rec["targets"].append(trec)
            continue

        our_slots = {d["slot"] for d in dones}
        intruder = None
        for lv in lives:
            for sl in lv["slots"]:
                if sl not in our_slots:
                    intruder = sl
                    break
            if intruder is not None:
                break
        if intruder is not None:
            msg = (
                f"round {rnum}: INTERFERENCE on {t.port}: live line "
                f"shows slot {intruder} that is not ours"
            )
            print(msg, flush=True)
            trec["interference"] = {"live_intruder_slot": intruder}
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)

        prev_tg = {}
        restart = None
        for lv in lives:
            for sl, tg in lv["slot_tg"].items():
                if tg < prev_tg.get(sl, tg):
                    restart = (sl, prev_tg[sl], tg)
                    break
                prev_tg[sl] = tg
            if restart is not None:
                break
        if restart is not None:
            msg = (
                f"round {rnum}: INTERFERENCE on {t.port}: slot {restart[0]} "
                f"restarted (tg went from {restart[1]} to {restart[2]})"
            )
            print(msg, flush=True)
            trec["interference"] = {"slot_restarted": restart[0]}
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)

        errs = [
            res
            for res in tresp
            if "error" in res or res.get("completion_tokens") is None
        ]
        for res in errs:
            what = res.get("error", "no usage.completion_tokens in response")
            msg = (
                f"round {rnum}: INVALID on {t.port}: session s{res['session']} "
                f"failed: {what}"
            )
            print(msg, flush=True)
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)
        if not errs:
            if any(res["prompt_tokens"] is None for res in tresp) or any(
                d["prompt_tokens"] is None or d["generated_tokens"] is None
                for d in dones
            ):
                msg = (
                    f"round {rnum}: INVALID on {t.port}: missing token counts, "
                    "cannot match done lines to requests"
                )
                print(msg, flush=True)
                rec["valid"] = False
                rec["invalid_reasons"].append(msg)
            else:
                sent = sorted(
                    (res["prompt_tokens"], res["completion_tokens"]) for res in tresp
                )
                logged = sorted(
                    (d["prompt_tokens"], d["generated_tokens"]) for d in dones
                )
                if sent != logged:
                    msg = (
                        f"round {rnum}: INTERFERENCE on {t.port}: done lines do "
                        f"not match the requests sent (sent {sent}, log {logged})"
                    )
                    print(msg, flush=True)
                    trec["interference"] = {"done_lines_mismatch": True}
                    rec["valid"] = False
                    rec["invalid_reasons"].append(msg)

        n_slots = len({d["slot"] for d in dones})
        if n_slots != t.count:
            msg = (
                f"round {rnum}: INTERFERENCE on {t.port}: done lines name "
                f"{n_slots} distinct slots, expected {t.count}"
            )
            print(msg, flush=True)
            trec["interference"] = {"distinct_done_slots": n_slots}
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)

        if len(dones) == t.count:
            for d in dones:
                print(fmt_request(t.port, d), flush=True)

        slots = {d["slot"] for d in dones}
        qualifying = [
            lv
            for lv in lives
            if slots
            and all(lv["slots"].get(s) is not None for s in slots)
            and lv["total"] is not None
        ]
        med_total = median([lv["total"] for lv in qualifying])
        trec["live"] = {
            "slots": sorted(slots),
            "all_generating_lines": qualifying,
            "count": len(qualifying),
            "total_median": med_total,
        }
        rec["targets"].append(trec)

    parts = []
    for trec in rec["targets"]:
        if trec["interference"] is not None:
            parts.append(f"{trec['port']}: interference")
        elif trec["live"] and trec["live"]["total_median"] is not None:
            parts.append(
                f"{trec['port']} all-generating total median "
                f"{fmt(trec['live']['total_median'], 't/s')} "
                f"({trec['live']['count']} live lines)"
            )
        else:
            parts.append(f"{trec['port']}: no all-generating live line")
    meds = [
        tr["live"]["total_median"]
        for tr in rec["targets"]
        if tr["interference"] is None
        and tr["live"]
        and tr["live"]["total_median"] is not None
    ]
    if rec["valid"] and len(meds) == len(targets):
        rec["pool_total"] = sum(meds)
        parts.append(f"pool total {fmt(rec['pool_total'], 't/s')}")
    else:
        parts.append("pool total n/a")
    print(
        f"round {rnum}: {'valid' if rec['valid'] else 'INVALID'} | "
        + " | ".join(parts),
        flush=True,
    )
    return rec


def chat_messages(port, model, messages, max_tokens, session_id):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-session-id": session_id,
        },
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        body = json.loads(resp.read().decode("utf-8", "replace"))
    usage = body.get("usage") or {}
    choices = body.get("choices") or [{}]
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = ""
    return {
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "finish_reason": first.get("finish_reason"),
        "model": body.get("model"),
        "content": content,
    }


def turn_record(session, turn, start, end, res=None, error=None):
    rec = {
        "session": session["index"],
        "turn": turn,
        "target": session["tidx"],
        "port": session["port"],
        "slot": None,
        "start_s": start,
        "end_s": end,
        "client_total_s": end - start,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": None,
        "error": error,
        "prompt_read": None,
        "reused_tokens": None,
        "generated_tokens": None,
        "tps": None,
        "ttft": None,
        "acc": None,
        "hit": None,
        "raw": None,
    }
    if res is not None:
        rec["prompt_tokens"] = res["prompt_tokens"]
        rec["completion_tokens"] = res["completion_tokens"]
        rec["finish_reason"] = res["finish_reason"]
    return rec


def turn_worker(
    session, barrier, prompt, max_tokens, label, turns, think_s, run_start, results,
    followups,
):
    i = session["index"]
    system, user = prompt
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    recs = []
    results[i] = recs
    try:
        barrier.wait(timeout=120)
    except Exception as exc:
        now = time.monotonic() - run_start
        recs.append(
            turn_record(
                session,
                1,
                now,
                now,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        return
    for n in range(1, turns + 1):
        start = time.monotonic() - run_start
        try:
            res = chat_messages(
                session["port"],
                session["model"],
                messages,
                max_tokens,
                f"{label}-s{i}",
            )
            end = time.monotonic() - run_start
            recs.append(turn_record(session, n, start, end, res=res))
            messages = messages + [
                {"role": "assistant", "content": res["content"]},
                {"role": "user", "content": followups[(n - 1) % 3]},
            ]
        except Exception as exc:
            end = time.monotonic() - run_start
            recs.append(
                turn_record(
                    session, n, start, end, error=f"{type(exc).__name__}: {exc}"
                )
            )
            return
        if think_s > 0 and n < turns:
            time.sleep(think_s)


def fmt_turn(turn):
    return (
        f"  s{turn['session']} t{turn['turn']} {turn['port']} "
        f"{fmt(turn['slot'], spec='s')} "
        f"pp={fmt(turn['prompt_read'])}/{fmt(turn['reused_tokens'])} "
        f"ttft={fmt(turn['ttft'], 's')} tg={fmt(turn['generated_tokens'])} "
        f"{fmt(turn['tps'], 't/s')} acc={fmt(turn['acc'], '%')} "
        f"end={fmt(turn['finish_reason'], spec='s')}"
    )


def wait_for_done_turns(target, offset, expected, timeout=None):
    if timeout is None:
        timeout = DONE_WAIT_S
    deadline = time.monotonic() + timeout
    lines = []
    while True:
        lines = read_new_lines(target.log, offset)
        if sum(1 for ln in lines if DONE_RE.search(ln)) >= expected:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(POLL_S)
    time.sleep(0.25)
    lines = read_new_lines(target.log, offset)
    dones = [ln for ln in lines if DONE_RE.search(ln)]
    return dones, [ln for ln in lines if " live | " in ln]


def parse_done_ttft(line):
    d = parse_done(line)
    if d is None:
        return None
    m = TTFT_RE.search(line)
    d["ttft"] = float(m.group(1)) if m else None
    return d


def run_turns_round(rnum, targets, sessions, prompts, args):
    wait_until_idle(targets)
    offsets = []
    reasons = []
    for t in targets:
        try:
            offsets.append(os.path.getsize(t.log))
        except FileNotFoundError:
            offsets.append(0)
        except OSError as exc:
            msg = f"round {rnum}: INVALID: cannot read log {t.log}: {exc}"
            print(msg, flush=True)
            reasons.append(msg)
            offsets.append(0)

    think_s = args.think_s if args.think_s is not None else 0.0
    followups = CODE_FOLLOWUPS if args.prompt_set == "code" else FOLLOWUPS
    results = [None] * len(sessions)
    barrier = threading.Barrier(len(sessions))
    run_start = time.monotonic()
    threads = [
        threading.Thread(
            target=turn_worker,
            args=(
                s,
                barrier,
                prompts[s["index"]],
                args.max_tokens,
                args.label,
                args.turns,
                think_s,
                run_start,
                results,
                followups,
            ),
        )
        for s in sessions
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_s = time.monotonic() - run_start

    rec = {
        "round": rnum,
        "valid": not reasons,
        "invalid_reasons": list(reasons),
        "wall_s": wall_s,
        "generated_tokens": 0,
        "aggregate_tps": None,
        "offsets": list(offsets),
        "done_lines": [],
        "turns": [],
    }

    all_turns = []
    for res_turns in results:
        if res_turns:
            all_turns.extend(res_turns)

    for turn in sorted(all_turns, key=lambda x: (x["session"], x["turn"])):
        if turn["error"]:
            msg = (
                f"round {rnum}: INVALID on {turn['port']}: session "
                f"s{turn['session']} turn {turn['turn']} failed: {turn['error']}"
            )
            print(msg, flush=True)
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)

    target_turns = {ti: [] for ti in range(len(targets))}
    for turn in all_turns:
        target_turns[turn["target"]].append(turn)

    for ti, t in enumerate(targets):
        dones_raw, _ = wait_for_done_turns(t, offsets[ti], t.count * args.turns)
        dones = [parse_done_ttft(ln) for ln in dones_raw]
        dones = [d for d in dones if d]
        rec["done_lines"].extend(d["raw"] for d in dones)
        turns = [turn for turn in target_turns[ti] if not turn["error"]]
        ordered = sorted(turns, key=lambda x: (x["end_s"], x["session"], x["turn"]))
        used = [False] * len(dones)
        for turn in ordered:
            match = None
            for j, done in enumerate(dones):
                if used[j]:
                    continue
                if (
                    done["prompt_tokens"] == turn["prompt_tokens"]
                    and done["generated_tokens"] == turn["completion_tokens"]
                ):
                    match = j
                    break
            if match is None:
                msg = (
                    f"round {rnum}: INVALID on {t.port}: session "
                    f"s{turn['session']} turn {turn['turn']} has no matching "
                    "done line"
                )
                print(msg, flush=True)
                rec["valid"] = False
                rec["invalid_reasons"].append(msg)
                continue
            used[match] = True
            done = dones[match]
            turn["slot"] = done["slot"]
            turn["prompt_read"] = done["prompt_tokens"]
            turn["reused_tokens"] = done["reused_tokens"]
            turn["generated_tokens"] = done["generated_tokens"]
            turn["tps"] = done["tps"]
            turn["ttft"] = done["ttft"]
            turn["acc"] = done["acc"]
            turn["hit"] = done["hit"]
            turn["raw"] = done["raw"]
        if len(dones) != len(turns):
            msg = (
                f"round {rnum}: INTERFERENCE on {t.port}: expected "
                f"{len(turns)} done lines, saw {len(dones)}"
            )
            print(msg, flush=True)
            rec["valid"] = False
            rec["invalid_reasons"].append(msg)
        else:
            unmatched = [done for j, done in enumerate(dones) if not used[j]]
            if unmatched:
                msg = (
                    f"round {rnum}: INTERFERENCE on {t.port}: {len(unmatched)} "
                    "done line(s) matched no turn"
                )
                print(msg, flush=True)
                rec["valid"] = False
                rec["invalid_reasons"].append(msg)

    rec["turns"] = sorted(all_turns, key=lambda x: (x["session"], x["turn"]))
    generated = sum(
        turn["generated_tokens"]
        for turn in rec["turns"]
        if turn["generated_tokens"] is not None
    )
    rec["generated_tokens"] = generated
    rec["aggregate_tps"] = generated / wall_s if wall_s > 0 else None

    for turn in rec["turns"]:
        print(fmt_turn(turn), flush=True)

    print(
        f"round {rnum}: {'valid' if rec['valid'] else 'INVALID'} | "
        f"{len(rec['turns'])} turns, {generated} generated tokens in "
        f"{fmt(wall_s)} s wall = {fmt(rec['aggregate_tps'], 't/s')} aggregate",
        flush=True,
    )
    return rec


def run_turns_mode(targets, sessions, prompts, args):
    think_s = args.think_s if args.think_s is not None else 0.0
    started_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    run_t0 = time.monotonic()
    round_recs = [
        run_turns_round(r, targets, sessions, prompts, args)
        for r in range(1, args.rounds + 1)
    ]
    wall_s = time.monotonic() - run_t0
    ended_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    valid = [rc for rc in round_recs if rc["valid"]]
    invalid = [rc for rc in round_recs if not rc["valid"]]
    print("=== FINAL SUMMARY ===")
    print(f"valid rounds: {len(valid)}  invalid rounds: {len(invalid)}")
    print(f"run wall: {fmt(wall_s)} s")

    aggs = [rc["aggregate_tps"] for rc in valid if rc["aggregate_tps"] is not None]
    agg_med = median(aggs)
    agg_min = min(aggs) if aggs else None
    agg_max = max(aggs) if aggs else None
    print(
        f"aggregate t/s: median {fmt(agg_med)}, min-max "
        f"{fmt(agg_min)}-{fmt(agg_max)} ({len(aggs)} rounds)"
    )

    summary_targets = {}
    for ti, t in enumerate(targets):
        turns = []
        for rc in valid:
            for turn in rc["turns"]:
                if turn["target"] == ti and turn["generated_tokens"] is not None:
                    turns.append(turn)
        tps = [turn["tps"] for turn in turns if turn["tps"] is not None]
        ttfts = [turn["ttft"] for turn in turns if turn["ttft"] is not None]
        reused = [
            turn["reused_tokens"] for turn in turns if turn["reused_tokens"] is not None
        ]
        med_tps = median(tps)
        entry = {
            "port": t.port,
            "model": t.model,
            "sessions": t.count,
            "turns": len(turns),
            "gen_tps_median": med_tps,
            "gen_tps_min": min(tps) if tps else None,
            "gen_tps_max": max(tps) if tps else None,
            "ttft_median": median(ttfts),
            "ttft_max": max(ttfts) if ttfts else None,
            "reused_tokens_median": median(reused),
            "per_turn": {},
        }
        print(f"port {t.port} ({t.model}, {t.count} session(s)):")
        print(f"  turns: {len(turns)}")
        print(
            f"  gen t/s: median {fmt(med_tps)}, min-max "
            f"{fmt(entry['gen_tps_min'])}-{fmt(entry['gen_tps_max'])}"
        )
        print(
            f"  ttft: median {fmt(entry['ttft_median'], 's')}, max "
            f"{fmt(entry['ttft_max'], 's')}"
        )
        print(f"  reused tokens per turn median: {fmt(entry['reused_tokens_median'])}")
        for n in sorted({turn["turn"] for turn in turns}):
            nts = [turn for turn in turns if turn["turn"] == n]
            nttft = [turn["ttft"] for turn in nts if turn["ttft"] is not None]
            nreused = [
                turn["reused_tokens"]
                for turn in nts
                if turn["reused_tokens"] is not None
            ]
            nttft_med = median(nttft)
            nreused_med = median(nreused)
            nct = [
                turn["client_total_s"]
                for turn in nts
                if turn.get("client_total_s") is not None
            ]
            nct_med = median(nct)
            nct_p90 = percentile(nct, 90)
            entry["per_turn"][str(n)] = {
                "ttft_median": nttft_med,
                "reused_tokens_median": nreused_med,
                "client_total_median": nct_med,
                "client_total_p90": nct_p90,
            }
            print(
                f"  t{n}: ttft median {fmt(nttft_med, 's')}, reused median "
                f"{fmt(nreused_med)}"
            )
            print(
                f"  t{n}: client_total median {fmt(nct_med, 's')}, p90 "
                f"{fmt(nct_p90, 's')}"
            )
        summary_targets[str(t.port)] = entry

    out = {
        "label": args.label,
        "prompt_set": args.prompt_set,
        "mode": "turns",
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": wall_s,
        "ctx_tokens": args.ctx_tokens,
        "max_tokens": args.max_tokens,
        "turns": args.turns,
        "think_s": think_s,
        "rounds": args.rounds,
        "targets": [
            {"port": t.port, "log": t.log, "model": t.model, "count": t.count}
            for t in targets
        ],
        "round_records": round_recs,
        "summary": {
            "valid_rounds": len(valid),
            "invalid_rounds": len(invalid),
            "aggregate_tps_median": agg_med,
            "aggregate_tps_min": agg_min,
            "aggregate_tps_max": agg_max,
            "aggregate_rounds": len(aggs),
            "targets": summary_targets,
        },
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json_out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Measure concurrent generation speed of local LLM servers "
        "from their own logs."
    )
    ap.add_argument(
        "--target",
        action="append",
        required=True,
        metavar="PORT:LOGFILE:MODEL:COUNT",
        help="server endpoint, its log file, model and session count",
    )
    ap.add_argument(
        "--ctx-tokens",
        type=int,
        required=True,
        help="approximate filler tokens in the system prompt",
    )
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--json", dest="json_out", metavar="OUT")
    ap.add_argument(
        "--turns",
        type=int,
        default=None,
        help="agent-turn mode: turns per session (mode is off when omitted)",
    )
    ap.add_argument(
        "--think-s",
        type=float,
        default=None,
        help="agent-turn mode: sleep between one session's turns",
    )
    ap.add_argument(
        "--prompt-set",
        choices=["notes", "code"],
        default="notes",
        help="prompt set: notes (word-salad, default) or code (real repo files)",
    )
    ap.add_argument(
        "--code-dir",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="root directory to read source files from for --prompt-set code",
    )
    args = ap.parse_args(argv)

    if args.think_s is not None and args.turns is None:
        ap.error("--think-s requires --turns")
    if args.turns is not None and args.turns < 1:
        ap.error("--turns must be >= 1")
    if args.think_s is not None and args.think_s < 0:
        ap.error("--think-s must be >= 0")

    try:
        targets = [Target(spec) for spec in args.target]
    except ValueError as exc:
        ap.error(str(exc))

    for t in targets:
        if not os.path.isfile(t.log):
            raise SystemExit(f"error: log for {t.port} not found: {t.log}")

    sessions = []
    for ti, t in enumerate(targets):
        for _ in range(t.count):
            sessions.append(
                {"index": len(sessions), "tidx": ti, "port": t.port, "model": t.model}
            )
    prompts = [
        build_prompt(s["index"], args.ctx_tokens, args.prompt_set, args.code_dir)
        for s in sessions
    ]
    print(
        "targets: "
        + ", ".join(
            f"{t.port} ({t.model}, {t.count} session(s), log {t.log})" for t in targets
        ),
        flush=True,
    )

    if args.turns is not None:
        return run_turns_mode(targets, sessions, prompts, args)

    started_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    run_t0 = time.monotonic()
    round_recs = [
        run_round(r, targets, sessions, prompts, args)
        for r in range(1, args.rounds + 1)
    ]
    wall_s = time.monotonic() - run_t0
    ended_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    valid = [rc for rc in round_recs if rc["valid"]]
    invalid = [rc for rc in round_recs if not rc["valid"]]
    print("=== FINAL SUMMARY ===")
    print(f"valid rounds: {len(valid)}  invalid rounds: {len(invalid)}")
    print(f"run wall: {fmt(wall_s)} s")

    summary_targets = {}
    pool_parts = []
    for ti, t in enumerate(targets):
        tps, accs, hits, round_meds = [], [], [], []
        for rc in valid:
            trec = rc["targets"][ti]
            for d in trec["requests"]:
                if d["tps"] is not None:
                    tps.append(d["tps"])
                if d["acc"] is not None:
                    accs.append(d["acc"])
                if d["hit"] is not None:
                    hits.append(d["hit"])
            if trec["live"] and trec["live"]["total_median"] is not None:
                round_meds.append(trec["live"]["total_median"])
        med_tps = median(tps)
        med_total = median(round_meds)
        entry = {
            "port": t.port,
            "model": t.model,
            "sessions": t.count,
            "requests": len(tps),
            "gen_tps_median": med_tps,
            "gen_tps_min": min(tps) if tps else None,
            "gen_tps_max": max(tps) if tps else None,
            "all_generating_total_median": med_total,
            "all_generating_total_rounds": len(round_meds),
            "acc_median": median(accs),
            "hit_median": median(hits) if hits else None,
        }
        summary_targets[str(t.port)] = entry
        pool_parts.append(med_total)
        print(f"port {t.port} ({t.model}, {t.count} session(s)):")
        print(
            f"  gen t/s: median {fmt(med_tps)}, min-max "
            f"{fmt(entry['gen_tps_min'])}-{fmt(entry['gen_tps_max'])} "
            f"({len(tps)} requests over {len(valid)} valid rounds)"
        )
        print(
            f"  all-generating total median: {fmt(med_total, 't/s')} "
            f"({len(round_meds)} rounds)"
        )
        print(f"  acc median: {fmt(entry['acc_median'], '%')}")
        print(f"  hit median: {fmt(entry['hit_median'], '%')}")
        client_totals = [
            res["client_total_s"]
            for rc in valid
            for res in rc["targets"][ti]["responses"]
            if res.get("client_total_s") is not None
        ]
        entry["client_total_median"] = median(client_totals)
        entry["client_total_max"] = max(client_totals) if client_totals else None
        print(
            f"  client_total: median {fmt(entry['client_total_median'], 's')}, "
            f"max {fmt(entry['client_total_max'], 's')}"
        )

    pool_rounds = [rc["pool_total"] for rc in valid if rc["pool_total"] is not None]
    pool_total = median(pool_rounds)
    pool_total_min = min(pool_rounds) if pool_rounds else None
    pool_total_max = max(pool_rounds) if pool_rounds else None
    pool_sum_medians = (
        sum(pool_parts)
        if pool_parts and all(v is not None for v in pool_parts)
        else None
    )
    if pool_total is None:
        print("pool total: n/a")
    else:
        print(
            f"pool total: median {pool_total:g}t/s, min-max "
            f"{pool_total_min:g}-{pool_total_max:g}t/s ({len(pool_rounds)} rounds)"
        )
    if pool_sum_medians is not None:
        print(f"sum of per-target medians: {pool_sum_medians:g}t/s")

    out = {
        "label": args.label,
        "prompt_set": args.prompt_set,
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": wall_s,
        "ctx_tokens": args.ctx_tokens,
        "max_tokens": args.max_tokens,
        "rounds": args.rounds,
        "targets": [
            {"port": t.port, "log": t.log, "model": t.model, "count": t.count}
            for t in targets
        ],
        "round_records": round_recs,
        "summary": {
            "valid_rounds": len(valid),
            "invalid_rounds": len(invalid),
            "targets": summary_targets,
            "pool_total": pool_total,
            "pool_total_min": pool_total_min,
            "pool_total_max": pool_total_max,
            "pool_total_sum_of_target_medians": pool_sum_medians,
        },
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
