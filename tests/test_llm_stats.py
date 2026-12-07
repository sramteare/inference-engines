"""llm-stats against stub Maya, Basalt and llama.cpp servers."""
import contextlib
import io
import json
import os
import re
import shutil
import socket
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


ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # setUpModule puts the host stubs first on its PATH


def setUpModule():
    """A PATH dir whose nvidia-smi fails and whose ss lists no listener goes first on PATH while this module's
    tests run, for the subprocess runs (ENV) and the in-process render() calls (os.environ) alike. Without it
    every frame ran the host's real nvidia-smi and ss (about 85 ms a frame, most of the suite's time) and the
    output depended on the GPUs and sockets of the machine running the tests. Tests that need GPU or socket
    answers put their own stubs in front of this one. The module cleanup restores PATH, so other test modules
    run in the same process (unittest discover) never see these stubs."""
    global ENV
    d = Path(tempfile.mkdtemp(prefix="llm-stats-test-bin-"))
    for name, body in (("nvidia-smi", "exit 1"), ("ss", "exit 0")):
        (d / name).write_text(f"#!/bin/sh\n{body}\n")
        (d / name).chmod(0o755)
    old_path, old_env = os.environ["PATH"], ENV
    os.environ["PATH"] = f"{d}{os.pathsep}{old_path}"
    ENV = {**ENV, "PATH": os.environ["PATH"]}
    unittest.addModuleCleanup(shutil.rmtree, d, ignore_errors=True)
    unittest.addModuleCleanup(globals().__setitem__, "ENV", old_env)
    unittest.addModuleCleanup(os.environ.__setitem__, "PATH", old_path)



POLL = 0.01   # stub servers' serve_forever poll: shutdown() waits up to one poll, 0.5 s by default, per server

ENGINE = {"model": "deepseek-v4.1-flash", "model_label": "DeepSeek V4.1 · UD-Q2_K_XL",
          "version": "ds4-0.1", "kv": "fp4"}
LIVE = {"state": "generating", "phase": "thinking", "generated": 6905, "max_tokens": 32000,
        "elapsed_s": 136.1, "tok_s": 70.8, "tok_s_mean": 52.2}
PROMETHEUS_42 = 'llamacpp:tokens_predicted_total{model="m"} 42\n'

# Maya /metrics while two thinking requests are resumed: reused > prompt (the reused count holds the
# earlier output too) and engine_generated/decode_ms cover only each request's last segment
MAYA_RESUMED = json.loads((ROOT / "tests" / "data" / "maya-metrics-resumed.json").read_text())


def live_line(stdout):
    """The single dashboard line that starts with "Live"."""
    lines = [ln for ln in stdout.splitlines() if ln.startswith("Live")]
    if len(lines) != 1:
        raise AssertionError(f"expected exactly one Live line in:\n{stdout}")
    return lines[0]


def rate_line(stdout, prefix):
    """The single dashboard line that starts with the given prefix ("Prefill"/"Generate")."""
    lines = [ln for ln in stdout.splitlines() if ln.startswith(prefix)]
    if len(lines) != 1:
        raise AssertionError(f"expected exactly one {prefix} line in:\n{stdout}")
    return lines[0]


def avg_tok_s(line):
    """The avg tok/s figure on a rate line, as a float; raises if it is a dash.
    Tolerates the Maya "avg(N)" label, so it reads the number just before the first "tok/s"."""
    seg = line.split("avg", 1)[1].split("tok/s")[0]
    return float(seg.split()[-1])


def avg_req_count(line):
    """The "avg(N)" count Maya labels its avg with, as an int; fails if there is no such label."""
    m = re.search(r"avg\((\d+)\)", line)
    assert m, f"no avg(N) label in {line}"
    return int(m.group(1))


class StubHandler(BaseHTTPRequestHandler):
    def respond(self, routes):
        self.server.hits = getattr(self.server, "hits", 0) + 1
        bad = self.path not in routes
        self.send_response(404 if bad else 200)
        if not bad:
            body = routes[self.path]
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_header("Content-Type", "text/plain" if isinstance(body, str) else "application/json")
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not bad:
            self.wfile.write(data)

    def log_message(self, *args):
        pass


class MayaServer(HTTPServer):
    hits = 0               # requests answered: proves that importing llm-stats fetches nothing
    live = LIVE
    metrics_status = 200
    metrics_body = None      # when set, /metrics answers this JSON value instead
    prometheus = ""          # body of /metrics/prometheus
    requests = []            # /metrics "requests": finished requests, newest first


class MayaHandler(StubHandler):
    def do_GET(self):
        if self.path == "/metrics" and self.server.metrics_body is not None:
            body = self.server.metrics_body      # a str is served verbatim: raw/invalid JSON text
            self.respond({"/metrics": body if isinstance(body, str) else json.dumps(body)})
            return
        routes = {
            "/health": {"status": "ok"},
            "/v1/status": {"service": "maya", "model": "deepseek-v4.1-flash"},
            "/v1/models": {"data": [{"id": "deepseek-v4.1-flash"}]},
            "/metrics": {"engine": ENGINE, "live": self.server.live, "requests": self.server.requests},
            "/metrics/prometheus": self.server.prometheus,
            "/slots": [{"id": 0, "n_ctx": 524288, "is_processing": True}],
        }
        if self.path == "/metrics" and self.server.metrics_status != 200:
            routes.pop("/metrics")
        self.respond(routes)


def run_stats(port, script=SCRIPT):
    return subprocess.run(
        [sys.executable, str(script), "--once", "--port", str(port), "--host", "127.0.0.1"],
        capture_output=True, text=True, timeout=30, env=ENV)


def load_stats_module(port, script=SCRIPT):
    """Import llm-stats in-process against a live stub, --engine maya. Importing runs nothing: no argument
    parsing (sys.argv is never touched) and no polling loop; configure() applies the options the same way
    main() does when run as a script, then render() draws the first frame; later frames are driven by
    mutating the stub and calling mod.render()."""
    import importlib.util
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader("llm_stats_under_test", str(script))
    spec = importlib.util.spec_from_loader("llm_stats_under_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)   # module level only defines: nothing is parsed, fetched or printed
    mod.configure(mod.p.parse_args(["--engine", "maya", "--host", "127.0.0.1", "--port", str(port)]))
    return mod, mod.render()


def rate_counts(stdout):
    """The (prefill_prompt, prefill_cached, generate_output) token counts currently on the dashboard.
    None where the dashboard shows a dash (Maya's prompt total has no Prometheus fallback).
    The counts sit in the LAST parentheses on the line (the "avg(N)" label has its own), as "P tok, C cached",
    "P, C cached" or "O tok". Maya may compact them to k/M to fit 80 columns: these tests use small counts and
    a compacted one fails here rather than silently comparing rounded values."""
    def counts(line):
        inner = line[line.rindex("(") + 1:line.rindex(")")]
        out = []
        for word in re.split(r"[ ,]", inner):
            if word in ("", "tok", "cached"):
                continue
            assert re.fullmatch(r"-|\d+", word), f"not an exact count: {word!r} in {line}"
            out.append(None if word == "-" else int(word))
        return out
    pre, gen = counts(rate_line(stdout, "Prefill")), counts(rate_line(stdout, "Generate"))
    return (pre[0], pre[1], gen[0])


class LlmStatsMayaTest(unittest.TestCase):
    def serve(self, **cfg):
        server = MayaServer(("127.0.0.1", 0), MayaHandler)
        for k, v in cfg.items():
            setattr(server, k, v)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def test_generating_shows_live_line(self):
        out = run_stats(self.serve())
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Maya", out.stdout)
        self.assertIn("DeepSeek V4.1", out.stdout)
        line = live_line(out.stdout)
        for want in ["thinking", "6.9k/32k", "70.8 tok/s", "(mean  52.2)", "elapsed  136.1 s"]:
            self.assertIn(want, line)
        self.assertLessEqual(len(line), 80)

    def test_reading_shows_prompt_not_generated(self):
        live = {"state": "reading", "phase": "reading", "prompt_read": 1024, "prompt_total": 3072,
                "generated": None, "max_tokens": 32000, "elapsed_s": 4.2, "tok_s": None, "tok_s_mean": None}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        line = live_line(out.stdout)
        self.assertIn("1.0k/3.1k", line)
        self.assertNotIn("generated", line)

    def test_generating_null_tok_s_omits_rate(self):
        live = {"state": "generating", "phase": "writing", "generated": 120, "max_tokens": 500,
                "elapsed_s": 2.0, "tok_s": None, "tok_s_mean": None}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        line = live_line(out.stdout)
        self.assertIn("gen 120/500", line)
        self.assertNotIn("tok/s", line)

    def test_reading_prompt_wins_over_generated(self):
        live = {"state": "reading", "prompt_read": 10, "prompt_total": 20, "generated": 5}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        line = live_line(out.stdout)
        self.assertIn("10/20", line)
        self.assertNotIn("generated", line)

    def test_generating_generated_wins_over_prompt(self):
        live = {"state": "generating", "prompt_read": 10, "prompt_total": 20, "generated": 5}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        line = live_line(out.stdout)
        self.assertIn("gen 5", line)
        self.assertNotIn("prompt", line)

    def test_non_string_phase_omitted(self):
        live = {"state": "generating", "phase": 1, "generated": 2000, "max_tokens": 8000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        line = live_line(out.stdout)
        self.assertIn("2.0k/8.0k", line)
        self.assertNotIn("1", line)   # a leaked phase would render str(1) = "1"

    def test_empty_state_has_no_live_line(self):
        out = run_stats(self.serve(live={"state": "", "generated": 5}))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Maya", out.stdout)
        self.assertNotIn("Live", out.stdout)

    def test_empty_phase_keeps_columns(self):
        out = run_stats(self.serve(live={"state": "generating", "phase": "", "generated": 5}))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(live_line(out.stdout), "Live       " + " " * (10 + 2 + 12 + 2 + 12 + 2 + 16 + 2) + "gen 5")

    def test_live_columns_do_not_move(self):
        lives = [{"state": "generating", "phase": "thinking", "generated": 5, "max_tokens": 32000,
                  "elapsed_s": 1.0, "tok_s": 9.5, "tok_s_mean": 8.0},
                 {"state": "generating", "phase": "writing", "generated": 123456, "max_tokens": 0,
                  "elapsed_s": 9999.9, "tok_s": 1234.5, "tok_s_mean": 999.9},
                 {"state": "generating", "phase": "thinking", "generated": 7, "elapsed_s": 3.0,
                  "tok_s": None, "tok_s_mean": None}]
        cols = set()
        for live in lives:
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, out.stderr)
            line = live_line(out.stdout)
            cols.add((line.index("elapsed"), line.index("gen")))
        self.assertEqual(len(cols), 1, cols)

    def test_huge_int_generated_never_renders(self):
        body = '{"live": {"state": "generating", "phase": "thinking", "generated": %s}}' % ("9" * 400)
        out = run_stats(self.serve(metrics_body=body))
        self.assertEqual(out.returncode, 0, f"raw=400-digit int\n{out.stdout}\n{out.stderr}")
        line = live_line(out.stdout)
        self.assertIn("thinking", line)
        self.assertNotIn("generated", line)

    def test_unlimited_max_tokens_has_no_slash(self):
        for mx in (0, -1):
            live = {"state": "generating", "generated": 10, "max_tokens": mx,
                    "tok_s": None, "tok_s_mean": None}
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, f"max_tokens={mx}\n{out.stderr}")
            line = live_line(out.stdout)
            self.assertIn("gen 10", line)
            self.assertNotIn("10/", line)

    def test_malformed_metrics_bodies_still_render(self):
        for body in ["broken", {"engine": "x", "live": "y"},
                     {"live": {"state": "generating", "tok_s": "fast", "phase": 1}}]:
            out = run_stats(self.serve(metrics_body=body))
            self.assertEqual(out.returncode, 0, f"body={body!r}\n{out.stdout}\n{out.stderr}")
            self.assertIn("Maya", out.stdout)
            self.assertIn("Prefill", out.stdout)

    def test_non_finite_and_bool_generated_never_render(self):
        for raw in ["1e309", "NaN", "true"]:   # raw JSON text: parses to inf, nan, True
            body = '{"live": {"state": "generating", "phase": "thinking", "generated": %s}}' % raw
            out = run_stats(self.serve(metrics_body=body))
            self.assertEqual(out.returncode, 0, f"raw={raw}\n{out.stdout}\n{out.stderr}")
            line = live_line(out.stdout)
            for bad in ["inf", "nan", "generated"]:
                self.assertNotIn(bad, line, f"raw={raw}\n{line}")

    def test_invalid_json_metrics_body_renders_dashboard(self):
        out = run_stats(self.serve(metrics_body='{"live":'))   # invalid JSON syntax
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Maya", out.stdout)
        self.assertIn("Prefill", out.stdout)
        self.assertNotIn("Live", out.stdout)

    def test_idle_has_no_live_line(self):
        out = run_stats(self.serve(live={"state": "idle", "generated": None, "tok_s": None}))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Maya", out.stdout)
        self.assertNotIn("Live", out.stdout)

    def test_metrics_404_still_renders(self):
        out = run_stats(self.serve(metrics_status=404))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("Maya", out.stdout)
        self.assertIn("Prefill", out.stdout)
        self.assertNotIn("Live", out.stdout)

    def test_metrics_404_prometheus_still_counted(self):
        out = run_stats(self.serve(metrics_status=404, prometheus=PROMETHEUS_42))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = [ln for ln in out.stdout.splitlines() if ln.startswith("Generate")]
        self.assertEqual(len(gen), 1, out.stdout)
        self.assertIn("42 tok", gen[0])

    def test_reading_prefill_shows_now_rate_and_in_flight_suffix(self):
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_read": 12000,
                "prompt_total": 40000, "prompt_tokens": 40000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIn("now ", pre)
        self.assertIn("1234.5", pre)
        self.assertIn("+12k/40k in flight", pre)   # compact: the exact pair would not fit the line
        gen = rate_line(out.stdout, "Generate")
        self.assertTrue(gen.startswith("Generate   last "), gen)   # first column stays "last"
        self.assertNotIn("now", gen)

    def test_reading_in_flight_suffix_counts_only_fresh_tokens(self):
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_reused": 100000,
                "prompt_read": 100500, "prompt_total": 102000, "prompt_tokens": 102000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIn("now ", pre)
        self.assertIn("+500/2.0k in flight", pre)   # 500 fresh of 2000 (102000 - 100000 reused), not of 102000

    def test_reading_stale_prompt_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        for ptk in [None, 3000]:   # prompt_tokens not set yet, or prompt_total is the previous request's
            live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_read": 12000,
                    "prompt_total": 40000, "prompt_tokens": ptk}
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, f"prompt_tokens={ptk!r}\n{out.stderr}")
            line = rate_line(out.stdout, "Prefill")
            self.assertEqual(line, base)   # byte-identical to the idle run
            self.assertIn("last ", line)
            self.assertNotIn("in flight", line)

    def test_reading_bad_prefill_rate_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        for raw in ["null", "NaN", "true", "10" + "0" * 29]:   # raw text: NaN survives the JSON round trip
            body = ('{"live": {"state": "reading", "prefill_tok_s_mean": %s, "prompt_read": 12000, '
                    '"prompt_total": 40000, "prompt_tokens": 40000}}' % raw)
            out = run_stats(self.serve(metrics_body=body))
            self.assertEqual(out.returncode, 0, f"raw={raw}\n{out.stdout}\n{out.stderr}")
            line = rate_line(out.stdout, "Prefill")
            self.assertEqual(line, base)
            self.assertNotIn("in flight", line)

    def test_reading_missing_prompt_read_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_total": 40000, "prompt_tokens": 40000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertEqual(pre, base)
        self.assertNotIn("now", pre)
        self.assertNotIn("in flight", pre)

    def test_generating_generate_shows_now_rate_and_in_flight_suffix(self):
        live = {"state": "generating", "tok_s": 31.2, "generated": 412}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("now ", gen)
        self.assertIn("31.2", gen)
        self.assertIn("+412 in flight", gen)
        pre = rate_line(out.stdout, "Prefill")
        self.assertTrue(pre.startswith("Prefill    last "), pre)
        self.assertNotIn("in flight", pre)

    def test_generating_generate_line_exact_format(self):
        live = {"state": "generating", "tok_s": 31.2, "generated": 412}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(rate_line(out.stdout, "Generate"),
                         "Generate   now      31.2 tok/s   avg            - tok/s  (- tok, +412 in flight)")

    def test_generating_prefill_line_stays_idle_form(self):
        # no generating-phase Prefill "now": the line is the plain last/avg idle form
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        live = {"state": "generating", "tok_s": 31.2, "generated": 412, "prefill_tok_s_mean": 1500.0,
                "elapsed_s": 10.0}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertEqual(pre, base)
        self.assertIn("last ", pre)
        self.assertNotIn("now", pre)
        self.assertNotIn("in flight", pre)

    def test_generating_missing_generated_shows_now_without_in_flight_suffix(self):
        live = {"state": "generating", "tok_s": 31.2}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("now ", gen)
        self.assertIn("31.2", gen)
        self.assertNotIn("in flight", gen)

    def test_idle_prefill_generate_use_last(self):
        out = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(out.returncode, 0, out.stderr)
        for prefix in ("Prefill", "Generate"):
            line = rate_line(out.stdout, prefix)
            self.assertNotIn("now", line)
            self.assertNotIn("in flight", line)

    def test_unloaded_prefill_generate_use_last(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        out = run_stats(self.serve(live={"state": "unloaded"}))
        self.assertEqual(out.returncode, 0, out.stderr)
        for prefix in ("Prefill", "Generate"):
            self.assertEqual(rate_line(out.stdout, prefix), rate_line(idle.stdout, prefix))

    def test_generating_bad_tok_s_falls_back_to_idle_generate_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Generate")
        for ts in [None, "fast", True]:
            out = run_stats(self.serve(live={"state": "generating", "tok_s": ts, "generated": 412}))
            self.assertEqual(out.returncode, 0, f"tok_s={ts!r}\n{out.stderr}")
            line = rate_line(out.stdout, "Generate")
            self.assertEqual(line, base)   # byte-identical to the idle run: port never appears here
            self.assertIn("last ", line)
            self.assertNotIn("in flight", line)

    def test_reading_finished_prompt_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        for read in [40000, 39999]:   # a finished read ends at total, or total - 1 with the last token held back
            live = {"state": "reading", "prefill_tok_s_mean": 1300.0, "prompt_read": read,
                    "prompt_total": 40000, "prompt_tokens": 40000}
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, f"prompt_read={read}\n{out.stderr}")
            pre = rate_line(out.stdout, "Prefill")
            self.assertEqual(pre, base)   # stale: the read can no longer grow
            self.assertNotIn("now", pre)
            self.assertNotIn("in flight", pre)

    def test_reading_non_positive_prefill_rate_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        for pv in [0, -5]:
            live = {"state": "reading", "prefill_tok_s_mean": pv, "prompt_read": 100,
                    "prompt_total": 200, "prompt_tokens": 200}
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, f"prefill={pv!r}\n{out.stderr}")
            pre = rate_line(out.stdout, "Prefill")
            self.assertEqual(pre, base)
            self.assertNotIn("now", pre)
            self.assertNotIn("in flight", pre)

    def test_reading_prompt_read_past_total_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_read": 50000,
                "prompt_total": 40000, "prompt_tokens": 40000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertEqual(pre, base)
        self.assertNotIn("now", pre)
        self.assertNotIn("in flight", pre)

    def test_reading_negative_reused_does_not_subtract(self):
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_reused": -1,
                "prompt_read": 100, "prompt_total": 200, "prompt_tokens": 200}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIn("now ", pre)
        self.assertIn("+100/200 in flight", pre)

    def test_reading_negative_prompt_read_falls_back_to_idle_prefill_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Prefill")
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_read": -1,
                "prompt_total": 40000, "prompt_tokens": 40000}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertEqual(pre, base)   # negative prompt_read: no live prefill at all
        self.assertNotIn("now", pre)
        self.assertNotIn("in flight", pre)

    def test_reading_reused_covering_the_prompt_shows_now_without_in_flight_suffix(self):
        for ru, read, total in [(40000, 20000, 40000),    # reused == total
                                (200000, 100500, 102000)]:   # reused past total
            live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_reused": ru,
                    "prompt_read": read, "prompt_total": total, "prompt_tokens": total}
            out = run_stats(self.serve(live=live))
            self.assertEqual(out.returncode, 0, f"prompt_reused={ru}\n{out.stderr}")
            pre = rate_line(out.stdout, "Prefill")
            self.assertIn("now ", pre)
            self.assertIn("1234.5", pre)
            self.assertNotIn("in flight", pre)   # nothing fresh left to count

    def test_reading_reused_above_read_clamps_fresh_read_to_zero(self):
        live = {"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_reused": 150,
                "prompt_read": 100, "prompt_total": 200, "prompt_tokens": 200}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIn("now ", pre)
        self.assertIn("+0/50 in flight", pre)

    def test_generating_negative_tok_s_falls_back_to_idle_generate_line(self):
        idle = run_stats(self.serve(live={"state": "idle"}))
        self.assertEqual(idle.returncode, 0, idle.stderr)
        base = rate_line(idle.stdout, "Generate")
        live = {"state": "generating", "tok_s": -1, "generated": 412}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertEqual(gen, base)
        self.assertIn("last ", gen)
        self.assertNotIn("in flight", gen)

    def test_generating_zero_tok_s_shows_now(self):
        live = {"state": "generating", "tok_s": 0.0, "generated": 3}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("now ", gen)
        self.assertIn("0.0 tok/s", gen)
        self.assertIn("+3 in flight", gen)

    def test_generating_negative_zero_tok_s_shows_zero(self):
        body = '{"live": {"state": "generating", "tok_s": -0.0, "generated": 3}}'   # raw text: -0.0 survives parsing
        out = run_stats(self.serve(metrics_body=body))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("now ", gen)
        self.assertIn("0.0 tok/s", gen)
        self.assertNotIn("-0.0", gen)

    def test_generating_negative_generated_shows_now_without_in_flight_suffix(self):
        live = {"state": "generating", "tok_s": 31.2, "generated": -1}
        out = run_stats(self.serve(live=live))
        self.assertEqual(out.returncode, 0, out.stderr)
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("now ", gen)
        self.assertIn("31.2", gen)
        self.assertNotIn("in flight", gen)

    def test_resumed_maya_totals_show_no_negative_and_pairs_drive_generate(self):
        # the saved bug moment: reused > prompt in totals (a resumed request's reused holds the earlier output
        # too), and engine_generated/decode_ms cover only each request's last segment. Nothing may go negative:
        # the Prefill count is Maya's growing prompt total 37939 (never prompt minus reused, which is negative
        # here), Prefill last/avg are "-" (both requests are visibly multi-call and reused > prompt),
        # Generate last is the newest request's own decode_tok_s, and Generate avg is the honest pair ratio
        # 1405 / 23.5 s = 59.8 labelled as its 2 requests; the Generate count is the true output total 66983.
        out = run_stats(self.serve(metrics_body=MAYA_RESUMED))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIsNone(re.search(r"-\d", pre), pre)   # never a negative count
        self.assertEqual(pre, "Prefill    last        - tok/s   avg            - tok/s"
                              "  (37939, 103515 cached)")   # 79 columns: no room for the word "tok"
        gen = rate_line(out.stdout, "Generate")
        self.assertIsNone(re.search(r"-\d", gen), gen)
        self.assertIn("last     54.5 tok/s", gen)         # the newest request's own decode rate
        self.assertAlmostEqual(avg_tok_s(gen), 59.8, delta=0.1)
        self.assertEqual(avg_req_count(gen), 2)           # the label says which requests the avg covers
        self.assertIn("(66983 tok)", gen)                 # the running output total, not the pair sum

    def test_normal_maya_totals_match_hand_computation(self):
        # reused < prompt for every request: the Prefill count is Maya's prompt total 5000 with 1000 cached;
        # Prefill avg is the fresh-over-ms ratio (5000-1000) / 2.5 s = 1600 over 1 request (no prefill_tok_s so
        # last is "-"); Generate last is the newest request's decode_tok_s 60, avg 900 / 15 s = 60 over 1
        # request, and the Generate count is output_tokens.
        body = {"engine": ENGINE, "live": {"state": "idle"},
                "requests": [{"prompt_tokens": 5000, "reused": 1000, "output_tokens": 900,
                              "engine_generated": 900, "prompt_ms": 2500.0, "decode_ms": 15000.0,
                              "decode_tok_s": 60.0}],
                "totals": {"requests": 1, "prompt_tokens": 5000, "reused": 1000, "output_tokens": 900,
                           "prompt_ms": 2500.0, "decode_ms": 15000.0}}
        prom = ('llamacpp:prompt_tokens_total{model="m"} 4000\n'
                'llamacpp:prompt_tokens_cached_total{model="m"} 1000\n'
                'llamacpp:prompt_seconds_total{model="m"} 2.5\n'
                'llamacpp:tokens_predicted_total{model="m"} 900\n'
                'llamacpp:tokens_predicted_seconds_total{model="m"} 15.0\n')
        out = run_stats(self.serve(metrics_body=body, prometheus=prom))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(rate_line(out.stdout, "Prefill"),
                         "Prefill    last        - tok/s   avg(1)    1600.0 tok/s  (5000 tok, 1000 cached)")
        self.assertEqual(rate_line(out.stdout, "Generate"),
                         "Generate   last     60.0 tok/s   avg(1)      60.0 tok/s  (900 tok)")

    def test_maya_generate_avg_dashes_when_no_pairs(self):
        # a resumed request with no engine_generated: no consistent pair, so the Generate avg is "-" (no bogus
        # totals avg), while last stays the request's own 54.5; the row is "unknown" (output 33512 with no
        # generated) with reused > prompt, so the Prefill last/avg dash, and the Prefill count is the growing
        # prompt total 17651 (the mirror's -32795 = prompt minus reused never reaches the dashboard)
        body = {"engine": ENGINE, "live": {"state": "idle"},
                "requests": [{"prompt_tokens": 17651, "reused": 50446, "output_tokens": 33512,
                              "decode_ms": 13137.2, "decode_tok_s": 54.5}],
                "totals": {"requests": 1, "prompt_tokens": 17651, "reused": 50446, "output_tokens": 33512,
                           "prompt_ms": 181.0, "decode_ms": 13137.2}}
        prom = ('llamacpp:prompt_tokens_total{model="m"} -32795\n'
                'llamacpp:prompt_tokens_cached_total{model="m"} 50446\n'
                'llamacpp:prompt_seconds_total{model="m"} 0.181\n'
                'llamacpp:tokens_predicted_total{model="m"} 33512\n'
                'llamacpp:tokens_predicted_seconds_total{model="m"} 13.1372\n')
        out = run_stats(self.serve(metrics_body=body, prometheus=prom))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIsNone(re.search(r"-\d", pre), pre)
        self.assertEqual(pre, "Prefill    last        - tok/s   avg            - tok/s"
                              "  (17651, 50446 cached)")
        self.assertEqual(rate_line(out.stdout, "Generate"),
                         "Generate   last     54.5 tok/s   avg            - tok/s  (33512 tok)")

    def _maya_server(self):
        server = MayaServer(("127.0.0.1", 0), MayaHandler)
        server.live = {"state": "idle"}
        server.prometheus = ""    # counts come from the JSON totals, not the Prometheus mirror
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        return server

    @staticmethod
    def _req(k):
        prompt, reused, out, gen = 2000 + 100 * k, 500 + 50 * k, 150 + 10 * k, 150 + 10 * k
        pms, dms = 1000.0 + 10 * k, 3000.0 + 20 * k
        return {"prompt_tokens": prompt, "reused": reused, "output_tokens": out,
                "engine_generated": gen, "prompt_ms": pms, "decode_ms": dms,
                "decode_tok_s": round(gen / (dms / 1000), 1),
                "prefill_tok_s": round((prompt - reused) / (pms / 1000), 1)}

    @staticmethod
    def _totals(reqs):
        return {"requests": len(reqs),
                "prompt_tokens": sum(r["prompt_tokens"] for r in reqs),
                "reused": sum(r["reused"] for r in reqs),
                "output_tokens": sum(r["output_tokens"] for r in reqs),
                "prompt_ms": sum(r["prompt_ms"] for r in reqs),
                "decode_ms": sum(r["decode_ms"] for r in reqs)}

    def _body(self, window, seen):
        return {"engine": ENGINE, "live": {"state": "idle"}, "requests": window,
                "totals": self._totals(seen)}   # totals accumulate over every request ever seen

    def test_maya_multi_frame_rolling_window_never_negative_or_receding(self):
        # Maya keeps only the newest 12 requests; across frames a 13th request arrives and pushes the oldest
        # out of that window. Rates never use frame-to-frame counter differences, so a rolling-out request must
        # not make a rate negative, and the running token counts must not decrease.
        server = self._maya_server()
        base = [self._req(k) for k in range(12)]        # 12 finished requests, newest first
        new = {"prompt_tokens": 5000, "reused": 1000, "output_tokens": 300, "engine_generated": 300,
               "prompt_ms": 1500.0, "decode_ms": 4000.0, "decode_tok_s": 75.0, "prefill_tok_s": 2666.7}
        server.metrics_body = self._body(base, base)    # frame 1: the 12 requests are the whole history
        mod, frame1 = load_stats_module(server.server_address[1])
        server.metrics_body = self._body([new] + base[:11], [new] + base)   # frame 2: 13 seen, oldest dropped
        frame2 = mod.render()
        c1, c2 = rate_counts(frame1), rate_counts(frame2)
        for stdout in (frame1, frame2):
            for prefix in ("Prefill", "Generate"):
                self.assertIsNone(re.search(r"-\d", rate_line(stdout, prefix)), stdout)
        self.assertTrue(all(b >= a for a, b in zip(c1, c2)), f"counts decreased: {c1} -> {c2}")
        self.assertGreater(c2, c1)   # a real new request grew the running totals

    def test_maya_failed_json_frame_dashes_rates_without_jump(self):
        # three frames where the middle one cannot fetch /metrics: rates show "-" that frame, the cached and
        # output counts fall back to the running Prometheus mirror, and nothing goes negative, implausible or
        # discontinuous; the mirror's prompt_tokens_total is prompt minus reused, a different quantity than
        # Maya's prompt total, so only the prompt count dashes that frame; the good frames render real rates.
        server = self._maya_server()
        base = [self._req(k) for k in range(4)]
        fresh = sum(r["prompt_tokens"] - r["reused"] for r in base)
        reused = sum(r["reused"] for r in base)
        out = sum(r["output_tokens"] for r in base)
        prom = ('llamacpp:prompt_tokens_total{model="m"} %d\n'
                'llamacpp:prompt_tokens_cached_total{model="m"} %d\n'
                'llamacpp:prompt_seconds_total{model="m"} %s\n'
                'llamacpp:tokens_predicted_total{model="m"} %d\n'
                'llamacpp:tokens_predicted_seconds_total{model="m"} %s\n'
                % (fresh, reused, sum(r["prompt_ms"] for r in base) / 1000, out,
                   sum(r["decode_ms"] for r in base) / 1000))
        server.prometheus = prom
        server.metrics_body = self._body(base, base)
        mod, good1 = load_stats_module(server.server_address[1])
        server.metrics_body = None       # /metrics cannot be fetched this frame
        server.metrics_status = 404
        bad = mod.render()
        server.metrics_status = 200
        server.metrics_body = self._body(base, base)   # JSON is back
        good2 = mod.render()
        for stdout in (good1, bad, good2):
            for prefix in ("Prefill", "Generate"):
                line = rate_line(stdout, prefix)
                self.assertIsNone(re.search(r"-\d", line), stdout)   # never a negative
                try:
                    a = avg_tok_s(line)
                except ValueError:
                    continue   # avg is a dash: nothing to bound
                self.assertLess(0, a, line)
                self.assertLess(a, 100000, f"implausible avg in {line}")
        # the failed frame dashes both last and avg; the mirror keeps the cached and output counts continuous,
        # while the prompt count shows "-" rather than the mirror's different quantity (prompt minus reused)
        for prefix in ("Prefill", "Generate"):
            self.assertIn("last        - tok/s", rate_line(bad, prefix))
            self.assertRegex(rate_line(bad, prefix), r"avg +- tok/s")   # padded "avg" label, then the dash
        self.assertIn("(- tok", rate_line(bad, "Prefill"))
        self.assertEqual(rate_counts(bad), (None, reused, out))
        self.assertEqual(rate_counts(bad)[1:], rate_counts(good2)[1:])   # no jump in the mirrored counts
        self.assertEqual(rate_counts(good1)[0], sum(r["prompt_tokens"] for r in base))

    def test_maya_prefill_prompt_count_never_drops_when_a_multicall_finishes(self):
        # a multi-call request adds far more to reused than to prompt_tokens, so the old fresh count
        # (prompt minus reused) dropped by thousands when one finished; the Prefill count is Maya's running
        # prompt total, which only grows: a resumed request (prompt 17651, reused 50446, output 33512)
        # completing between two frames may not decrease the Prefill count or the Generate count.
        server = self._maya_server()
        base = [self._req(k) for k in range(3)]
        multi = {"prompt_tokens": 17651, "reused": 50446, "output_tokens": 33512,
                 "engine_generated": 716, "prompt_ms": 181.0, "decode_ms": 13137.2, "decode_tok_s": 54.5}
        server.metrics_body = self._body(base, base)
        mod, frame1 = load_stats_module(server.server_address[1])
        self.assertEqual(rate_counts(frame1)[0], sum(r["prompt_tokens"] for r in base))
        server.metrics_body = self._body([multi] + base, [multi] + base)   # the multi-call request finished
        frame2 = mod.render()
        c1, c2 = rate_counts(frame1), rate_counts(frame2)
        for stdout in (frame1, frame2):
            for prefix in ("Prefill", "Generate"):
                self.assertIsNone(re.search(r"-\d", rate_line(stdout, prefix)), stdout)
        self.assertTrue(all(b >= a for a, b in zip(c1, c2)), f"counts decreased: {c1} -> {c2}")
        self.assertEqual(c2, (c1[0] + 17651, c1[1] + 50446, c1[2] + 33512))   # the whole request, not a clamp

    def test_maya_footer_names_the_listed_requests_window(self):
        # Maya's avg covers only the requests its list holds, not the server's whole uptime
        out = run_stats(self.serve(metrics_body=MAYA_RESUMED))
        self.assertEqual(out.returncode, 0, out.stderr)
        footer = "last = newest request, avg(N) = over the N listed. Ctrl+C to exit."
        self.assertIn(footer, out.stdout)
        self.assertLessEqual(len(footer), 80)
        self.assertNotIn("since server start", out.stdout)

    def test_maya_multicall_newest_dashes_prefill_last_and_is_out_of_the_avg(self):
        # single-call rows have output_tokens == engine_generated, so output > 1.1 * generated + 16 marks a
        # visibly multi-call row, whose prompt_ms covers only its last call. The newest row here is multi-call
        # with reused < prompt (it would otherwise count), so Prefill last is "-" rather than the row below:
        # the footer promises the NEWEST request. The avg still uses the one consistent row, (2000-500) fresh /
        # 1.0 s = 1500.0, not the multi-call row's (10000-2000) / 1.0 s = 8000.0. Generate is untouched: its
        # last is still the newest row's decode_tok_s and both rows have consistent pairs for the avg.
        good = self._req(0)   # prompt 2000, reused 500, prompt_ms 1000 → prefill_tok_s 1500.0
        multi = {"prompt_tokens": 10000, "reused": 2000, "output_tokens": 9000, "engine_generated": 500,
                 "prompt_ms": 1000.0, "decode_ms": 5000.0, "decode_tok_s": 100.0, "prefill_tok_s": 8000.0}
        out = run_stats(self.serve(metrics_body={"engine": ENGINE, "live": {"state": "idle"},
                                                 "requests": [multi, good],
                                                 "totals": self._totals([multi, good])}))
        self.assertEqual(out.returncode, 0, out.stderr)
        pre = rate_line(out.stdout, "Prefill")
        self.assertIn("last        - tok/s", pre)   # never the multi-call row's 8000, nor the next row's 1500
        self.assertAlmostEqual(avg_tok_s(pre), 1500.0, delta=0.1)
        self.assertEqual(avg_req_count(pre), 1)       # the multi-call row is out of the avg window
        gen = rate_line(out.stdout, "Generate")
        self.assertIn("last    100.0 tok/s", gen)    # decode rates stay on the newest row
        self.assertEqual(avg_req_count(gen), 2)
        # a list of only multi-call rows leaves nothing consistent: Prefill last and avg both dash
        only = run_stats(self.serve(metrics_body={"engine": ENGINE, "live": {"state": "idle"},
                                                  "requests": [multi], "totals": self._totals([multi])}))
        self.assertEqual(only.returncode, 0, only.stderr)
        pre = rate_line(only.stdout, "Prefill")
        self.assertIn("last        - tok/s", pre)
        self.assertRegex(pre, r"avg +- tok/s")

    # the review row: a request of two roughly equal engine calls (output = 2 * engine_generated), which the
    # old output > 2 * generated + 16 test missed; 200 > 1.1 * 100 + 16 catches it
    TWO_CALLS = {"prompt_tokens": 5000, "reused": 1000, "output_tokens": 200, "engine_generated": 100,
                 "prompt_ms": 1000.0, "prefill_tok_s": 4000.0, "decode_ms": 1000.0, "decode_tok_s": 100.0}

    def _prefill_of(self, row):
        out = run_stats(self.serve(metrics_body={"engine": ENGINE, "live": {"state": "idle"},
                                                 "requests": [row], "totals": self._totals([row])}))
        self.assertEqual(out.returncode, 0, out.stderr)
        return rate_line(out.stdout, "Prefill")

    def assert_prefill_dashes(self, pre):
        self.assertIn("last        - tok/s", pre)     # newest row flagged: last shows "-"
        self.assertRegex(pre, r"avg +- tok/s")        # and nothing is left for the avg: no avg(N) at all

    def test_maya_two_equal_calls_row_is_multi_call(self):
        # output 200 vs engine_generated 100 (two equal calls): flagged multi-call, so its own
        # prefill_tok_s 4000.0 never reaches the dashboard, and it is out of the Prefill avg
        pre = self._prefill_of(self.TWO_CALLS)
        self.assert_prefill_dashes(pre)
        self.assertNotIn("4000.0", pre)

    def test_maya_unknown_generated_rows_are_out_of_prefill(self):
        # engine_generated missing, None or 0 with output 200 > 16 is "unknown": nothing ties the row's
        # prompt_ms to its whole prompt, so the row is treated like a multi-call one: Prefill last "-", avg "-"
        for drop in ("missing", None, 0):
            with self.subTest(engine_generated=drop):
                if drop == "missing":
                    row = {k: v for k, v in self.TWO_CALLS.items() if k != "engine_generated"}
                else:
                    row = {**self.TWO_CALLS, "engine_generated": drop}
                self.assert_prefill_dashes(self._prefill_of(row))

    def test_maya_single_call_row_close_to_generated_is_counted(self):
        # output 205 vs engine_generated 200: a single call with a slightly faster-growing output, 205 is not
        # over 1.1 * 200 + 16 = 236, so the row keeps its Prefill last and its avg(1) = (5000-1000) / 1.0 s
        row = {**self.TWO_CALLS, "output_tokens": 205, "engine_generated": 200}
        pre = self._prefill_of(row)
        self.assertRegex(pre, r"last\s+4000\.0 tok/s")
        self.assertAlmostEqual(avg_tok_s(pre), 4000.0, delta=0.1)
        self.assertEqual(avg_req_count(pre), 1)

    def test_maya_multi_call_flags(self):
        # the flag itself, beyond the two rows above: equal calls and any bigger output are multi-call,
        # missing/None/0 generated with output > 16 is unknown, a small or absent output is unjudgeable,
        # and output close to the generated stays a counted single call
        server = self._maya_server()
        server.metrics_body = self._body([], [])
        mod, _ = load_stats_module(server.server_address[1])
        row = lambda **kw: {**{"output_tokens": 200, "engine_generated": 100}, **kw}   # noqa: E731
        for r, want in [(row(), True),                                   # output == 2 * generated
                        (row(output_tokens=127), True),                  # just over 1.1 * 100 + 16 = 126
                        (row(output_tokens=126), False),                 # exactly at the bound: single call
                        (row(output_tokens=205, engine_generated=200), False),
                        (row(engine_generated=None), True),              # unknown: 200 > 16
                        (row(engine_generated=0), True),
                        ({**row(), "engine_generated": "100"}, True),    # a non-number generated is no proof
                        ({"output_tokens": 17}, True),                   # unknown even just past 16
                        ({"output_tokens": 16}, False),                  # a small output: not flagged
                        ({}, False),                                     # no output to compare: unjudgeable
                        ({"engine_generated": 100}, False)]:
            self.assertIs(mod.maya_multi_call(r), want, r)

    def test_maya_negative_totals_clamp_to_zero(self):
        # a malformed negative running total must render 0, never a negative count: the JSON totals clamp,
        # and so do the mirrored cached and output counts of a frame whose JSON fetch failed
        out = run_stats(self.serve(metrics_body={
            "engine": ENGINE, "live": {"state": "idle"}, "requests": [],
            "totals": {"requests": 1, "prompt_tokens": -5, "reused": -7, "output_tokens": -3}}))
        self.assertEqual(out.returncode, 0, out.stderr)
        for prefix in ("Prefill", "Generate"):
            self.assertIsNone(re.search(r"-\d", rate_line(out.stdout, prefix)), out.stdout)
        self.assertIn("(0 tok, 0 cached)", rate_line(out.stdout, "Prefill"))
        self.assertIn("(0 tok)", rate_line(out.stdout, "Generate"))
        self.assertEqual(rate_counts(out.stdout), (0, 0, 0))
        prom = ('llamacpp:prompt_tokens_total{model="m"} -4000\n'
                'llamacpp:prompt_tokens_cached_total{model="m"} -7\n'
                'llamacpp:tokens_predicted_total{model="m"} -9\n')
        out = run_stats(self.serve(metrics_status=404, prometheus=prom))   # JSON fetch failed
        self.assertEqual(out.returncode, 0, out.stderr)
        for prefix in ("Prefill", "Generate"):
            self.assertIsNone(re.search(r"-\d", rate_line(out.stdout, prefix)), out.stdout)
        self.assertEqual(rate_counts(out.stdout), (None, 0, 0))   # the prompt total still has no fallback

    def test_maya_avg_labels_padded_so_paren_columns_line_up(self):
        # "avg(12)" is wider than "avg" and grows again from N = 9 to 10, so Maya pads the label to a fixed
        # width: the "avg(N)" parens and the trailing count parens sit at the same index on the Prefill and
        # Generate lines for N = 2, 9 and 12, and for "-" too.
        server = self._maya_server()
        server.metrics_body = self._body([], [])
        mod, _ = load_stats_module(server.server_address[1])
        for n in (2, 9, 12):
            reqs = [self._req(k) for k in range(n)]
            server.metrics_body = self._body(reqs, reqs)
            frame = mod.render()
            pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
            self.assertEqual(avg_req_count(pre), n, pre)
            self.assertEqual(avg_req_count(gen), n, gen)
            self.assertEqual(pre.index("("), gen.index("("), f"N={n}:\n{pre}\n{gen}")   # the "avg(N)" column
            self.assertEqual(pre.rindex("("), gen.rindex("("), f"N={n}:\n{pre}\n{gen}")  # the count column
        server.metrics_body = self._body([], [])   # both avgs "-": no "avg(N)" label at all
        frame = mod.render()
        pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
        self.assertNotIn("avg(", pre)
        self.assertNotIn("avg(", gen)
        self.assertEqual(pre.rindex("("), gen.rindex("("), f"{pre}\n{gen}")
        # a count on one line and a dash on the other must not shift the trailing columns either
        keep = [self._req(k) for k in range(9)]
        nodec = [{k: v for k, v in r.items() if k not in ("decode_ms", "decode_tok_s")}
                 for r in keep]   # engine_generated kept (a missing one is "unknown", out of Prefill):
                                  # no decode_ms pair, so Prefill "avg(9)" and Generate "-"
        server.metrics_body = {"engine": ENGINE, "live": {"state": "idle"}, "requests": nodec,
                               "totals": self._totals(keep)}
        frame = mod.render()
        pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
        self.assertIn("avg(9)", pre)
        self.assertNotIn("avg(", gen)
        self.assertEqual(pre.rindex("("), gen.rindex("("), f"{pre}\n{gen}")

    def test_importing_the_module_does_not_start_the_polling_loop(self):
        # importing must parse no arguments, fetch nothing and print nothing, whatever sys.argv holds (even
        # the script's own --once args); rendering still works once configure() has applied parsed options
        import importlib.util
        from importlib.machinery import SourceFileLoader
        server = self._maya_server()
        server.metrics_body = self._body([], [])
        loader = SourceFileLoader("llm_stats_import_check", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_import_check", loader))
        argv, out = sys.argv, io.StringIO()
        sys.argv = ["llm-stats", "--once", "--engine", "maya", "--host", "127.0.0.1",
                    "--port", str(server.server_address[1])]
        try:
            with contextlib.redirect_stdout(out):
                loader.exec_module(mod)
        finally:
            sys.argv = argv
        self.assertEqual(server.hits, 0, "importing llm-stats reached the server")
        self.assertEqual(out.getvalue(), "", "importing llm-stats printed a dashboard")
        mod.configure(mod.p.parse_args(["--engine", "maya", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        self.assertIn("Prefill", mod.render())   # rendering still works when asked for

    def test_importing_under_pytest_argv_does_not_exit(self):
        # argparse at module level made "import llm-stats" under pytest's own sys.argv exit(2) before the
        # tests ever ran: parsing belongs in main(), so exec_module must neither exit nor poll
        import importlib.util
        from importlib.machinery import SourceFileLoader
        server = self._maya_server()
        server.metrics_body = self._body([], [])
        loader = SourceFileLoader("llm_stats_pytest_argv", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_pytest_argv", loader))
        argv, out = sys.argv, io.StringIO()
        sys.argv = ["pytest", "-q"]
        try:
            with contextlib.redirect_stdout(out):
                loader.exec_module(mod)   # SystemExit here (or any hit on the stub) fails the test
        finally:
            sys.argv = argv
        self.assertEqual(server.hits, 0, "importing llm-stats reached the server")
        self.assertEqual(out.getvalue(), "", "importing llm-stats printed a dashboard")
        mod.configure(mod.p.parse_args(["--engine", "maya", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        self.assertIn("Prefill", mod.render())

    def test_maya_rate_lines_and_footer_fit_80_columns(self):
        # 8-digit running totals, with and without a live request: Prefill, Generate and the footer all stay
        # within 80 columns. The counts compact to k/M ("12.3M, 87.7M cached") and a live request's progress
        # alone is shown when the totals would not fit beside it ("+12M/88M in flight").
        server = self._maya_server()
        reqs = [self._req(k) for k in range(3)]
        big = {"prompt_tokens": 12345678, "reused": 87654321, "output_tokens": 98765432}
        server.metrics_body = {"engine": ENGINE, "live": {"state": "idle"}, "requests": reqs, "totals": big}
        mod, _ = load_stats_module(server.server_address[1])
        cases = [
            ({"state": "idle"}, "(12.3M, 87.7M cached)", "(98765432 tok)"),   # exact counts still fit Generate
            ({"state": "reading", "prefill_tok_s_mean": 1234.5, "prompt_reused": 10, "prompt_read": 12345678,
              "prompt_total": 87654321, "prompt_tokens": 87654321},           # 8-digit read of an 8-digit prompt
             "(+12M/88M in flight)", "(98765432 tok)"),
            ({"state": "generating", "tok_s": 31.2, "generated": 12345678},
             "(12.3M, 87.7M cached)", "(98.8M, +12M in flight)"),
        ]
        for live, want_pre, want_gen in cases:
            server.metrics_body = {"engine": ENGINE, "live": live, "requests": reqs, "totals": big}
            frame = mod.render()
            pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
            self.assertIn(want_pre, pre)     # the compact form is what rendered, not a wider one
            self.assertIn(want_gen, gen)
            self.assertLessEqual(len(pre), 80, pre)
            self.assertLessEqual(len(gen), 80, gen)
            self.assertLessEqual(len(frame.splitlines()[-1]), 80, frame)   # the footer
            self.assertEqual(pre.rindex("("), gen.rindex("("), f"{pre}\n{gen}")
        # the widest case that still keeps exact counts: two 6-digit ones, "(999949, 987654 cached)", which
        # fills line 80 exactly; the first 7-digit count is where the k/M compaction takes over
        server.metrics_body = {"engine": ENGINE, "live": {"state": "idle"}, "requests": reqs,
                               "totals": {"prompt_tokens": 999949, "reused": 987654, "output_tokens": 1234}}
        pre = rate_line(mod.render(), "Prefill")
        self.assertIn("(999949, 987654 cached)", pre)
        self.assertEqual(len(pre), 80, pre)
        server.metrics_body = {"engine": ENGINE, "live": {"state": "idle"}, "requests": reqs,
                               "totals": {"prompt_tokens": 9999999, "reused": 9876543, "output_tokens": 1234}}
        pre = rate_line(mod.render(), "Prefill")
        self.assertIn("(10.0M, 9.9M cached)", pre)
        self.assertLessEqual(len(pre), 80, pre)
        # maya_count stays within 6 characters whatever the count, which is what keeps the lines within 80
        self.assertEqual(max(len(mod.maya_count(v)) for v in
                             (0, 999, 1000, 48987, 999949, 999999, 12345678, 987654321,
                              10 ** 12, 10 ** 15, 10 ** 18 - 1)), 6)
        self.assertEqual(mod.maya_count(999999), "1.0M")   # never "1000.0k"
        # the widest live prefill: 9-digit read and total still fit, with "(" aligned with Generate's
        live = {"state": "reading", "prefill_tok_s_mean": 99999.9, "prompt_reused": 0, "prompt_read": 999999997,
                "prompt_total": 999999999, "prompt_tokens": 999999999}
        server.metrics_body = {"engine": ENGINE, "live": live, "requests": reqs, "totals": big}
        frame = mod.render()
        pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
        self.assertIn("(+1.0B/1.0B in flight)", pre)
        self.assertLessEqual(len(pre), 80, pre)
        self.assertEqual(pre.rindex("("), gen.rindex("("), f"{pre}\n{gen}")
        live = {**live, "prompt_read": 998999999, "prompt_total": 999499999, "prompt_tokens": 999499999}
        server.metrics_body = {"engine": ENGINE, "live": live, "requests": reqs, "totals": big}
        frame = mod.render()
        pre, gen = rate_line(frame, "Prefill"), rate_line(frame, "Generate")
        self.assertIn("(+999M/999M in flight)", pre)   # the widest count pair below a billion
        self.assertLessEqual(len(pre), 80, pre)
        self.assertEqual(pre.rindex("("), gen.rindex("("), f"{pre}\n{gen}")
        # maya_short stays within 4 characters for every count below a billion
        self.assertEqual(max(len(mod.maya_short(v)) for v in
                             (0, 999, 1000, 9949, 9950, 99999, 999499, 999500, 999999, 9949999, 999499999,
                              999500000, 999999999)), 4)
        self.assertEqual(mod.maya_short(999999), "1.0M")   # never "1000k"
        self.assertEqual(mod.maya_short(12345), "12k")


BASALT_ENGINE = {"version": "0.4.1", "quant": "Q4_K_XL", "kv": "fp16"}
PROMETHEUS = (
    "# HELP llamacpp:prompt_tokens_total prompt tokens processed\n"
    'llamacpp:prompt_tokens_total{model="test"} 5000\n'
    'llamacpp:prompt_seconds_total{model="test"} 2.5\n'
    'llamacpp:tokens_predicted_total{model="test"} 900\n'
    'llamacpp:tokens_predicted_seconds_total{model="test"} 15.0\n'
)


class BasaltHandler(StubHandler):
    def do_GET(self):
        routes = {
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 8192}}]},
            "/metrics": {"engine": BASALT_ENGINE,
                         "totals": {"prompt": 5000, "reused": 1200, "prompt_ms": 2500.0,
                                    "written": 900, "decode_ms": 15000.0},
                         "live": {"slots": {"active": 1}, "queued": 2}},
            "/slots": [{"id": 0, "n_ctx": 8192, "is_processing": True, "ctx_used": 512,
                        "tok_s": 42.5, "drafts_offered": 10, "drafts_accepted": 7}],
        }
        self.respond(routes)


class BasaltLiveServer(HTTPServer):
    live = {}
    slots = [{"id": 0, "n_ctx": 524288, "is_processing": True, "ctx_used": 1000, "tok_s": 0.0}]


class BasaltLiveHandler(StubHandler):
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 524288}}]},
            "/metrics": {"engine": BASALT_ENGINE, "live": self.server.live,
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        })


class LlamaCppHandler(StubHandler):
    def do_GET(self):
        routes = {
            "/health": {"status": "ok"},
            "/v1/models": {"data": [{"id": "llama-test", "meta": {"n_ctx": 4096}}]},
            "/metrics": PROMETHEUS,
            "/slots": [],
        }
        self.respond(routes)


def serve(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
    return server


class LlmStatsHeaderTest(unittest.TestCase):
    # the exact header and rate lines these stubs produce: a format change must update them on purpose
    GOLDEN = {"basalt": "Basalt @ http://127.0.0.1:{port}   model: basalt-test   ctx: 8192\n"
                        "           basalt 0.4.1, Q4_K_XL, kv fp16",
              "llamacpp": "llama.cpp @ http://127.0.0.1:{port}   model: llama-test   ctx: 4096"}
    GOLDEN_RATES = {
        "basalt": {"Prefill": "Prefill    last        - tok/s   avg/req   1520.0 tok/s   (3800, 1200 cached)",
                   "Generate": "Generate   last        - tok/s   avg/req     60.0 tok/s   (900 tok)"},
        "llamacpp": {"Prefill": "Prefill    last        - tok/s   avg   2000.0 tok/s   (5000 tok, - cached)",
                     "Generate": "Generate   last        - tok/s   avg     60.0 tok/s   (900 tok)"},
    }

    def assert_header_golden(self, handler, golden):
        server = serve(handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        out = run_stats(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        head = lines[0]
        if len(lines) > 1 and lines[1].startswith("           "):
            head += "\n" + lines[1]   # Basalt/Maya engine extras moved to their own 80-column line
        self.assertEqual(head, golden.format(port=port))
        return out

    def test_basalt_header_golden(self):
        out = self.assert_header_golden(BasaltHandler, self.GOLDEN["basalt"])
        self.assertIn("Live       -", out.stdout)   # static layout: the Live line stays, this stub reports no state

    def test_llamacpp_header_golden(self):
        out = self.assert_header_golden(LlamaCppHandler, self.GOLDEN["llamacpp"])
        self.assertIn("llama.cpp", out.stdout)
        self.assertNotIn("Live", out.stdout)

    def test_basalt_rate_lines_golden(self):
        out = self.assert_header_golden(BasaltHandler, self.GOLDEN["basalt"])
        for prefix, golden in self.GOLDEN_RATES["basalt"].items():
            self.assertEqual(rate_line(out.stdout, prefix), golden)

    def test_llamacpp_rate_lines_golden(self):
        out = self.assert_header_golden(LlamaCppHandler, self.GOLDEN["llamacpp"])
        for prefix, golden in self.GOLDEN_RATES["llamacpp"].items():
            self.assertEqual(rate_line(out.stdout, prefix), golden)

    def test_once_footers_of_basalt_and_llamacpp(self):
        # Maya's footer names its listed-request window and Basalt's --once one names the per-request avg;
        # only llama.cpp still claims the avg spans the server's whole uptime
        want = {BasaltHandler: "last = most recent request, avg/req = per request since start. Ctrl+C to exit.",
                LlamaCppHandler: "last = most recent request, avg = since server start. Ctrl+C to exit."}
        for handler, footer in want.items():
            server = serve(handler)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            out = run_stats(server.server_address[1])
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(footer, out.stdout)
            self.assertNotIn("Maya lists", out.stdout)


ROUTER_MODELS = {"data": [
    {"id": "deepseek-v4.1-flash", "status": {"value": "unloaded"}, "meta": {"n_ctx": 716800}},
    {"id": "qwen3.8-flash-next", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}},
    {"id": "qwen3.8-flash-next-vision", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}},
]}
ROUTER_CTX = {"deepseek-v4.1-flash": 716800, "qwen3.8-flash-next": 262144,
              "qwen3.8-flash-next-vision": 262144}


class RouterServer(HTTPServer):
    model_alias = "qwen3.8-flash-next"


class RouterHandler(StubHandler):
    # a Basalt router: several models on one port, the active one named only by /props model_alias
    def do_GET(self):
        alias = self.server.model_alias
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": ROUTER_MODELS,
            "/props": {"model_alias": alias, "model_path": f"/models/{alias}.gguf",
                       "default_generation_settings": {"n_ctx": ROUTER_CTX[alias]}},
            "/metrics": {"engine": BASALT_ENGINE, "live": {},
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": [],
        })


class SingleModelPropsHandler(StubHandler):
    # one model on the port and a /props naming another alias: data[0] must still win
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 8192}}]},
            "/props": {"model_alias": "other-model",
                       "default_generation_settings": {"n_ctx": 4096}},
            "/metrics": {"engine": BASALT_ENGINE, "live": {},
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": [],
        })


class LlmStatsRouterHeaderTest(unittest.TestCase):
    """The header must name the router's ACTIVE model, which /v1/models cannot tell (a RAM-parked model
    also reports "loaded"): /props model_alias picks the entry out of the list."""

    def header(self, handler, alias=None):
        if alias is None:
            server = serve(handler)
        else:
            server = handler(("127.0.0.1", 0), RouterHandler)
            server.model_alias = alias
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.splitlines()[0], out.stdout

    def test_router_header_names_the_active_model(self):
        head, out = self.header(RouterServer, "qwen3.8-flash-next")
        self.assertEqual(head.split("   ")[1:], ["model: qwen3.8-flash-next", "ctx: 262144"])
        self.assertNotIn("deepseek", out)

    def test_router_header_after_a_swap(self):
        head, out = self.header(RouterServer, "deepseek-v4.1-flash")
        self.assertEqual(head.split("   ")[1:], ["model: deepseek-v4.1-flash", "ctx: 716800"])
        self.assertNotIn("qwen", out)

    def test_router_header_names_the_third_entry(self):
        # the alias is data[2]: a header still naming data[0] (DeepSeek) means the alias was ignored
        head, out = self.header(RouterServer, "qwen3.8-flash-next-vision")
        self.assertEqual(head.split("   ")[1:], ["model: qwen3.8-flash-next-vision", "ctx: 262144"])
        self.assertNotIn("deepseek", out)

    def test_one_model_data_zero_wins_over_another_alias(self):
        head, out = self.header(SingleModelPropsHandler)
        self.assertEqual(head.split("   ")[1:], ["model: basalt-test", "ctx: 8192"])
        self.assertNotIn("other-model", out)


class LlmStatsRouterPropsFallbackTest(unittest.TestCase):
    """Odd /v1/models bodies must not skip the /props fallback: a non-dict entry or a dict "data" used to
    raise inside server_info() and take the whole /props block with it, leaving the header at "?"."""

    def server_info(self, models, props):
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader("llm_stats_props_fallback", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_props_fallback", loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        bodies = {"/v1/models": models, "/props": props}
        mod.get = lambda path, **kw: bodies[path]
        return mod.server_info()

    def test_non_dict_entry_keeps_a_usable_model_and_ctx(self):
        models = {"data": ["x", {"id": "q", "meta": {"n_ctx": 5}}]}
        props = {"model_alias": "q", "default_generation_settings": {"n_ctx": 7}}
        got = self.server_info(models, props)
        self.assertEqual(got[:2], ("q", 5))   # the dict entry names it, /props backs it up
        self.assertEqual(got[2], [{"id": "q", "meta": {"n_ctx": 5}}])   # the entries go out too

    def test_dict_data_keeps_a_usable_model_and_ctx(self):
        models = {"data": {"a": 1}}
        props = {"model_alias": "q", "default_generation_settings": {"n_ctx": 7}}
        got = self.server_info(models, props)
        self.assertEqual(got[:2], ("q", 7))   # no usable list: model and ctx from /props
        self.assertEqual(got[2], [])


class LlmStatsBasaltLiveTest(unittest.TestCase):
    """Basalt's live block: a Live line and "now" rates while its first request still runs (totals still 0).
    Field shapes follow Basalt's serve/service.py: phase "reading the prompt" while reading, a slot's `reused`
    stays None until the first token, and `prefill_done` counts the cached prefix as read."""
    GEN = {"state": "generating", "phase": "thinking", "prompt_tokens": 23499, "generated": 10403,
           "elapsed_s": 129.9, "tok_s": 104.7, "prefill_tok_s_mean": 1797.9, "slots": {"active": 1}, "queued": 0}
    READ = {"state": "reading", "phase": "reading the prompt", "prompt_tokens": 23499, "generated": 0,
            "elapsed_s": 4.2, "tok_s": None, "prefill_tok_s_mean": 1800.5, "slots": {"active": 1}, "queued": 0}
    GEN_ROW = {"id": 0, "n_ctx": 524288, "is_processing": True, "state": "decoding", "max_tokens": 64000,
               "generated": 10403, "prompt_tokens": 23499, "prefill_done": 23499, "reused": 0}
    READ_ROW = {"id": 0, "n_ctx": 524288, "is_processing": True, "state": "prefill", "generated": 0,
                "prompt_tokens": 23499, "prefill_done": 8192, "reused": None}

    def run_live(self, live, slots=None):
        server = BasaltLiveServer(("127.0.0.1", 0), BasaltLiveHandler)
        server.live = live
        if slots is not None:
            server.slots = slots
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_generating_live_line_and_now_rate(self):
        out = self.run_live(self.GEN, [self.GEN_ROW])
        self.assertEqual(live_line(out), "Live       thinking     104.7 tok/s  elapsed  129.9 s"
                                         "  generated 10403/64000 tok")
        self.assertEqual(rate_line(out, "Generate"),
                         "Generate   now     104.7 tok/s   avg/req        - tok/s   (0 tok)")   # steady total; the count is on the Live line
        self.assertTrue(rate_line(out, "Prefill").startswith("Prefill    last        - tok/s"))

    def test_reading_live_line_shortens_phase(self):
        line = live_line(self.run_live(self.READ, [self.READ_ROW]))   # "reading the prompt" -> "reading"
        self.assertEqual(line, "Live       reading" + " " * 17 + "  elapsed    4.2 s  prompt 8192/23499 tok")

    def test_long_phases_get_short_ascii_labels_and_columns_hold(self):
        gen = live_line(self.run_live(self.GEN, [self.GEN_ROW]))
        for phase, want in [("writing a tool call: search_files", "tool call"), ("tool call complete", "tool done"),
                            ("summarizing context", "summarizi~")]:
            line = live_line(self.run_live({**self.GEN, "phase": phase}, [self.GEN_ROW]))
            self.assertTrue(line.startswith(f"Live       {want:<10}  "), line)
            self.assertEqual(gen.index("elapsed"), line.index("elapsed"))
            line.encode("ascii")   # a non-ASCII cut mark would crash a non-UTF-8 terminal
        self.assertLessEqual(len(gen), 80)

    def test_newest_request_without_a_slot_does_not_label_the_running_one(self):
        # parallel: the live block is a newer request still waiting for a slot, while slot 0 runs another one
        live = {**self.GEN, "phase": "reading the prompt", "prompt_tokens": 500, "generated": 0, "elapsed_s": 0.3}
        out = self.run_live(live, [self.GEN_ROW])
        line = live_line(out)
        self.assertTrue(line.endswith("generated 10403/64000 tok"), line)
        self.assertNotIn("reading", line)
        self.assertNotIn("elapsed", line)
        self.assertTrue(rate_line(out, "Generate").endswith("(0 tok)"), out)   # the total keeps its form

    def test_reading_prefill_counts_cache_until_basalt_reports_it(self):
        out = self.run_live(self.READ, [self.READ_ROW])   # reused None: prefill_done includes the cached prefix
        # the totals stay put while a prompt is read: the read progress is on the Live line and the slot row
        self.assertEqual(rate_line(out, "Prefill"), "Prefill    now    1800.5 tok/s   avg/req        - tok/s"
                                                    "   (0 tok, 0 cached)")
        self.assertTrue(rate_line(out, "Generate").startswith("Generate   last        - tok/s"))

    def test_reading_known_reuse_counts_only_fresh_tokens(self):
        out = self.run_live(self.READ, [{**self.READ_ROW, "prefill_done": 9000, "reused": 8000}])
        self.assertTrue(rate_line(out, "Prefill").startswith("Prefill    now"), out)
        self.assertTrue(rate_line(out, "Prefill").endswith("(0 tok, 0 cached)"), out)   # the totals stay put while a prompt is read

    def test_reading_before_progress_hides_stale_rate(self):
        for done in (None, 0):   # the batched engine still holds the previous request's prefill rate
            out = self.run_live(self.READ, [{**self.READ_ROW, "prefill_done": done}])
            self.assertTrue(rate_line(out, "Prefill").startswith("Prefill    last "), (done, out))
            self.assertTrue(live_line(out).endswith("prompt 23499 tok" if done is None else "prompt 0/23499 tok"), out)

    def test_prefill_now_survives_a_second_decoding_slot(self):
        # card pool: a slot reads its prompt while another decodes, and Basalt then names the live state
        # "generating": len(busy) == 2 and `row` is {}, yet the newest request's own progress and the
        # live rate that belongs to it must still show, and the decoding slot keeps its Generate "now"
        live = {"state": "generating", "phase": "reading the prompt", "prompt_tokens": 50000, "generated": 0,
                "elapsed_s": 2.6, "tok_s": 180.0, "prefill_tok_s_mean": 7800.0, "slots": {"active": 2}, "queued": 0}
        rows = [{**self.GEN_ROW, "id": 0},
                {**self.READ_ROW, "id": 1, "prompt_tokens": 50000, "prefill_done": 20000, "reused": None}]
        out = self.run_live(live, rows)
        pre = rate_line(out, "Prefill")
        self.assertTrue(pre.startswith("Prefill    now"), pre)
        self.assertIn("7800.0 tok/s", pre)
        self.assertTrue(pre.endswith("(0 tok, 0 cached)"), pre)   # totals, not the read progress
        self.assertTrue(rate_line(out, "Generate").startswith("Generate   now"), out)

    def test_prefill_now_while_no_slot_decodes(self):
        # the honest "reading" live state: nothing decodes, so every busy row reads its prompt
        live = {"state": "reading", "phase": "reading the prompt", "prompt_tokens": 50000, "generated": 0,
                "elapsed_s": 2.6, "tok_s": None, "prefill_tok_s_mean": 7800.0, "slots": {"active": 1}, "queued": 0}
        rows = [{**self.READ_ROW, "prompt_tokens": 50000, "prefill_done": 20000, "reused": None},
                {"id": 1, "n_ctx": 524288, "is_processing": False, "ctx_used": 0}]
        pre = rate_line(self.run_live(live, rows), "Prefill")
        self.assertTrue(pre.startswith("Prefill    now"), pre)
        self.assertIn("7800.0 tok/s", pre)
        self.assertTrue(pre.endswith("(0 tok, 0 cached)"), pre)   # totals, not the read progress

    def test_prefill_now_needs_the_live_block_of_the_reading_request(self):
        # the live block (and its rate) is the newest request's: prompt_tokens 9999 is not the reading
        # slot's 50000, so that rate belongs to no running slot and the Prefill line stays on "last"
        live = {"state": "generating", "phase": "reading the prompt", "prompt_tokens": 9999, "generated": 0,
                "elapsed_s": 2.6, "tok_s": 180.0, "prefill_tok_s_mean": 7800.0, "slots": {"active": 2}, "queued": 0}
        rows = [{**self.GEN_ROW, "id": 0},
                {**self.READ_ROW, "id": 1, "prompt_tokens": 50000, "prefill_done": 20000, "reused": None}]
        pre = rate_line(self.run_live(live, rows), "Prefill")
        self.assertTrue(pre.startswith("Prefill    last "), pre)
        self.assertNotIn("now", pre)

    def test_two_reading_slots_show_no_live_prefill_rate(self):
        live = {"state": "reading", "phase": "reading the prompt", "prompt_tokens": 50000, "generated": 0,
                "elapsed_s": 2.6, "tok_s": None, "prefill_tok_s_mean": 7800.0, "slots": {"active": 2}, "queued": 0}
        rows = [{**self.READ_ROW, "prompt_tokens": 50000, "prefill_done": 20000},
                {**self.READ_ROW, "id": 1, "prompt_tokens": 50000, "prefill_done": 5000}]
        pre = rate_line(self.run_live(live, rows), "Prefill")   # two reads: the rate has no single owner
        self.assertTrue(pre.startswith("Prefill    last "), pre)
        self.assertNotIn("now", pre)

    def test_several_busy_slots_show_only_totals(self):
        live = {**self.GEN, "tok_s": 210.0, "generated": 0, "phase": "reading the prompt", "elapsed_s": 0.5}
        rows = [{**self.GEN_ROW, "generated": 5000}, {**self.READ_ROW, "id": 1, "generated": 0},
                {"id": 2, "is_processing": False}]
        out = self.run_live(live, rows)
        line = live_line(out)
        self.assertTrue(line.endswith("2 req, 5.0k tok"), line)
        self.assertNotIn("reading", line)
        self.assertNotIn("elapsed", line)
        self.assertIn("210.0 tok/s", line)
        self.assertEqual(rate_line(out, "Generate"),
                         "Generate   now     210.0 tok/s   avg/req        - tok/s   (0 tok)")   # steady total; the count is on the Live line
        # the live block belongs to the reading slot (its prompt 23499), so its rate owns the Prefill line
        pre = rate_line(out, "Prefill")
        self.assertTrue(pre.startswith("Prefill    now"), (pre, out))
        self.assertIn("1797.9 tok/s", pre)
        self.assertTrue(pre.endswith("(0 tok, 0 cached)"), pre)   # totals, not the read progress

    def test_one_busy_of_several_slots_uses_its_row(self):
        out = self.run_live(self.GEN, [{"id": 0, "is_processing": False}, {**self.GEN_ROW, "id": 1}])
        self.assertTrue(live_line(out).endswith("generated 10403/64000 tok"))

    def test_bad_values_fall_back(self):
        # the live block names prompt 9999, not the reading row's 23499: its rate stays unowned, as the
        # bad tok_s and prefill rate must too, so both lines fall back to "last"
        for live in [{**self.GEN, "prompt_tokens": 9999, "tok_s": "fast", "generated": True, "elapsed_s": None},
                     {**self.GEN, "prompt_tokens": 9999, "tok_s": -1.0},
                     {**self.READ, "prefill_tok_s_mean": 0}, "broken", []]:
            out = self.run_live(live, [self.READ_ROW])
            self.assertTrue(rate_line(out, "Prefill").startswith("Prefill    last "), (live, out))
            self.assertTrue(rate_line(out, "Generate").startswith("Generate   last "), (live, out))
            self.assertNotIn("in flight", out)

    def test_idle_shows_the_static_idle_live_line(self):
        out = self.run_live({"state": "idle", "tok_s": None})
        self.assertEqual(live_line(out), "Live       idle")   # static layout: the line never comes and goes
        self.assertTrue(rate_line(out, "Generate").startswith("Generate   last "))

    def test_other_static_states_are_named_or_dashed(self):
        for state in ("loading", "unloaded", "asleep"):   # states with nothing live to show get their name
            self.assertEqual(live_line(self.run_live({"state": state})), f"Live       {state}")
        for live in ({}, {"state": ""}, {"state": "thinking"}, "broken", []):   # unknown or missing: a dash
            self.assertEqual(live_line(self.run_live(live)), "Live       -")

    def test_reading_without_any_progress_still_shows_the_state(self):
        out = self.run_live({"state": "reading"}, [{**self.READ_ROW, "prefill_done": None}])
        self.assertEqual(live_line(out), "Live       reading")   # no phase, elapsed or progress: state only


def slot_line(stdout):
    return next((l for l in stdout.splitlines() if l.startswith("Slot 0")), "")


class LlmStatsMayaCtxTest(unittest.TestCase):
    """Maya's used context on the slot line, from /metrics (its /slots has no used count)."""
    serve = LlmStatsMayaTest.serve

    def slot(self, **cfg):
        out = run_stats(self.serve(**cfg))
        self.assertEqual(out.returncode, 0, out.stderr)
        return slot_line(out.stdout)

    def test_generating_counts_prompt_plus_generated(self):
        line = self.slot(live={**LIVE, "prompt_tokens": 1000})
        self.assertIn("ctx    7905/524288", line)
        self.assertIn("[", line)   # the bar is drawn

    def test_reading_counts_generated_of_a_resumed_request(self):
        line = self.slot(live={"state": "reading", "phase": "reading the prompt", "prompt_tokens": 5000,
                               "generated": 6905})
        self.assertIn("ctx   11905/524288", line)

    def test_reading_fresh_request_counts_prompt(self):
        line = self.slot(live={"state": "reading", "prompt_tokens": 5000, "generated": 0})
        self.assertIn("ctx    5000/524288", line)

    def test_unloaded_shows_dash(self):
        line = self.slot(live={"state": "unloaded"}, requests=[{"prompt_tokens": 100, "output_tokens": 5}])
        self.assertIn("ctx       -/524288", line)

    def test_bad_newest_request_does_not_fall_back(self):
        line = self.slot(live={"state": "idle"}, requests=["bad", {"prompt_tokens": 100, "output_tokens": 5}])
        self.assertIn("ctx       -/524288", line)

    def test_idle_uses_last_request(self):
        line = self.slot(live={"state": "idle"}, requests=[
            {"prompt_tokens": 229237, "output_tokens": 1307}, {"prompt_tokens": 10, "output_tokens": 5}])
        self.assertIn("ctx  230544/524288", line)

    def test_idle_without_requests_shows_dash(self):
        line = self.slot(live={"state": "idle"})
        self.assertIn("ctx       -/524288", line)
        self.assertNotIn("[", line)

    def test_running_without_prompt_tokens_shows_dash(self):
        self.assertIn("ctx       -/524288", self.slot(live=LIVE))

    def test_bad_values_show_dash(self):
        for live, reqs in [({**LIVE, "prompt_tokens": True}, []),
                           ({**LIVE, "prompt_tokens": -3}, []),
                           ({"state": "idle"}, [{"prompt_tokens": "9", "output_tokens": 1}]),
                           ({"state": "idle"}, [{"prompt_tokens": 9}]),
                           ({"state": "idle"}, ["not a dict"])]:
            with self.subTest(live=live, reqs=reqs):
                self.assertIn("ctx       -/524288", self.slot(live=live, requests=reqs))

    def test_bad_generated_counts_prompt_only(self):
        self.assertIn("ctx    1000/524288", self.slot(live={**LIVE, "prompt_tokens": 1000, "generated": -1}))

    def test_non_list_requests_body_renders(self):
        self.assertIn("ctx       -/524288", self.slot(live={"state": "idle"}, requests={"a": 1}))

    def test_used_clamps_to_context(self):
        self.assertIn("ctx  524288/524288", self.slot(live={**LIVE, "prompt_tokens": 600000}))


NVIDIA_GPU_STUB = r"""#!/bin/sh
case "$*" in
  *compute-apps*) [ -f "__APPS__" ] || exit 1; cat "__APPS__"; exit 0;;
  *uuid*)         [ -f "__UUIDS__" ] || exit 1; cat "__UUIDS__"; exit 0;;
  *utilization*)  [ -f "__GPUS__" ] || exit 1; cat "__GPUS__"; exit 0;;
esac
exit 1
"""

SS_STUB = r"""#!/bin/sh
[ -f "__SS__" ] || exit 1
cat "__SS__"
"""


class TotalBasaltServer(HTTPServer):
    slots = []           # the /slots list the test mutates between frames
    live = {}            # the /metrics live block the test mutates between frames
    requests = []        # the /metrics finished-request records the test mutates between frames


class TotalBasaltHandler(StubHandler):
    # a Basalt stub whose /slots rows, /metrics live block and finished-request records the test controls
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 524288}}]},
            "/metrics": {"engine": BASALT_ENGINE, "live": self.server.live,
                         "requests": self.server.requests,
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        })


class FlipBasaltHandler(TotalBasaltHandler):
    # the same stub after its server was swapped for llama.cpp: /health no longer names the service and
    # /metrics answers Prometheus text like llama-server's
    def do_GET(self):
        if self.server.llama:
            self.respond({"/health": {"status": "ok"}, "/metrics": PROMETHEUS})
            return
        super().do_GET()


class TotalClock:
    """A fake time module for the dashboard: the test advances t and wall itself, so frame intervals are exact."""
    def __init__(self, t=1000.0, wall=1000.0):
        self.t, self.wall = t, wall

    def monotonic(self):
        return self.t

    def time(self):
        return self.wall


class LlmStatsBasaltTotalTest(unittest.TestCase):
    """Basalt's all-slot Prefill/Generate totals: finished requests are measured from the exact windows Basalt
    lists on /metrics, and running rows only supply the provisional share until that record arrives."""
    GEN = {"state": "generating", "slots": {"active": 2}, "queued": 0}
    LIVE_FOOTER = "all slots; last = newest done, avg = since this view started. Ctrl+C to exit."
    ONCE_FOOTER = "last = most recent request, avg/req = per request since start. Ctrl+C to exit."

    def serve(self):
        server = TotalBasaltServer(("127.0.0.1", 0), TotalBasaltHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def load(self, args=None):
        """The module in-process against the stub, --engine basalt (or the test's args, with "{port}" for the
        stub's port), live view, on the test's own clock."""
        import importlib.util
        from importlib.machinery import SourceFileLoader
        self.server = self.serve()
        loader = SourceFileLoader("llm_stats_basalt_total", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_basalt_total", loader))
        loader.exec_module(mod)
        mod.configure(mod.p.parse_args([a.replace("{port}", str(self.server.server_address[1])) for a in
                                        (args or ["--engine", "basalt", "--host", "127.0.0.1", "--port", "{port}"])]))
        mod.ONCE = False
        self.clock = TotalClock()
        mod.time = self.clock   # render()'s and total_sample()'s clock: the test says when a frame happens
        return mod

    def frame(self, mod, slots, live, records=None, advance=1.0):
        """One frame: the test mutates the stub's rows, live block and finished records, moves the clock on by
        advance seconds, and renders."""
        self.server.slots = slots
        self.server.live = live
        self.server.requests = records if records is not None else []
        self.clock.t += advance
        self.clock.wall += advance
        return mod.render()

    @staticmethod
    def dec(sid, started, generated):
        return {"id": sid, "n_ctx": 524288, "is_processing": True, "state": "decoding",
                "started": started, "generated": generated}

    def dcf(self, sid, started, generated, ttft):
        # a decoding row that knows its first token: its Generate window opens at started + ttft
        return {**self.dec(sid, started, generated), "ttft_s": ttft}

    @staticmethod
    def pre(sid, started, done, reused=None):
        return {"id": sid, "n_ctx": 524288, "is_processing": True, "state": "prefill",
                "started": started, "prefill_done": done, "reused": reused, "generated": 0}

    @staticmethod
    def rec(slot, time, ttft, duration, output, ms=None, prompt=0, reused=0):
        """A Basalt /metrics finished-request record: decode [time + ttft, time + duration], and its read
        window only when prompt_ms is numeric."""
        r = {"slot": slot, "time": time, "ttft_s": ttft, "duration_s": duration,
             "output_tokens": output}
        if ms is not None:
            r["prompt_ms"] = ms
            r["prompt_tokens"] = prompt
            r["reused"] = reused
        return r

    def test_a_finished_record_counts_only_its_view_window(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        out = self.frame(mod, [], {**self.GEN, "tok_s": 250.0}, advance=1.8,
                         records=[self.rec(0, t0, 0.0, 1.8, 450)])
        self.assertEqual(mod.TOT["gen_tok"], 450)
        self.assertAlmostEqual(mod.TOT["gen_s"], 1.8, delta=1e-6)
        self.assertEqual(mod.TOT["gen_show"], 450)
        self.assertIn("avg    250.0 tok/s", rate_line(out, "Generate"))

    def test_b_running_request_is_provisional_then_the_record_replaces_it(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        row = self.dcf(0, t0, 250, 0.0)
        out = self.frame(mod, [row], {**self.GEN, "tok_s": 250.0})
        self.assertEqual(mod.TOT["gen_tok"], 0)   # still provisional: no finished record has arrived
        self.assertEqual(mod.TOT["gen_show"], 250)
        self.assertAlmostEqual(mod.TOT["gen_s"], 1.0, delta=1e-6)
        self.assertIn("avg    250.0 tok/s", rate_line(out, "Generate"))

        out = self.frame(mod, [], {**self.GEN, "tok_s": 250.0}, advance=0.8,
                         records=[self.rec(0, t0, 0.0, 1.8, 450)])
        self.assertEqual(mod.TOT["gen_tok"], 450)   # the record replaces the provisional row exactly
        self.assertEqual(mod.TOT["gen_show"], 450)
        self.assertAlmostEqual(mod.TOT["gen_s"], 1.8, delta=1e-6)
        self.assertIn("avg    250.0 tok/s", rate_line(out, "Generate"))

    def test_c_request_decoding_before_the_view_counts_only_its_after_view_tokens(self):
        mod = self.load()
        self.frame(mod, [self.dcf(0, self.clock.wall - 1.0, 100, 1.0)], self.GEN)   # t0, plus a base of 100
        t0 = self.clock.wall
        out = self.frame(mod, [], self.GEN, advance=5.0,
                         records=[self.rec(0, t0 - 2.0, 1.0, 7.0, 600)])
        self.assertAlmostEqual(mod.TOT["gen_tok"], 500.0)   # 600 output, 100 decoded before t0
        self.assertAlmostEqual(mod.TOT["gen_s"], 5.0, delta=1e-9)
        self.assertAlmostEqual(mod.TOT["gen_show"], 500.0)
        self.assertIn("avg    100.0 tok/s", rate_line(out, "Generate"))

    def test_d_two_overlapping_decode_windows_are_measured_as_one_union(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        recs = [self.rec(1, t0 + 1.0, 0.0, 2.0, 600), self.rec(0, t0, 0.0, 2.0, 400)]
        out = self.frame(mod, [], self.GEN, advance=3.0, records=recs)
        self.assertEqual(mod.TOT["gen_tok"], 1000)
        self.assertAlmostEqual(mod.TOT["gen_s"], 3.0, delta=1e-9)   # [t0, t0+2] union [t0+1, t0+3]
        self.assertIn("avg    333.3 tok/s", rate_line(out, "Generate"))

    def test_e_two_overlapping_read_windows_are_measured_as_one_union(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        recs = [self.rec(1, t0, 3.0, 3.0, 0, ms=1500.0, prompt=8000, reused=4000),
                self.rec(0, t0, 2.0, 2.0, 0, ms=2000.0, prompt=10000, reused=0)]
        out = self.frame(mod, [], self.GEN, advance=3.0, records=recs)
        self.assertEqual(mod.TOT["pre_tok"], 14000)   # 10000 + (8000 - 4000): the cache is never "read"
        self.assertAlmostEqual(mod.TOT["pre_s"], 3.0, delta=1e-9)   # [t0, t0+2] union [t0+1.5, t0+3]
        self.assertIn("avg   4666.7 tok/s", rate_line(out, "Prefill"))

    def test_f_read_window_straddling_the_view_prorates_its_tokens(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        out = self.frame(mod, [], self.GEN,
                         records=[self.rec(0, t0 - 9.9, 10.0, 10.0, 0,
                                           ms=10000.0, prompt=100000, reused=0)])
        self.assertAlmostEqual(mod.TOT["pre_tok"], 1000.0, delta=1e-3)   # the visible 0.1 s of a 10 s read
        self.assertAlmostEqual(mod.TOT["pre_s"], 0.1, delta=1e-3)
        self.assertAlmostEqual(mod.TOT["pre_show"], 1000.0, delta=1e-3)
        self.assertIn("avg  10000.0 tok/s", rate_line(out, "Prefill"))

    def test_g_finished_requests_are_counted_once_and_old_records_ignored(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        recs = [self.rec(0, t0, 0.0, 1.0, 100), self.rec(1, t0 - 2.0, 0.0, 0.5, 999)]
        self.frame(mod, [], self.GEN, advance=2.0, records=recs)
        self.assertEqual(mod.TOT["gen_tok"], 100)   # the old record ended before t0: ignored
        self.frame(mod, [], self.GEN, records=recs)   # the same list again: counted at most once
        self.assertEqual(mod.TOT["gen_tok"], 100)
        self.assertAlmostEqual(mod.TOT["gen_s"], 1.0, delta=1e-6)

    def test_h_repeated_finished_records_keep_the_state_bounded(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        for _ in range(200):
            rec = self.rec(0, self.clock.wall, 0.0, 1.0, 250)
            self.frame(mod, [], self.GEN, records=[rec])
        self.assertLessEqual(len(mod.TOT["done"]), 12)   # only the current request list can be remembered
        self.assertEqual(mod.TOT["base"], {})   # no running rows: no baselines survive
        self.assertLessEqual(len(mod.TOT["gen_iv"]), 3)   # windows are merged or folded, never kept per frame

    def test_i_invalid_records_and_rows_are_skipped(self):
        mod = self.load()
        bad_row = self.dcf(0, self.clock.wall, 50, 1.0)
        bad_row["id"] = [0]   # a row whose slot id is not an integer cannot have a request key
        bad_rec = self.rec("0", self.clock.wall, 0.0, 1.0, 100)   # a record whose slot is not an int
        self.frame(mod, [bad_row], self.GEN, records=[bad_rec])
        self.assertEqual(mod.TOT["gen_tok"], 0)
        self.assertEqual(mod.TOT["gen_show"], 0)
        self.assertEqual(mod.TOT["done"], set())
        self.assertEqual(mod.TOT["base"], {})

    def test_unreachable_server_resets_the_measured_totals(self):
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        self.frame(mod, [], self.GEN, advance=2.0, records=[self.rec(0, t0, 0.0, 1.0, 300)])
        self.assertEqual(mod.TOT["gen_tok"], 300)
        self.server.shutdown()
        self.server.server_close()   # even with an explicit --engine/--port, an unreachable server resets
        out = mod.render()
        self.assertIn("Cannot reach", out)
        self.assertEqual(mod.TOT["gen_tok"], 0)
        self.assertIsNone(mod.TOT["t0"])

    def test_engine_change_resets_the_measured_totals(self):
        # --engine auto: the 5 s re-detect notices the swapped server, and the old engine's totals start over
        mod = self.load(["--engine", "auto", "--host", "127.0.0.1", "--port", "{port}"])
        self.server.RequestHandlerClass = FlipBasaltHandler
        self.server.llama = False
        self.frame(mod, [], self.GEN)   # the first frame: detect() finds basalt, the 5 s re-detect starts
        w = self.clock.wall
        self.frame(mod, [], self.GEN, records=[self.rec(0, w, 0.0, 1.0, 100)])
        self.frame(mod, [], self.GEN, records=[self.rec(0, w + 1.0, 0.0, 1.0, 200)])
        self.assertEqual(mod.TOT["gen_tok"], 300)
        self.server.llama = True   # the server is swapped for a llama.cpp one
        self.frame(mod, [], self.GEN, advance=5.0)   # the re-detect notices it
        self.assertEqual(mod.ENGINE, "llamacpp")
        self.assertEqual(mod.TOT["gen_tok"], 0)   # the new engine's totals start over
        self.assertIsNone(mod.TOT["t0"])

    def test_fold_bound_survives_the_frame_a_row_vanishes_in(self):
        # R2's record is listed while R1 still decodes; R1 finishes between one frame's /metrics and /slots
        # reads (so it is in neither list for that frame) and its record only arrives on the next frame
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        r2 = self.rec(1, t0 + 1.0, 0.0, 3.0, 600)   # decode [1002, 1005], counted while R1 is running
        self.frame(mod, [self.dcf(0, t0, 100, 0.0)], self.GEN, records=[r2])   # R1 decoding since t0
        self.frame(mod, [], self.GEN, records=[r2])   # R1 missing: it finished between the two reads
        self.frame(mod, [], self.GEN, records=[r2, self.rec(0, t0, 0.0, 8.9, 890)])   # its record lands
        self.assertAlmostEqual(mod.TOT["gen_s"], 8.9, delta=1e-6)   # [1001, 1009.9] union [1002, 1005]

    def test_read_fold_bound_uses_the_rows_started_not_its_estimate(self):
        # A's counted read [1000, 1002] must not fold away because B's row estimates its read start with
        # its estimated prompt_ms; B finishes between two frames' reads, and its record's exact read is
        # [1001.5, 1005]: the union stays [1000, 1005] = 5.0 s
        mod = self.load()
        self.frame(mod, [], self.GEN, advance=0.0)   # the first frame only sets t0 = the clock's start
        t0 = self.clock.wall
        a = self.rec(0, t0, 2.0, 3.0, 300, ms=2000.0, prompt=2000)   # counted read [1000, 1002]
        self.frame(mod, [], self.GEN, records=[a])
        b = {**self.dcf(1, t0 + 1.0, 100, 4.0), "prompt_ms": 1000.0, "prompt_tokens": 1000, "reused": 0}
        self.frame(mod, [b], self.GEN, advance=4.0, records=[a])   # its estimated read would start at 1004
        self.frame(mod, [], self.GEN, records=[a])   # B missing: it finished between the two reads
        self.frame(mod, [], self.GEN, records=[a, self.rec(1, t0 + 1.0, 4.0, 5.0, 500, ms=3500.0,
                                                           prompt=1000)])   # exact read [1001.5, 1005]
        self.assertAlmostEqual(mod.TOT["pre_s"], 5.0, delta=1e-9)   # [1000, 1002] union [1001.5, 1005]

    def test_decode_end_clamps_to_the_first_token(self):
        # rounding (ttft to 0.01, duration to 0.1) can put a record's end before its first token: the
        # decode window clamps to zero length, so gen_s never dips below the seconds counted so far
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        self.frame(mod, [], self.GEN, records=[self.rec(0, t0, 1.24, 1.2, 100)])
        self.assertEqual(mod.TOT["gen_s"], 0.0)
        self.assertEqual(mod.TOT["gen_tok"], 100)   # end == first: the full output is prorated to itself
        self.assertEqual(mod.TOT["gen_show"], 100)

    def test_baseline_survives_one_frame_without_the_row(self):
        # a pre-t0 request's baseline keys on its (id, started): a row missing for a single frame must not
        # drop it, or the request's whole generated count is re-baselined and gen_show falls to 0 on return
        mod = self.load()
        started = self.clock.wall - 2.0   # its first token two seconds later lands before t0: baseline mode
        self.frame(mod, [self.dcf(0, started, 100, 1.0)], self.GEN)   # t0, plus a baseline of 100
        self.frame(mod, [], self.GEN)   # the row is missing for one frame
        self.frame(mod, [self.dcf(0, started, 300, 1.0)], self.GEN)   # back, 200 tokens later
        self.assertAlmostEqual(mod.TOT["gen_show"], 200.0)   # 300 - 100: the baseline survived the gap

    def test_a_frame_without_a_requests_list_keeps_done(self):
        # a /metrics body whose requests is null: the records step is skipped and done must survive it, or
        # the next frame's newest-12 list recounts every record it still holds
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        recs = [self.rec(0, t0, 0.0, 1.0, 100)]
        self.frame(mod, [], self.GEN, records=recs)   # counted once
        self.server.slots, self.server.live, self.server.requests = [], self.GEN, None
        self.clock.t += 1.0
        self.clock.wall += 1.0
        mod.render()   # a frame with no requests list at all
        self.frame(mod, [], self.GEN, records=recs)   # the same record listed again
        self.assertEqual(mod.TOT["done"], {(0, t0)})
        self.assertEqual(mod.TOT["gen_tok"], 100)   # still counted exactly once
        self.assertAlmostEqual(mod.TOT["gen_s"], 1.0, delta=1e-6)

    def test_a_record_without_a_slot_is_still_counted(self):
        # _slot_of can return None: the record keys on ("-", time), which no row can match, and its row
        # left /slots at the same instant the record appeared, so there is no double count either way
        mod = self.load()
        self.frame(mod, [], self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        self.frame(mod, [], self.GEN, records=[self.rec(None, t0, 0.0, 2.0, 200)])
        self.assertEqual(mod.TOT["done"], {("-", t0)})
        self.assertEqual(mod.TOT["gen_tok"], 200)
        self.assertAlmostEqual(mod.TOT["gen_s"], 2.0, delta=1e-6)
        # a bool slot is not a slot: such a record is still skipped whole
        self.frame(mod, [], self.GEN, records=[self.rec(True, t0 + 1.0, 0.0, 1.0, 500)])
        self.assertEqual(mod.TOT["gen_tok"], 200)

    def test_windows_fold_every_frame_so_the_lists_stay_bounded(self):
        # the fold bound is this frame's own minimum: folding the previous frame's bound into it could only
        # ever pull it down until nothing folded again. A 0.5 s request finishes every 3 s for 300 s, the
        # windows never merge, and a bound that stops moving would leave gen_iv holding all 100 of them
        mod = self.load()
        idle = [{"id": 0, "n_ctx": 524288, "is_processing": False}]   # a read that works: the wall may lift
        self.frame(mod, idle, self.GEN)   # the first frame only sets t0
        t0 = self.clock.wall
        for f in range(1, 301):
            recs = [self.rec(0, t0 + f - 0.5, 0.0, 0.5, 10)] if f % 3 == 0 else None
            self.frame(mod, idle, self.GEN, records=recs)
        self.assertLessEqual(len(mod.TOT["gen_iv"]), 3)
        self.assertEqual(mod.TOT["gen_tok"], 1000)
        self.assertAlmostEqual(mod.TOT["gen_s"], 50.0, delta=0.01)   # 100 disjoint windows of 0.5 s

    def test_a_row_missing_for_three_frames_still_holds_the_fold_bound(self):
        # slot 0 decodes 1006..1300 at 40 tok/s while slot 1 runs 2 s on / 2 s off: slot 0's started must
        # hold the fold bound through the frames whose /slots answered empty (a failed read looks the same)
        # or slot 0's record at 1300 overlaps slot 1's already folded seconds (gen_s 340 and avg 51.1)
        mod = self.load()
        self.frame(mod, [], self.GEN, advance=0.0)   # the first frame only sets t0 = 1000
        for t in range(1001, 1301):
            m = t - 1006
            slots = []
            if not 1100 <= t <= 1102 and 0 <= m <= 293:   # slot 0 decodes the whole way, 40 tok/s
                slots = [self.dcf(0, 1006.0, 40 * m, 0.0)]
                if m % 4 < 2 and m - m % 4 <= 276:   # slot 1: 2 s on, 2 s off, 70 runs to 1284
                    slots.append(self.dcf(1, 1006.0 + m - m % 4, 40 * (m % 4), 0.0))
            recs = []
            if 2 <= m <= 278 and m % 4 == 2:   # a finished slot-1 run: its exact record
                recs.append(self.rec(1, 1006.0 + m - 2, 0.0, 2.0, 80))
            if m == 294:   # slot 0's own record lands at 1300
                recs.append(self.rec(0, 1006.0, 0.0, 294.0, 11760))
            out = self.frame(mod, slots, self.GEN, records=recs)
            if t == 1101:   # /slots empty: the open row holds its started and nothing folded away yet
                self.assertIn((0, 1006.0), mod.TOT.get("open", {}))
                self.assertEqual(mod.TOT.get("gen_s_done", 0.0), 0.0)
        self.assertEqual(mod.TOT.get("gen_tok"), 17360)
        self.assertAlmostEqual(mod.TOT.get("gen_s", 0.0), 294.0, delta=0.1)
        self.assertAlmostEqual(mod.TOT.get("gen_show", 0.0) / mod.TOT.get("gen_s", 1.0), 59.05, delta=0.05)
        self.assertAlmostEqual(avg_tok_s(rate_line(out, "Generate")), 59.0, delta=0.05)

    def test_an_open_key_unseen_for_600_s_stops_holding_the_fold_bound(self):
        # a row that vanishes without a record holds the fold bound (frames that miss it must not let later
        # windows fold past its start) but not forever: after 600 s without a sighting the key leaves open,
        # the bound is free to rise again and the recorded window folds out of the list unchanged
        mod = self.load()
        self.frame(mod, [], self.GEN, advance=0.0)   # the first frame only sets t0 = 1000
        self.frame(mod, [self.dcf(0, 1006.0, 0, 0.0)], self.GEN, advance=6.0)   # slot 0 seen from 1006
        for t in range(1007, 1011):   # ... and 1007..1010, then its row is gone and never brings a record
            self.frame(mod, [self.dcf(0, 1006.0, 40 * (t - 1006), 0.0)], self.GEN)
        self.frame(mod, [], self.GEN, advance=3.0,   # t = 1013: another slot's finished window [1011, 1013]
                 records=[self.rec(1, 1011.0, 0.0, 2.0, 80)])
        self.assertIn((0, 1006.0), mod.TOT.get("open", {}))
        self.assertEqual(mod.TOT.get("gen_s_done", 0.0), 0.0)   # the open key holds the bound at 1006
        idle = [{"id": 2, "n_ctx": 524288, "is_processing": False}]   # working reads: the wall may lift
        for _ in range(5):   # 503 s without a sighting at 1513: still open, still holding the bound
            self.frame(mod, idle, self.GEN, advance=100.0)
            self.assertIn((0, 1006.0), mod.TOT.get("open", {}))
        self.frame(mod, idle, self.GEN, advance=100.0)   # t = 1613: unseen for 603 s: the key leaves open
        self.assertNotIn((0, 1006.0), mod.TOT.get("open", {}))
        self.frame(mod, idle, self.GEN, advance=100.0)   # a frame later the bound rises and the window folds
        self.assertAlmostEqual(mod.TOT.get("gen_s_done", 0.0), 2.0, delta=1e-9)
        self.assertAlmostEqual(mod.TOT.get("gen_s", 0.0), 2.0, delta=1e-9)   # the union itself never moved

    def test_first_frame_dashes_both_avgs_and_shows_the_live_footer(self):
        mod = self.load()
        w = self.clock.wall
        out = self.frame(mod, [self.dec(0, w, 10), self.pre(1, w, 500)], {**self.GEN, "tok_s": 12.0})
        for prefix in ("Prefill", "Generate"):
            self.assertIn("avg        - tok/s", rate_line(out, prefix))   # nothing measured yet
        self.assertEqual(out.splitlines()[-1], self.LIVE_FOOTER)

    def test_once_labels_avg_per_request_and_shows_its_footer(self):
        server = self.serve()
        server.slots = [{"id": 0, "n_ctx": 524288, "is_processing": False}]
        out = run_stats(server.server_address[1])   # a single frame can measure nothing
        self.assertEqual(out.returncode, 0, out.stderr)
        for prefix in ("Prefill", "Generate"):
            self.assertIn("avg/req", rate_line(out.stdout, prefix))
        self.assertEqual(out.stdout.splitlines()[-1], self.ONCE_FOOTER)

    def test_idle_and_busy_runs_have_the_same_line_count(self):
        server = self.serve()
        port = server.server_address[1]
        server.slots = [{"id": 0, "n_ctx": 524288, "is_processing": False}]
        idle = run_stats(port)   # --once: no live view, but the static Live and Draft lines stay
        self.assertEqual(idle.returncode, 0, idle.stderr)
        self.assertIn("Live       -", idle.stdout)   # no live block state on this stub: the dash
        self.assertIn("Draft (last req) accepted -/-", idle.stdout)
        server.live = {"state": "generating", "phase": "writing", "tok_s": 40.0,
                       "elapsed_s": 1.0, "generated": 40, "max_tokens": 512}
        server.slots = [{"id": 0, "n_ctx": 524288, "is_processing": True, "state": "decoding",
                         "started": 1700000000.0, "generated": 40, "max_tokens": 512,
                         "drafts_offered": 8, "drafts_accepted": 6}]
        busy = run_stats(port)
        self.assertEqual(busy.returncode, 0, busy.stderr)
        self.assertIn("Draft (last req) accepted 6/8", busy.stdout)
        self.assertNotIn("Live       idle", busy.stdout)
        self.assertEqual(len(idle.stdout.splitlines()), len(busy.stdout.splitlines()),
                         f"idle:\n{idle.stdout}\nbusy:\n{busy.stdout}")

    def test_llamacpp_once_has_no_avg_per_request_and_its_old_footer(self):
        server = serve(LlamaCppHandler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("avg/req", out.stdout)
        self.assertEqual(out.stdout.splitlines()[-1],
                         "last = most recent request, avg = since server start. Ctrl+C to exit.")

    def test_slots_outage_of_four_frames_holds_the_fold_bound(self):
        # /slots fails for four frames: the request that starts at 1100.2 is in no read until the outage
        # ends, so only the wall of the last read that worked may hold the fold bound: R0's window must
        # not fold at the stale outage walls below its end of 1101.5 while R1's later window overlaps it
        for outage in (None, []):   # a null /slots body, and a read that lost every one of its rows
            mod = self.load()
            self.clock.wall = self.clock.t = 1089.0   # 1 s frames from 1090 on the test's own clock
            idle0 = {"id": 0, "n_ctx": 524288, "is_processing": False}
            idle1 = {"id": 1, "n_ctx": 524288, "is_processing": False}
            r0 = self.rec(0, 1095.0, 0.0, 6.5, 650)   # decode [1095, 1101.5], listed from frame 1102 on
            r1 = self.rec(1, 1100.2, 0.0, 19.8, 1980)   # decode [1100.2, 1120], listed from frame 1121
            for t in range(1090, 1122):
                recs = ([r0] if t >= 1102 else []) + ([r1] if t >= 1121 else [])
                if 1101 <= t <= 1104:
                    slots = outage   # the outage frames: no slot of either kind is readable
                elif 1095 <= t <= 1100:
                    slots = [self.dcf(0, 1095.0, 100.0 * (t - 1095.0), 0.0), idle1]
                elif 1105 <= t <= 1120:
                    slots = [idle0, self.dcf(1, 1100.2, 100.0 * (t - 1100.2), 0.0)]
                else:
                    slots = [idle0, idle1]
                self.frame(mod, slots, self.GEN, records=recs)
            self.assertAlmostEqual(mod.TOT.get("gen_s", 0.0), 25.0, places=6)   # the union [1095, 1120]
            self.assertAlmostEqual(mod.TOT.get("gen_show", 0.0), 2630.0, places=6)

    def test_slots_outage_of_ten_minutes_keeps_open_rows(self):
        # /slots returns nothing from 1100 on: the request decoding when the outage began must keep holding
        # its started in the fold bound for as long as the read fails, or the bound rises past its window,
        # the closed slot 1 windows folded into the scalar are counted again when its record lands at 1907
        # and the total ends up above the true union of the decode windows
        mod = self.load()
        self.clock.wall = self.clock.t = 999.0   # 1 s frames from 1000 on the test's own clock
        idle0 = {"id": 0, "n_ctx": 524288, "is_processing": False}
        idle1 = {"id": 1, "n_ctx": 524288, "is_processing": False}
        r0 = self.rec(0, 1006.0, 0.0, 900.0, 90000)   # decode [1006, 1906], listed from frame 1907 on
        r1s = [self.rec(1, 1010.0 + 4 * k, 0.0, 2.0, 200) for k in range(227)]   # starts to 1914, ends 1916
        for t in range(1000, 1921):
            if t < 1100:   # the last good reads list both slots; from 1100 every read returns no rows
                row0 = self.dcf(0, 1006.0, 100.0 * (t - 1006.0), 0.0) if 1006 <= t else idle0
                live = [r["time"] for r in r1s if r["time"] <= t < r["time"] + 2.0]
                row1 = self.dcf(1, live[0], 100.0 * (t - live[0]), 0.0) if live else idle1
                slots = [row0, row1]
            else:
                slots = []
            fin = sorted(([r0] if t >= 1907 else []) + [r for r in r1s if t >= r["time"] + 3.0],
                         key=lambda r: r["time"] + r["duration_s"], reverse=True)
            self.frame(mod, slots, self.GEN, records=fin[:12])   # only the newest 12 finished records show
        self.assertAlmostEqual(mod.TOT.get("gen_s", 0.0), 906.0, places=6)   # [1006, 1908] + 2 + 2


class DetailBasaltServer(HTTPServer):
    engine = {}          # the /metrics "engine" block the test sets
    slots = []           # the /slots list the test sets
    requests = []        # the /metrics finished-request records the test sets


class DetailBasaltHandler(StubHandler):
    # a Basalt stub whose /metrics engine block, finished records and /slots list are set per test
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 131072}}]},
            "/metrics": {"engine": self.server.engine, "live": {},
                         "requests": self.server.requests,
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        })


class LlmStatsBasaltSlotDetailTest(unittest.TestCase):
    """The last-request line under every Basalt slot line (the newest finished record's prompt, its
    cached share, time to first token, output, decode rate and draft acceptance) and the Experts line
    of a routed-experts model. Static layout: both are always there for Basalt and never for Maya or
    llama.cpp."""
    BUSY = {"id": 0, "n_ctx": 131072, "is_processing": True, "state": "decoding", "ctx_used": 71072}
    IDLE = {"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}
    QWEN = {"slot": 0, "prompt_tokens": 70273, "reused": 70189, "ttft_s": 0.51, "output_tokens": 1500,
            "decode_tok_s": 228.7, "drafts_offered": 3613, "drafts_accepted": 2593}
    QWEN_LAST = "        last  70.3k in  99.9% cached  ttft 0.51s  1500 out  228.7 tok/s  acc 72%"
    DASH_LAST = "        last      - in      - cached  ttft     -     - out      - tok/s  acc   -"
    BAD_TTFT_LAST = "        last  70.3k in  99.9% cached  ttft     -  1500 out  228.7 tok/s  acc 72%"
    EXPERTS = "Experts    VRAM  90.0%  peer card  10.0%  CPU/RAM   0.0%"
    EXPERTS_DASH = "Experts    VRAM      -  peer card      -  CPU/RAM      -"

    def run_dash(self, engine, slots, requests=None):
        server = DetailBasaltServer(("127.0.0.1", 0), DetailBasaltHandler)
        server.engine = engine
        server.slots = slots
        server.requests = requests or []
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    @staticmethod
    def detail_after(stdout, sid):
        """The line right after the slot's own line."""
        lines = stdout.splitlines()
        i = next(i for i, ln in enumerate(lines) if ln.startswith(f"Slot {sid} "))
        return lines[i + 1]

    @staticmethod
    def experts_lines(stdout):
        return [ln for ln in stdout.splitlines() if ln.startswith("Experts")]

    def test_last_line_under_a_busy_row(self):
        out = self.run_dash({}, [self.BUSY], [self.QWEN])
        self.assertEqual(self.detail_after(out, 0), self.QWEN_LAST)

    def test_last_line_of_a_slot_without_a_record_is_all_dashes(self):
        out = self.run_dash({}, [{"id": 0}])
        d = self.detail_after(out, 0)
        self.assertEqual(d, self.DASH_LAST)   # no request seen yet: a dash in every column
        self.assertEqual(d.rindex("acc "), self.QWEN_LAST.rindex("acc "))   # the columns are fixed

    def test_last_line_indents_and_lengths_ignore_the_gpu_labels(self):
        rows = [{"id": i, "n_ctx": 131072, "is_processing": False, "ctx_used": 0, "card": c}
                for i, c in enumerate([0, 0, 1, 1])]
        pool, plain = self.run_dash({}, rows), self.run_dash({}, [{k: v for k, v in r.items() if k != "card"}
                                                                 for r in rows])
        for stdout in (pool, plain):   # the last-request line sits at its own fixed indent
            for sid in range(4):
                d = self.detail_after(stdout, sid)
                self.assertTrue(d.startswith(" " * 8 + "last  "), d)
                self.assertEqual(len(d), len(self.DASH_LAST))

    def test_experts_line_weights_lookups(self):
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": True, "ctx_used": 0,
                 "hit": {"vram": 0.6, "peer": 0.4, "cpu": 0, "lookups_s": 1000}},
                {"id": 1, "n_ctx": 131072, "is_processing": True, "ctx_used": 0,
                 "hit": {"vram": 1.0, "peer": 0, "cpu": 0, "lookups_s": 3000}}]
        out = self.run_dash({"expert_total": 256}, rows)
        self.assertEqual(self.experts_lines(out), [self.EXPERTS])   # (0.6x1000 + 1.0x3000) / 4000 = 90%

    def test_experts_line_dashes_without_hit_dicts(self):
        rows = [{"id": i, "n_ctx": 131072, "is_processing": True, "ctx_used": 0, "hit": None}
                for i in range(2)]
        out = self.run_dash({"expert_total": 256}, rows)
        self.assertEqual(self.experts_lines(out), [self.EXPERTS_DASH])
        self.assertEqual(len(self.EXPERTS_DASH), len(self.EXPERTS))   # the dash columns line up

    def test_no_experts_line_without_expert_total(self):
        out = self.run_dash(BASALT_ENGINE, [self.BUSY])   # this model has no routed experts
        self.assertEqual(self.experts_lines(out), [])

    def load_mod(self, name):
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, str(SCRIPT))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        return mod

    def test_k_field_is_six_columns_for_every_count(self):
        mod = self.load_mod("llm_stats_k_field")
        for v in (0, 99949, 999949, 999999, 10 ** 9, -5, "x"):   # a tenth would run wide, the dash too
            self.assertEqual(len(mod.k_field(v, 999999.0)), 6, v)
        self.assertEqual(mod.k_field(999999, 999999.0), " 1000k")   # 1000.0k would not fit
        self.assertEqual(mod.k_field("x", 999999.0), "     -")

    def test_last_line_is_one_fixed_width_within_80_columns(self):
        mod = self.load_mod("llm_stats_detail_width")
        widest = {"prompt_tokens": 99949, "reused": 99949, "ttft_s": 99999, "output_tokens": 99999,
                  "decode_tok_s": 9999.9, "drafts_offered": 100, "drafts_accepted": 100}
        absurd = {k: 1e17 for k in widest}   # is_num() still calls these numbers: no column may run wide
        for rec in (widest, absurd, {}, self.QWEN):   # widest, absurd, bare and a real request: one length
            line = mod.slot_last(rec)
            self.assertLessEqual(len(line), 80, line)
            self.assertEqual(len(line), len(mod.slot_last(widest)), f"{rec}:\n{line}")

    def test_last_line_dashes_a_field_that_is_not_a_number(self):
        mod = self.load_mod("llm_stats_detail_nonnumeric")
        plain = mod.slot_last(self.QWEN)
        self.assertIn("ttft 0.51s", plain)
        for bad in ([1], {"a": 1}, True, 2 ** 70, "x" * 20, float("nan")):   # present, not a number
            for key in ("ttft_s", "output_tokens", "decode_tok_s", "prompt_tokens", "reused",
                        "drafts_accepted"):
                line = mod.slot_last({**self.QWEN, key: bad})
                self.assertEqual(len(line), len(plain), f"{key}={bad!r}:\n{line}")   # the width holds
                self.assertNotIn(str(bad)[:6], line, f"{key}={bad!r}:\n{line}")
            self.assertIn("ttft     -", mod.slot_last({**self.QWEN, "ttft_s": [1]}))

    def test_a_record_with_a_non_numeric_ttft_still_renders(self):
        for bad in ([1], {"a": 1}, True, 2 ** 70, "x" * 20):   # run_dash asserts the exit status itself
            out = self.run_dash({}, [self.BUSY], [{**self.QWEN, "ttft_s": bad}])
            self.assertEqual(self.detail_after(out, 0), self.BAD_TTFT_LAST)

    def test_an_idle_slot_holds_the_line_of_its_last_request(self):
        # Basalt resets the slot row when a request ends, but it still lists the finished record
        out = self.run_dash({}, [self.IDLE], [self.QWEN])
        self.assertEqual(self.detail_after(out, 0), self.QWEN_LAST)

    def test_the_line_holds_the_record_after_it_drops_out_of_metrics(self):
        server = DetailBasaltServer(("127.0.0.1", 0), DetailBasaltHandler)
        server.engine, server.slots, server.requests = {}, [self.IDLE], [self.QWEN]
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        mod = self.load_mod("llm_stats_detail_frames")
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                       "--port", str(server.server_address[1])]))
        self.assertIn(self.QWEN_LAST, mod.render().splitlines())
        server.requests = []   # Basalt stops listing the finished request: the line holds
        self.assertIn(self.QWEN_LAST, mod.render().splitlines())

    def test_a_record_is_only_shown_under_its_own_slot(self):
        out = self.run_dash({}, [self.IDLE, dict(self.IDLE, id=1)], [dict(self.QWEN, slot=1)])
        self.assertEqual(self.detail_after(out, 0), self.DASH_LAST)
        self.assertEqual(self.detail_after(out, 1), self.QWEN_LAST)

    def test_every_state_renders_two_lines_with_the_same_columns(self):
        rows = [self.IDLE, self.IDLE,   # idle without and with a record
                {"id": 2, "n_ctx": 131072, "is_processing": True, "state": "prefill", "ctx_used": 31000,
                 "prefill_done": 31000, "prompt_tokens": 70273},
                {"id": 3, "n_ctx": 131072, "is_processing": True, "state": "decoding", "ctx_used": 71072,
                 "tok_s": 231.4, "generated": 812}]
        lines = self.run_dash({}, rows, [dict(self.QWEN, slot=1)]).splitlines()
        slot_ix = [i for i, ln in enumerate(lines) if ln.startswith("Slot ")]
        self.assertEqual(len(slot_ix), 4)   # every slot is a line and its last-request line
        firsts = [lines[i] for i in slot_ix]
        details = [lines[i + 1] for i in slot_ix]
        self.assertEqual(len({len(d) for d in details}), 1, details)   # the same length always
        for ln in firsts:   # the ctx, bar and live columns never move
            self.assertEqual(ln.index("/"), 28, ln)
            self.assertEqual(ln.index("["), 34, ln)
            self.assertEqual(ln.index("]"), 51, ln)
        self.assertEqual([len(ln) for ln in firsts[:2]], [52, 52])   # idle: no live field, rstripped
        self.assertEqual([ln[52:54] for ln in firsts[2:]], ["  ", "  "])   # the live field: column 55
        self.assertEqual([ln[54:58] for ln in firsts[2:]], ["read", " 231"])

    def test_once_output_carries_no_escape_codes(self):
        self.assertNotIn("\033", self.run_dash({}, [self.BUSY], [self.QWEN]))   # run_dash runs --once

    def test_a_line_1_field_that_is_huge_or_not_a_number_holds_the_columns(self):
        row = {"id": 0, "n_ctx": 131072, "is_processing": True, "ctx_used": 71072,
               "state": "decoding", "tok_s": 231.4, "generated": 812,
               "prefill_done": 31000, "prompt_tokens": 70273}
        for state in ("decoding", "prefill"):
            for key in ("tok_s", "generated", "ctx_used", "prefill_done", "prompt_tokens"):
                for bad in (1e17, -5, "x", None):   # huge, negative, a string, missing (run_dash: exit 0)
                    out = self.run_dash({}, [dict(row, state=state, **{key: bad})])
                    for ln in out.splitlines():
                        if not ln.startswith("Slot "):
                            continue
                        self.assertLessEqual(len(ln), 80, f"{state} {key}={bad!r}:\n{out}")
                        self.assertEqual(ln.index("/"), 28, ln)   # the same columns as every other frame
                        self.assertEqual(ln.index("["), 34, ln)
                        self.assertEqual(ln.index("]"), 51, ln)

    def test_a_slot_line_survives_an_unusable_n_ctx(self):
        row = {"id": 0, "n_ctx": 131072, "is_processing": True, "ctx_used": 71072,
               "state": "decoding", "tok_s": 231.4, "generated": 812}
        for bad in ("x", -5, 1e17):   # the "/Nk" label: dashed or clamped, never a crash or a wide line
            out = self.run_dash({}, [dict(row, n_ctx=bad)])   # run_dash asserts the exit status itself
            lines = [ln for ln in out.splitlines() if ln.startswith("Slot ")]
            self.assertTrue(lines, out)
            for ln in lines:
                self.assertLessEqual(len(ln), 80, f"n_ctx={bad!r}:\n{out}")
        self.assertIn("/-", self.run_dash({}, [dict(row, n_ctx="x")]))   # a string or negative: a dash
        self.assertIn("/-", self.run_dash({}, [dict(row, n_ctx=-5)]))
        self.assertIn("/9999k", self.run_dash({}, [dict(row, n_ctx=1e17)]))   # huge: clamped

    def test_a_record_lands_on_the_slot_that_ran_it_not_the_index_it_names(self):
        # in pool mode Basalt names the lowest free index in a record's "slot" unless /slots was read
        # while the request ran: the row's "started" and the record's "time" are what identify the row
        server = DetailBasaltServer(("127.0.0.1", 0), DetailBasaltHandler)
        server.engine = {}
        server.slots = [{"id": 3, "n_ctx": 131072, "is_processing": True, "state": "decoding",
                         "ctx_used": 71072, "started": 1000.0}]
        server.requests = []
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        mod = self.load_mod("llm_stats_detail_owner")
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                       "--port", str(server.server_address[1])]))
        self.assertIn(self.DASH_LAST, mod.render().splitlines())   # running: nothing finished to show
        server.slots = [self.IDLE, dict(self.IDLE, id=3)]   # the request ended: every row idle again
        server.requests = [dict(self.QWEN, time=1000.0)]   # listed as slot 0, but slot 3 ran it
        out = "\n".join(mod.render().splitlines())
        self.assertEqual(self.detail_after(out, 3), self.QWEN_LAST)
        self.assertEqual(self.detail_after(out, 0), self.DASH_LAST)

    def test_a_record_of_an_unseen_start_stays_under_the_slot_it_names(self):
        out = self.run_dash({}, [self.IDLE, dict(self.IDLE, id=3)], [self.QWEN])   # its start never seen
        self.assertEqual(self.detail_after(out, 0), self.QWEN_LAST)
        self.assertEqual(self.detail_after(out, 3), self.DASH_LAST)

    def test_experts_line_ignores_the_stale_hits_of_idle_rows(self):
        rows = [{"id": i, "n_ctx": 131072, "is_processing": False, "ctx_used": 0,
                 "hit": {"vram": 1.0, "peer": 0, "cpu": 0, "lookups_s": 0}} for i in range(2)]
        out = self.run_dash({"expert_total": 256}, rows)
        self.assertEqual(self.experts_lines(out), [self.EXPERTS_DASH])

    def test_experts_line_of_a_busy_row_without_lookups_s_is_its_own_split(self):
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": True, "ctx_used": 0,
                 "hit": {"vram": 0.25, "peer": 0.75, "cpu": 0, "lookups_s": None}},
                {"id": 1, "n_ctx": 131072, "is_processing": False, "ctx_used": 0,
                 "hit": {"vram": 1.0, "peer": 0, "cpu": 0, "lookups_s": 5000}}]
        out = self.run_dash({"expert_total": 256}, rows)
        self.assertEqual(self.experts_lines(out),   # one usable busy row: no weighting, its own split
                         ["Experts    VRAM  25.0%  peer card  75.0%  CPU/RAM   0.0%"])

    def test_experts_line_stays_dashed_after_the_engine_block_clears(self):
        # in-process frames on one target: Basalt clears its engine block while the engine restarts
        server = DetailBasaltServer(("127.0.0.1", 0), DetailBasaltHandler)
        server.engine = {"expert_total": 256}
        server.slots = [{"id": 0, "n_ctx": 131072, "is_processing": True, "ctx_used": 0,
                         "hit": {"vram": 1.0, "peer": 0, "cpu": 0, "lookups_s": 100}}]
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        mod = self.load_mod("llm_stats_experts_frames")
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        self.assertEqual(self.experts_lines(mod.render()),
                         ["Experts    VRAM 100.0%  peer card   0.0%  CPU/RAM   0.0%"])
        server.engine = {}   # the restart: expert_total is gone, but the line stays (dashed)
        self.assertEqual(self.experts_lines(mod.render()), [self.EXPERTS_DASH])

    def test_llamacpp_gets_neither_detail_nor_experts_lines(self):
        server = serve(LlamaCppHandler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("cache ", out.stdout)
        self.assertNotIn("Experts", out.stdout)


class LlmStatsGpuTest(unittest.TestCase):
    """The dashboard's GPU lines on a two-card box: the cards the server on --port actually holds.
    Stub nvidia-smi and ss sit first on PATH; /proc is a fake tree under LLM_STATS_PROC."""
    GPUS_CSV = ("0, 10, 1234, 97887, 60.5, 41\n"
                "1, 99, 89498, 97887, 300.2, 61\n")
    UUIDS_CSV = "0, GPU-AAAA\n1, GPU-BBBB\n"
    CARD1 = "GPU 1  99%  VRAM  87.4/95.6 GiB    300 W  61 C"
    CARD0 = "GPU 0  10%  VRAM   1.2/95.6 GiB     60 W  41 C"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-stats-gpu-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        self.stub.mkdir()
        self.apps = self.stub / "apps.csv"
        self.gpus = self.stub / "gpus.csv"
        self.uuids = self.stub / "uuids.csv"
        self.ssout = self.stub / "ss.out"
        nvidia = self.stub / "nvidia-smi"
        nvidia.write_text(NVIDIA_GPU_STUB.replace("__APPS__", str(self.apps))
                                   .replace("__UUIDS__", str(self.uuids))
                                   .replace("__GPUS__", str(self.gpus)))
        nvidia.chmod(0o755)
        ss = self.stub / "ss"
        ss.write_text(SS_STUB.replace("__SS__", str(self.ssout)))
        ss.chmod(0o755)
        self.gpus.write_text(self.GPUS_CSV)
        self.uuids.write_text(self.UUIDS_CSV)
        self.proc = self.tmp / "proc"

    def fake_proc(self, procs):
        """A fake /proc tree: procs maps pid -> (ppid, session). The comm field holds spaces and parens,
        so the parser has to cut at the last ")" like the real /proc one does."""
        shutil.rmtree(self.proc, ignore_errors=True)
        for pid, (ppid, sid) in procs.items():
            d = self.proc / str(pid)
            d.mkdir(parents=True)
            (d / "stat").write_text(f"{pid} (fake (weird) server) S {ppid} {ppid} {sid} 0 0\n")

    def listen(self, pid):
        self.ssout.write_text(f'LISTEN 0 128 127.0.0.1:9 0.0.0.0:* users:(("llama-server",pid={pid},fd=6))\n')

    def serve(self):
        server = HTTPServer(("127.0.0.1", 0), LlamaCppHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def run_dash(self, port, *args):
        env = {**ENV, "PATH": f"{self.stub}{os.pathsep}{os.environ['PATH']}",
               "LLM_STATS_PROC": str(self.proc)}
        return subprocess.run([sys.executable, str(SCRIPT), "--once", "--host", "127.0.0.1",
                               "--port", str(port), *args], capture_output=True, text=True,
                              timeout=30, env=env)

    def gpu_lines(self, stdout):
        return [ln for ln in stdout.splitlines() if ln.startswith("GPU")]

    def test_server_holding_card_one_shows_only_card_one(self):
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})   # the listener leads the session
        self.apps.write_text("4001, GPU-BBBB\n")
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout), [self.CARD1])
        self.assertNotIn("GPU 0", out.stdout)

    def test_server_holding_both_cards_shows_both(self):
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})
        self.apps.write_text("4001, GPU-BBBB\n4000, GPU-AAAA\n")
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([ln.split()[1] for ln in self.gpu_lines(out.stdout)], ["0", "1"])

    def test_holder_found_through_ppid_when_listener_is_not_the_leader(self):
        # the listener 4200 belongs to session 4000 led by 4100, which holds GPU 0: only the listener's own
        # subtree counts, so the session mate's card stays hidden and the listener's child's card shows
        self.fake_proc({4100: (1, 4000), 4200: (4100, 4000), 4201: (4200, 4000)})
        self.apps.write_text("4100, GPU-AAAA\n4201, GPU-BBBB\n")
        port = self.serve()
        self.listen(4200)
        out = self.run_dash(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout), [self.CARD1])

    def test_no_holding_process_falls_back_to_every_card(self):
        self.fake_proc({4000: (1, 4000)})
        self.apps.write_text("9999, GPU-BBBB\n")   # a compute app that is not this server
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([ln.split()[1] for ln in self.gpu_lines(out.stdout)], ["0", "1"])

    def test_gpus_all_shows_every_card_whatever_the_holder(self):
        self.fake_proc({4000: (1, 4000)})
        self.apps.write_text("4000, GPU-BBBB\n")
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port, "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([ln.split()[1] for ln in self.gpu_lines(out.stdout)], ["0", "1"])

    def test_gpus_list_shows_only_that_card(self):
        self.fake_proc({4000: (1, 4000)})
        self.apps.write_text("4000, GPU-BBBB\n")
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port, "--gpus", "0")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([ln.split()[1] for ln in self.gpu_lines(out.stdout)], ["0"])
        out = self.run_dash(port, "--gpus", "0,1")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([ln.split()[1] for ln in self.gpu_lines(out.stdout)], ["0", "1"])

    def test_nvidia_smi_failure_shows_na(self):
        self.fake_proc({4000: (1, 4000)})
        self.apps.write_text("4000, GPU-BBBB\n")
        self.gpus.unlink()   # the stub exits 1 for the stats query, like a failing nvidia-smi
        port = self.serve()
        self.listen(4000)
        out = self.run_dash(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout), ["GPU n/a"])

    def test_na_power_row_shows_dash_and_keeps_the_other_card(self):
        # a row with "[N/A]" power is parsed on its own: its dash must not hide the card whose row is fine
        self.gpus.write_text("0, 10, 1234, 97887, 60.5, 41\n"
                             "1, 99, 89498, 97887, [N/A], 61\n")
        port = self.serve()
        out = self.run_dash(port, "--gpus", "0")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout), [self.CARD0])   # the healthy card prints as it always did
        out = self.run_dash(port, "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout),
                         [self.CARD0, "GPU 1  99%  VRAM  87.4/95.6 GiB      - W  61 C"])

    def test_only_unusable_rows_shows_na(self):
        # every row skipped: wrong field count, or an index that is not an integer
        self.gpus.write_text("garbage\nbroken, row\nx, 1, 2, 3, 4, 5\n")
        port = self.serve()
        out = self.run_dash(port, "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.gpu_lines(out.stdout), ["GPU n/a"])

    def test_bad_gpus_value_exits_with_an_argparse_error(self):
        port = self.serve()
        out = self.run_dash(port, "--gpus", "x")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("--gpus", out.stderr)


MULTI_NVIDIA_STUB = r"""#!/bin/sh
case "$*" in
  *utilization*) cat "__GPUS__"; exit 0;;
esac
exit 1
"""


class PoolBasaltServer(HTTPServer):
    engine = {}          # the /metrics "engine" block the test sets
    slots = []           # the /slots list the test sets


class PoolBasaltHandler(StubHandler):
    # a Basalt stub whose /metrics engine block and /slots list are set per test
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 131072}}]},
            "/metrics": {"engine": self.server.engine, "live": {},
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        })


class LlmStatsPoolTest(unittest.TestCase):
    """A Basalt --gpu-mode pool server: the header names the mode and its GPUs, and every slot line
    is labelled with the GPU its card sits on. The stub ss, nvidia-smi and fake /proc machinery are
    LlmStatsGpuTest's methods by reference, not by subclassing: its tests must not run a second time."""
    GPUS_CSV = LlmStatsGpuTest.GPUS_CSV
    UUIDS_CSV = LlmStatsGpuTest.UUIDS_CSV
    setUp = LlmStatsGpuTest.setUp
    fake_proc = LlmStatsGpuTest.fake_proc
    listen = LlmStatsGpuTest.listen
    run_dash = LlmStatsGpuTest.run_dash
    POOL = ["basalt", "--serve", "--model", "m", "--gpu", "0,1", "--gpu-mode", "pool"]

    def cmdline(self, pid, argv):
        """Write the pid's cmdline in the fake /proc: argv NUL-joined, as the kernel writes it."""
        (self.proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")

    def serve(self, engine, slots):
        server = PoolBasaltServer(("127.0.0.1", 0), PoolBasaltHandler)
        server.engine = engine
        server.slots = slots
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    @staticmethod
    def rows(cards):
        return [{"id": i, "n_ctx": 131072, "is_processing": False, "ctx_used": 0, "card": c}
                for i, c in enumerate(cards)]

    def pool_run(self, argv, engine_extra, slots):
        """One frame against a pool stub: the fake /proc holds listener 4000, who leads the session whose
        child 4001 is the basalt engine; argv None leaves that child without any readable cmdline."""
        port = self.serve({"version": "0.5.7", "quant": "Q4_K_XL", "kv": "int8", **engine_extra}, slots)
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})
        self.listen(4000)
        self.apps.write_text("4001, GPU-AAAA\n4001, GPU-BBBB\n")
        if argv is not None:
            self.cmdline(4001, argv)
        out = self.run_dash(port, "--engine", "basalt")
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def assert_slot_prefixes(self, stdout, prefixes):
        lines = [ln for ln in stdout.splitlines() if ln.startswith("Slot ")]
        self.assertEqual(len(lines), len(prefixes), stdout)
        for ln, prefix in zip(lines, prefixes):
            self.assertTrue(ln.startswith(prefix), f"{ln!r} does not start with {prefix!r}")

    def test_pool_header_and_slot_labels(self):
        out = self.pool_run(self.POOL, {}, self.rows([0, 0, 1, 1]))
        self.assertIn("gpu-mode pool, GPUs 0,1, Q4_K_XL, kv int8", out.splitlines()[1])
        self.assert_slot_prefixes(out, ["Slot 0 GPU 0  ", "Slot 1 GPU 0  ",
                                        "Slot 2 GPU 1  ", "Slot 3 GPU 1  "])

    def test_pool_labels_follow_the_gpu_order(self):
        # --gpu 1,0: card 0 is physical GPU 1 and card 1 is GPU 0
        argv = ["basalt", "--serve", "--model", "m", "--gpu", "1,0", "--gpu-mode", "pool"]
        out = self.pool_run(argv, {}, self.rows([0, 0, 1, 1]))
        self.assert_slot_prefixes(out, ["Slot 0 GPU 1  ", "Slot 1 GPU 1  ",
                                        "Slot 2 GPU 0  ", "Slot 3 GPU 0  "])

    def test_pool_cards_from_engine_slot_cards(self):
        # /slots rows without a card field: the engine block's slot_cards names every slot's card
        out = self.pool_run(self.POOL, {"slot_cards": "0,0,1,1"},
                            [{"id": i, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}
                             for i in range(4)])
        self.assertIn("gpu-mode pool, GPUs 0,1, Q4_K_XL, kv int8", out.splitlines()[1])
        self.assert_slot_prefixes(out, ["Slot 0 GPU 0  ", "Slot 1 GPU 0  ",
                                        "Slot 2 GPU 1  ", "Slot 3 GPU 1  "])

    def test_one_card_server_stays_unlabelled(self):
        out = self.pool_run(["basalt", "--serve", "--model", "m", "--gpu", "0"], {}, self.rows([0, 0]))
        head = out.splitlines()[1]
        self.assertTrue(head.endswith("kv int8"), head)   # header byte-identical: no gpu-mode, no GPUs
        self.assertNotIn("gpu-mode", out)
        self.assertNotIn("(GPU", out)
        self.assert_slot_prefixes(out, ["Slot 0        ", "Slot 1        "])

    def test_pool_without_cmdline_labels_with_card_numbers(self):
        # no cmdline file to read: the header stays plain, the slots are labelled with their card numbers
        out = self.pool_run(None, {}, self.rows([0, 0, 1, 1]))
        self.assertNotIn("gpu-mode", out.splitlines()[1])
        self.assert_slot_prefixes(out, ["Slot 0 GPU 0  ", "Slot 1 GPU 0  ",
                                        "Slot 2 GPU 1  ", "Slot 3 GPU 1  "])


ONE_MODEL_FRAME = (
    'Basalt @ http://127.0.0.1:{port}   model: basalt-test   ctx: 131072\n'
    '\n'
    '------------------------------------------------------------------------\n'
    'Load       processing: -   queued: -\n'
    'Live       -\n'
    'Prefill    last        - tok/s   avg/req        - tok/s   (0 tok, 0 cached)\n'
    'Generate   last        - tok/s   avg/req        - tok/s   (0 tok)\n'
    'Draft (last req) accepted -/-\n'
    'Slot 0        decode    4.1k/131k [----------------]    88.4 tok/s   512 tok\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 1        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'GPU n/a\n'
    '------------------------------------------------------------------------\n'
    'last = most recent request, avg/req = per request since start. Ctrl+C to exit.\n'
)
NO_MODEL_FRAME = (
    'Basalt @ http://127.0.0.1:{port}   model: basalt-test   ctx: 131072\n'
    '\n'
    '------------------------------------------------------------------------\n'
    'Load       processing: -   queued: -\n'
    'Live       -\n'
    'Prefill    last        - tok/s   avg/req        - tok/s   (0 tok, 0 cached)\n'
    'Generate   last        - tok/s   avg/req        - tok/s   (0 tok)\n'
    'Draft (last req) accepted -/-\n'
    'Slot 0        decode    4.1k/131k [----------------]    88.4 tok/s   512 tok\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 1        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 2        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 3        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 0        prefill   1.0k/131k [----------------]  read   1.0k/  4.1k\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'Slot 1        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft     -     - out      - tok/s  acc   -\n'
    'GPU n/a\n'
    '------------------------------------------------------------------------\n'
    'last = most recent request, avg/req = per request since start. Ctrl+C to exit.\n'
)


class ResidentBasaltServer(HTTPServer):
    slots = []           # the /slots rows the test sets
    engine = {}          # the /metrics engine block the test sets; its "model" names whose records are listed
    requests = []        # the /metrics finished-request records the test sets


class ResidentBasaltHandler(StubHandler):
    # a Basalt stub whose /slots rows tag the resident that owns each and the cards it sits on, the way a
    # router started with co-resident answers: every loaded model's rows, and row ids that repeat across them
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": "basalt-test", "meta": {"n_ctx": 131072}}]},
            "/metrics": {"engine": self.server.engine, "live": {}, "requests": self.server.requests,
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        })


class LlmStatsResidentTest(unittest.TestCase):
    """A Basalt router with co-resident loads several models at once, so its /slots tags every row with the
    "resident" that owns it: the slot section is then drawn once per resident, each under a short sub-header
    of its own, and the header names every resident. One resident, or rows tagged with none (an older
    Basalt, co-resident off), keeps today's single section byte for byte."""
    QWEN = "qwen4-35b-a3b"
    DEEPSEEK = "deepseek-v4.1-flash"
    QWEN_HDR = "qwen4-35b-a3b  card 0  processing 1/4"
    DEEPSEEK_HDR = "deepseek-v4.1-flash  card 1  processing 1/2"
    DASH_DETAIL = "        last      - in      - cached  ttft     -     - out      - tok/s  acc   -"

    @staticmethod
    def row(sid, resident, cards, busy=False, **extra):
        r = {"id": sid, "resident": resident, "cards": cards, "n_ctx": 131072, "is_processing": busy,
             "ctx_used": 0}
        r.update(extra)
        return r

    @staticmethod
    def resident_rows():
        """Two co-resident models: qwen on card 0 with one slot decoding, deepseek on card 1 with one slot
        reading its prompt. Both count their slots from 0, so the row ids repeat across the two residents."""
        return [LlmStatsResidentTest.row(0, LlmStatsResidentTest.QWEN, [0], True, state="decoding",
                                         ctx_used=4096, generated=512, tok_s=88.4, max_tokens=2048),
                *[LlmStatsResidentTest.row(i, LlmStatsResidentTest.QWEN, [0]) for i in (1, 2, 3)],
                LlmStatsResidentTest.row(0, LlmStatsResidentTest.DEEPSEEK, [1], True, state="prefill",
                                         ctx_used=1024, prefill_done=1024, prompt_tokens=4096, generated=0),
                LlmStatsResidentTest.row(1, LlmStatsResidentTest.DEEPSEEK, [1])]

    @staticmethod
    def one_model_rows():
        """One model's rows, tagged and carded like a co-resident router's: still a single section."""
        return [LlmStatsResidentTest.row(0, LlmStatsResidentTest.QWEN, [0], True, state="decoding",
                                         ctx_used=4096, generated=512, tok_s=88.4, max_tokens=2048),
                LlmStatsResidentTest.row(1, LlmStatsResidentTest.QWEN, [0])]

    def run_dash(self, slots):
        server = ResidentBasaltServer(("127.0.0.1", 0), ResidentBasaltHandler)
        server.slots = slots
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        return server.server_address[1], out.stdout

    def load_mod(self, name):
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, str(SCRIPT))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        return mod

    def load_mod_at(self, name, slots, engine=None, records=None):
        """The module in-process against a resident stub serving these /slots rows, this /metrics engine
        block and these finished records. The stub stays reachable, so a test can change it between frames
        and render again."""
        server = ResidentBasaltServer(("127.0.0.1", 0), ResidentBasaltHandler)
        server.slots = slots
        server.engine = engine if engine is not None else {}
        server.requests = records if records is not None else []
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        mod = self.load_mod(name)
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        return mod, server

    def test_two_models_each_get_their_own_section(self):
        _, out = self.run_dash(self.resident_rows())
        lines = out.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        q, d = lines.index(self.QWEN_HDR), lines.index(self.DEEPSEEK_HDR)
        self.assertLess(q, d, out)   # the residents come in the order /slots names them
        qwen, deep = lines[q + 1:d], lines[d + 1:lines.index("-" * 72, d)]
        self.assertEqual(len([ln for ln in qwen if ln.startswith("Slot ")]), 4, out)
        self.assertEqual(len([ln for ln in deep if ln.startswith("Slot ")]), 2, out)
        self.assertIn("decode", next(ln for ln in qwen if ln.startswith("Slot 0 ")), out)
        self.assertIn("88.4 tok/s", out)
        self.assertIn("prefill", next(ln for ln in deep if ln.startswith("Slot 0 ")), out)
        self.assertIn("read", next(ln for ln in deep if ln.startswith("Slot 0 ")), out)

    def test_header_names_every_resident_model(self):
        port, out = self.run_dash(self.resident_rows())
        # deepseek does not fit beside qwen in the header's room: it is counted, not cut mid-name
        self.assertEqual(out.splitlines()[0],
                         f"Basalt @ http://127.0.0.1:{port}   model: {self.QWEN} +1   ctx: 131072")

    def test_one_named_model_keeps_today_s_frame(self):
        port, out = self.run_dash(self.one_model_rows())
        self.assertEqual(out, ONE_MODEL_FRAME.replace("{port}", str(port)))

    def test_rows_that_name_no_model_keep_today_s_frame(self):
        # older Basalt's rows: "model" is the request running in the slot (null when idle) and there is no
        # "resident" tag: grouping must not read "model", or today's single section would split
        rows = []
        for r in self.resident_rows():
            old = {k: v for k, v in r.items() if k != "resident"}
            old["model"] = r["resident"] if r["is_processing"] else None
            rows.append(old)
        port, out = self.run_dash(rows)   # the cards stay: tagging no resident is what keeps one section
        self.assertEqual(out, NO_MODEL_FRAME.replace("{port}", str(port)))

    def test_model_groups_splits_the_rows_by_resident(self):
        mod = self.load_mod("llm_stats_resident_groups")
        rows = [{"id": 0, "resident": "a"}, {"id": 0, "resident": "b"}, {"id": 1, "resident": "a"}, {},
                {"id": 2, "resident": ""}]
        self.assertEqual(mod.model_groups(rows), [("a", [rows[0], rows[2]]), ("b", [rows[1]]),
                                                  (None, [rows[3], rows[4]])])
        self.assertEqual(mod.model_groups([{"id": 0}]), [(None, [{"id": 0}])])   # an older Basalt: one group
        self.assertEqual(mod.model_groups(None), [])
        mixed = [None, {"id": 0, "resident": "a"}]   # a row that is not a dict names no resident, stays a row
        self.assertEqual(mod.model_groups(mixed), [(None, [mixed[0]]), ("a", [mixed[1]])])
        # the row's "model" field is the request running in it, not its owner: it never groups
        running = [{"id": 0, "resident": "a", "model": "b"}, {"id": 1, "model": "a"}]
        self.assertEqual(mod.model_groups(running), [("a", [running[0]]), (None, [running[1]])])

    def test_model_header_names_the_cards_and_the_busy_slots(self):
        mod = self.load_mod("llm_stats_resident_header")
        rows = [{"cards": [0], "is_processing": True}, {"cards": [0]}, {"cards": [1]}]
        self.assertEqual(mod.model_header(self.QWEN, rows), f"{self.QWEN}  pool 0,1  processing 1/3")
        self.assertEqual(mod.model_header(self.QWEN, [{"is_processing": True}]),
                         f"{self.QWEN}  processing 1/1")   # no cards named: no cards column
        wide = mod.model_header("m" * 70, [{"cards": list(range(20)), "is_processing": True}])
        self.assertLessEqual(len(wide), 80)   # the name keeps 8 columns, the counts keep theirs, the cards cut
        self.assertTrue(wide.startswith("mmmmmmm~"), wide)
        self.assertTrue(wide.endswith("processing 1/1"), wide)
        self.assertIn("split 0,", wide, wide)   # the first cards stay, the rest counts as "+2"
        self.assertIn("+2", wide, wide)

    def test_model_header_cuts_a_long_cards_list(self):
        # 40 cards do not fit beside the name: the cards part cuts to first cards and "+N", the counts stay
        mod = self.load_mod("llm_stats_resident_cards40")
        head = mod.model_header(self.QWEN, [{"cards": list(range(40)), "is_processing": True}])
        self.assertLessEqual(len(head), 80)
        self.assertIn("processing 1/1", head)
        self.assertTrue(head.endswith("processing 1/1"), head)   # the counts always show
        self.assertTrue(head.startswith(self.QWEN[:7] + "~"), head)   # the name keeps 8 columns, cut
        self.assertIn("+22", head, head)   # the 22 cards that did not fit stay counted

    def test_unusable_cards_value_never_crashes_a_frame(self):
        # a "cards" that is not a list of ints is unknown: no crash, no cards part, sane sub-headers
        mod = self.load_mod("llm_stats_resident_badcards")
        for bad in (True, 5, "0,1", [0, "x"], [], None):
            self.assertEqual(mod.model_header(self.QWEN, [{"cards": bad, "is_processing": True}]),
                             f"{self.QWEN}  processing 1/1", repr(bad))
        rows = [LlmStatsResidentTest.row(0, self.QWEN, True, True, state="decoding"),
                LlmStatsResidentTest.row(1, self.QWEN, 5),
                LlmStatsResidentTest.row(0, self.DEEPSEEK, "0,1"),
                LlmStatsResidentTest.row(1, self.DEEPSEEK, [0, "x"])]
        _, out = self.run_dash(rows)
        lines = out.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        self.assertIn("qwen4-35b-a3b  processing 1/2", lines)
        self.assertIn("deepseek-v4.1-flash  processing 0/2", lines)

    def test_join_names_shortens_a_long_model_list(self):
        mod = self.load_mod("llm_stats_resident_names")
        names = [self.QWEN, self.DEEPSEEK, "mistral-large-2"]
        self.assertEqual(mod.join_names(names, 60), " + ".join(names))
        self.assertEqual(mod.join_names(names, 30), f"{self.QWEN} +2")
        self.assertEqual(mod.join_names(names, 16), f"{self.QWEN} +2")
        self.assertEqual(mod.join_names(["a-long-name"], 5), "a-lo~")   # one name too long: cut, not dropped
        self.assertEqual(mod.join_names([], 20), "")

    def test_join_names_keeps_the_count_when_the_first_name_gives_way(self):
        # the first name fits the room, but the count beside it does not: the name is cut to keep "+N"
        mod = self.load_mod("llm_stats_resident_count")
        out = mod.join_names(["a" * 24, "b"], 25)
        self.assertTrue(out.endswith(" +1"), out)
        self.assertLessEqual(len(out), 25)

    def test_finished_records_stay_with_their_own_resident(self):
        """Basalt's /metrics lists one model's finished requests and its records carry no model: with two
        residents whose row ids repeat, only the resident the /metrics names may show them; the other
        resident's same-id slot keeps the all-dash line. The record then drops out of /metrics: the row
        that held it still shows it, the other row stays all-dash."""
        rec = {"slot": 0, "time": 900.0, "ttft_s": 0.25, "duration_s": 2.0, "output_tokens": 512}
        mod, server = self.load_mod_at("llm_stats_resident_records", self.resident_rows(),
                                       {"model": self.DEEPSEEK}, [rec])
        for frame in (1, 2):
            if frame == 2:
                server.requests = []   # the record drops out of /metrics: the holding row still shows it
            lines = mod.render().splitlines()
            out = "\n".join(lines)
            for ln in lines:
                self.assertLessEqual(len(ln), 80, ln)
            q, d = lines.index(self.QWEN_HDR), lines.index(self.DEEPSEEK_HDR)
            self.assertTrue(lines[d + 1].startswith("Slot 0 "), out)
            self.assertTrue(lines[q + 1].startswith("Slot 0 "), out)
            self.assertIn("512 out", lines[d + 2], out)   # deepseek's slot 0 shows it, listed or held
            self.assertEqual(lines[q + 2], self.DASH_DETAIL, out)   # qwen's slot 0 never shows it

    def test_replica_records_stay_on_the_first_listed_replica(self):
        """A pooled model's replicas share the resident and number their rows from 0 each, and /metrics
        reports the first-listed replica: a record matched by its slot number shows on that replica's row
        only, never on another replica's same-id row."""
        rows = [{"id": 0, "resident": self.QWEN, "cards": [0], "n_ctx": 131072, "is_processing": False,
                 "ctx_used": 0},
                {"id": 0, "resident": self.QWEN, "cards": [1], "n_ctx": 131072, "is_processing": False,
                 "ctx_used": 0}]
        rec = {"slot": 0, "time": 900.0, "ttft_s": 0.25, "duration_s": 2.0, "output_tokens": 512}
        mod, _ = self.load_mod_at("llm_stats_resident_replica", rows, {"model": self.QWEN}, [rec])
        lines = mod.render().splitlines()
        out = "\n".join(lines)
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        slots0 = [i for i, ln in enumerate(lines) if ln.startswith("Slot 0 ")]
        self.assertEqual(len(slots0), 2, out)   # both replicas list a Slot 0
        self.assertIn("512 out", lines[slots0[0] + 1], out)   # the first-listed replica (cards [0]) shows it
        self.assertEqual(lines[slots0[1] + 1], self.DASH_DETAIL, out)   # the cards [1] replica stays blank

    def test_start_time_match_names_the_exact_replica(self):
        """A record whose start time was seen on a busy row belongs to that exact row even when it is not
        the first-listed replica: Basalt's own "slot" field only names the lowest free index."""
        rows = [{"id": 0, "resident": self.QWEN, "cards": [0], "n_ctx": 131072, "is_processing": False,
                 "ctx_used": 0},
                {"id": 0, "resident": self.QWEN, "cards": [1], "n_ctx": 131072, "is_processing": True,
                 "state": "decoding", "started": 1234.5, "generated": 100, "ctx_used": 512}]
        rec = {"slot": 9, "time": 1234.5, "ttft_s": 0.25, "duration_s": 2.0, "output_tokens": 77}
        mod, _ = self.load_mod_at("llm_stats_resident_started", rows, {"model": self.QWEN}, [rec])
        lines = mod.render().splitlines()
        out = "\n".join(lines)
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        slots0 = [i for i, ln in enumerate(lines) if ln.startswith("Slot 0 ")]
        self.assertEqual(len(slots0), 2, out)
        self.assertEqual(lines[slots0[0] + 1], self.DASH_DETAIL, out)   # the idle replica never shows it
        self.assertIn("77 out", lines[slots0[1] + 1], out)   # the row whose "started" the record carries

    def test_null_card_replicas_share_one_record(self):
        """Replicas whose "cards" is null or unusable share the row key (resident, None, id): a record
        matched by its slot number shows on the FIRST row of that key only, the later rows stay all-dash."""
        rows = [{"id": 0, "resident": self.QWEN, "cards": None, "n_ctx": 131072, "is_processing": False,
                 "ctx_used": 0},
                {"id": 0, "resident": self.QWEN, "cards": None, "n_ctx": 131072, "is_processing": False,
                 "ctx_used": 0}]
        rec = {"slot": 0, "time": 900.0, "ttft_s": 0.25, "duration_s": 2.0, "output_tokens": 512}
        mod, _ = self.load_mod_at("llm_stats_resident_nullcards", rows, {"model": self.QWEN}, [rec])
        lines = mod.render().splitlines()
        out = "\n".join(lines)
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        slots0 = [i for i, ln in enumerate(lines) if ln.startswith("Slot 0 ")]
        self.assertEqual(len(slots0), 2, out)
        self.assertIn("512 out", lines[slots0[0] + 1], out)   # the first row of the key takes the record
        self.assertEqual(lines[slots0[1] + 1], self.DASH_DETAIL, out)   # the later row stays blank

    def test_long_base_still_names_the_first_resident(self):
        """A long BASE can leave the header no room for names: the old header always printed the model, so
        the first resident's name still prints, cut only by the frame's final 80-column cut."""
        server = ResidentBasaltServer(("127.0.0.1", 0), ResidentBasaltHandler)
        server.slots = self.resident_rows()
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        mod = self.load_mod("llm_stats_resident_long_base")
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        stub_base = mod.BASE
        long_base = "http://" + "h" * 43 + ":80"   # 53 columns: the header's room for names is <= 0
        real_get = mod.get

        def fetch(path, as_json=True, timeout=2):   # the stub stays the server behind the long BASE
            mod.BASE = stub_base
            try:
                return real_get(path, as_json=as_json, timeout=timeout)
            finally:
                mod.BASE = long_base

        mod.get = fetch
        mod.BASE = long_base
        head = mod.render().splitlines()[0]
        self.assertLessEqual(len(head), 80)
        head_pre = f"Basalt @ {long_base}   model: "
        self.assertTrue(head.startswith(head_pre), head)
        shown = head[len(head_pre):]   # the name, as the frame's final cut left it
        self.assertTrue(shown == self.QWEN or (shown.endswith("~") and self.QWEN.startswith(shown[:-1])),
                        head)


class LlmStatsResidentGpuTest(unittest.TestCase):
    """A co-resident row's GPU label: the header model's --gpu list maps the header model's own card
    numbers, but a row that names its cards is labelled with those cards -- another resident's rows do not
    sit on the header model's GPUs. The stub ss and fake /proc machinery are LlmStatsGpuTest's methods by
    reference, not by subclassing: its tests must not run a second time."""
    GPUS_CSV = LlmStatsGpuTest.GPUS_CSV
    UUIDS_CSV = LlmStatsGpuTest.UUIDS_CSV
    setUp = LlmStatsGpuTest.setUp
    fake_proc = LlmStatsGpuTest.fake_proc
    listen = LlmStatsGpuTest.listen
    run_dash = LlmStatsGpuTest.run_dash

    def cmdline(self, pid, argv):
        """Write the pid's cmdline in the fake /proc: argv NUL-joined, as the kernel writes it."""
        (self.proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")

    def test_row_cards_label_the_slot_beside_the_header_gpu_list(self):
        # the header model runs --gpu 0,1: its own rows keep today's mapping, but a deepseek row that names
        # its cards is labelled with them, not with an index into the header model's --gpu list
        rows = [{"id": 0, "resident": "qwen4-35b-a3b", "cards": [0], "card": 0, "n_ctx": 131072,
                 "is_processing": True, "state": "decoding", "ctx_used": 4096, "generated": 512,
                 "tok_s": 88.4},
                {"id": 1, "resident": "qwen4-35b-a3b", "cards": [1], "card": 1, "n_ctx": 131072,
                 "is_processing": False, "ctx_used": 0},
                {"id": 0, "resident": "deepseek-v4.1-flash", "cards": [2], "n_ctx": 131072,
                 "is_processing": False, "ctx_used": 0},
                {"id": 1, "resident": "deepseek-v4.1-flash", "cards": [2], "n_ctx": 131072,
                 "is_processing": False, "ctx_used": 0}]
        server = ResidentBasaltServer(("127.0.0.1", 0), ResidentBasaltHandler)
        server.slots = rows
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})   # the listener leads the engine 4001
        self.listen(4000)
        self.cmdline(4001, ["basalt", "--serve", "--model", "basalt-test", "--gpu", "0,1",
                            "--gpu-mode", "pool"])
        out = self.run_dash(server.server_address[1], "--engine", "basalt")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        d = next(i for i, ln in enumerate(lines) if ln.startswith("deepseek-v4.1-flash"))
        self.assertTrue(lines[d + 1].startswith("Slot 0 GPU 2  "), out.stdout)

    def test_untagged_rows_keep_the_header_gpu_mapping(self):
        # rows naming no resident keep HEAD's output byte for byte: their cards never label the slot, even
        # when the row carries one -- the header model's --gpu list maps their card numbers, as it always did
        rows = [{"id": 0, "card": 0, "cards": [0], "n_ctx": 131072, "is_processing": False, "ctx_used": 0},
                {"id": 1, "card": 1, "cards": [1], "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server = ResidentBasaltServer(("127.0.0.1", 0), ResidentBasaltHandler)
        server.slots = rows
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})   # the listener leads the engine 4001
        self.listen(4000)
        self.cmdline(4001, ["basalt", "--serve", "--model", "basalt-test", "--gpu", "2,3",
                            "--gpu-mode", "pool"])
        out = self.run_dash(server.server_address[1], "--engine", "basalt")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        slots = [ln for ln in lines if ln.startswith("Slot ")]
        self.assertEqual(len(slots), 2, out.stdout)
        self.assertTrue(slots[0].startswith("Slot 0 GPU 2  "), out.stdout)
        self.assertTrue(slots[1].startswith("Slot 1 GPU 3  "), out.stdout)


class CardsBasaltServer(PoolBasaltServer):
    cards = None           # the /v1/cards body the test sets; None leaves the path a 404
    cards_hits = 0         # how many times the script asked for /v1/cards


class CardsBasaltHandler(PoolBasaltHandler):
    # the pool stub plus a /v1/cards naming each card's residents and holder, when the test sets one
    def do_GET(self):
        if self.path == "/v1/cards":
            self.server.cards_hits += 1
            if self.server.cards is not None:
                self.respond({"/v1/cards": self.server.cards})
                return
        super().do_GET()


class LlmStatsCardsTest(unittest.TestCase):
    """A Basalt router's /v1/cards: which model lives on which card and which card a GPU job holds. The
    co-resident sub-headers name a resident's mode and cards, the single-model header names the shown
    model's cards, and every GPU line says what sits on it. The stub ss, nvidia-smi and fake /proc
    machinery are LlmStatsGpuTest's methods by reference, not by subclassing: its tests must not run a
    second time."""
    GPUS_CSV = LlmStatsGpuTest.GPUS_CSV
    UUIDS_CSV = LlmStatsGpuTest.UUIDS_CSV
    setUp = LlmStatsGpuTest.setUp
    fake_proc = LlmStatsGpuTest.fake_proc
    listen = LlmStatsGpuTest.listen
    run_dash = LlmStatsGpuTest.run_dash
    CARD0 = LlmStatsGpuTest.CARD0
    CARD1 = LlmStatsGpuTest.CARD1
    QWEN = "qwen4-35b-a3b"
    DEEPSEEK = "deepseek-v4.1-flash"

    def serve(self, slots, cards=None):
        server = CardsBasaltServer(("127.0.0.1", 0), CardsBasaltHandler)
        server.slots = slots
        server.engine = {}
        server.cards = cards
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    @staticmethod
    def row(sid, resident, cards, busy=False, **extra):
        r = {"id": sid, "resident": resident, "cards": cards, "n_ctx": 131072,
             "is_processing": busy, "ctx_used": 0}
        r.update(extra)
        return r

    def test_subheaders_name_the_mode_and_the_cards(self):
        # qwen sits on one card ("card 0"), deepseek is split over two and its rows name the mode
        rows = [self.row(0, self.QWEN, [0], True, state="decoding", ctx_used=4096,
                         generated=512, tok_s=88.4, max_tokens=2048),
                self.row(1, self.QWEN, [0]),
                self.row(0, self.DEEPSEEK, [0, 1], True, state="decoding", ctx_used=1024,
                         generated=256, tok_s=40.0, max_tokens=1024, gpu_mode="split"),
                self.row(1, self.DEEPSEEK, [0, 1], True, state="decoding", ctx_used=1024,
                         generated=128, tok_s=30.0, max_tokens=1024, gpu_mode="split"),
                self.row(2, self.DEEPSEEK, [0, 1], gpu_mode="split"),
                self.row(3, self.DEEPSEEK, [0, 1], gpu_mode="split")]
        cards = {"cards": [{"card": 0, "free_mib": 39826, "reserved_by": None,
                            "residents": [self.QWEN]},
                           {"card": 1, "free_mib": 4344, "reserved_by": None,
                            "residents": [self.DEEPSEEK]}]}
        server = self.serve(rows, cards=cards)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        self.assertIn(f"{self.QWEN}  card 0  processing 1/2", lines)
        self.assertIn(f"{self.DEEPSEEK}  split 0,1  processing 2/4", lines)

    def test_single_gpu_mode_renders_as_the_card_form(self):
        # Basalt names a one-card model's mode "single": it renders as "card N", the word never prints
        rows = [self.row(0, self.QWEN, [1], True, state="decoding", ctx_used=4096,
                         generated=512, tok_s=88.4, max_tokens=2048, gpu_mode="single"),
                self.row(1, self.QWEN, [1], gpu_mode="single"),
                self.row(0, self.DEEPSEEK, [0])]
        server = self.serve(rows)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        self.assertIn(f"{self.QWEN}  card 1  processing 1/2", lines)
        self.assertNotIn("single", out.stdout)

    def test_pool_is_derived_from_two_cards_lists(self):
        # one resident's two rows sit on different cards: a pool over their union, not a plain list
        rows = [self.row(0, self.QWEN, [0]),
                self.row(1, self.QWEN, [1]),
                self.row(0, self.DEEPSEEK, [0])]
        server = self.serve(rows)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        self.assertIn(f"{self.QWEN}  pool 0,1  processing 0/2", lines)
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)

    def test_gpu_lines_name_the_residents_and_the_holder(self):
        cards = {"cards": [{"card": 0, "free_mib": 39826, "reserved_by": None,
                            "residents": [self.QWEN]},
                           {"card": 1, "free_mib": 4344, "reserved_by": "film-clean",
                            "residents": ["hold:film-clean"]}]}
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server = self.serve(rows, cards=cards)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        gpu = [ln for ln in out.stdout.splitlines() if ln.startswith("GPU")]
        self.assertEqual(gpu, [f"{self.CARD0}  {self.QWEN}", f"{self.CARD1}  held film-clean"])

    def test_head_extra_names_the_shown_models_card(self):
        # a single model on card 1 and no --gpu-mode: the second header line names its card
        cards = {"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                            "residents": ["other-model"]},
                           {"card": 1, "free_mib": 200, "reserved_by": None,
                            "residents": ["basalt-test"]}]}
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server = self.serve(rows, cards=cards)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("card 1", out.stdout.splitlines()[1])

    def test_cards_404_keeps_today_s_gpu_lines_and_header(self):
        # an older Basalt answers 404 for /v1/cards: the script still asks, then falls back to HEAD's lines
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0},
                {"id": 1, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server = self.serve(rows, cards=None)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertGreaterEqual(server.cards_hits, 1)   # the script asked for /v1/cards ...
        lines = out.stdout.splitlines()
        gpu = [ln for ln in lines if ln.startswith("GPU")]
        self.assertEqual(gpu, [self.CARD0, self.CARD1])   # ... and fell back to HEAD's plain lines
        self.assertEqual(lines[0], f"Basalt @ http://127.0.0.1:{server.server_address[1]}   "
                                   f"model: basalt-test   ctx: 131072")
        self.assertNotIn("card", lines[1])
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)

    def test_long_names_stay_within_80_columns(self):
        long_res = "qwen4-35b-a3b-with-a-resident-name-so-long-it-will-not-fit"
        long_holder = "film-clean-production-hold-job-with-an-extremely-long-name"
        cards = {"cards": [{"card": 0, "free_mib": 1, "reserved_by": None, "residents": [long_res]},
                           {"card": 1, "free_mib": 1, "reserved_by": long_holder, "residents": []}]}
        rows = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server = self.serve(rows, cards=cards)
        out = self.run_dash(server.server_address[1], "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        for ln in lines:
            self.assertLessEqual(len(ln), 80, ln)
        gpu = [ln for ln in lines if ln.startswith("GPU")]
        self.assertTrue(gpu[0].endswith("~"), gpu[0])   # the long resident name is cut
        self.assertTrue(gpu[1].endswith("~"), gpu[1])   # the long holder name is cut


class LlmStatsCardsAutoGpuTest(unittest.TestCase):
    """gpu_indices() on a Basalt router in auto mode: the cards this frame's cards_map names join the
    cards the server's processes hold, so a held or empty card shows too. "all" and an explicit --gpus
    list keep their meaning whatever cards_map says."""
    CARDS = {0: {"reserved_by": None, "residents": ["model-a"]},
             1: {"reserved_by": "job", "residents": []}}   # card 0 holds a resident, card 1 a GPU job

    def load_mod(self, name, gpus="auto"):
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, str(SCRIPT))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                        "--port", "8123", "--gpus", gpus]))
        mod.server_gpus = lambda port: [0]   # the cards the server's own processes hold
        return mod

    def test_auto_shows_every_card_the_cards_map_names(self):
        # card 1 is reserved and holds no server process of its own, yet the router names it: it shows
        mod = self.load_mod("llm_stats_auto_cards_union")
        self.assertEqual(mod.gpu_indices(self.CARDS), [0, 1])

    def test_auto_without_a_cards_map_keeps_today_s_cards(self):
        # no /v1/cards (an older Basalt, a failed read, another engine): the held cards alone
        mod = self.load_mod("llm_stats_auto_cards_plain")
        self.assertEqual(mod.gpu_indices(None), [0])

    def test_all_and_an_explicit_list_ignore_the_cards_map(self):
        for gpus, want in (("all", None), ("1", [1])):
            mod = self.load_mod(f"llm_stats_auto_{gpus}", gpus)
            self.assertEqual(mod.gpu_indices(self.CARDS), want, gpus)


class LoadedCardsServer(HTTPServer):
    models = None          # the /v1/models body the test sets
    cards = None           # the /v1/cards body the test sets; None leaves the path a 404
    props = None           # the /props body the test sets; None leaves the path a 404
    slots = []             # the /slots list the test sets


class LoadedCardsHandler(StubHandler):
    # a Basalt router stub: /v1/models, /v1/cards, /props and /slots all set per test
    def do_GET(self):
        routes = {
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": self.server.models,
            "/metrics": {"engine": {}, "live": {},
                         "totals": {"requests": 0, "prompt": 0, "reused": 0, "written": 0,
                                    "prompt_ms": 0.0, "decode_ms": 0.0}},
            "/slots": self.server.slots,
        }
        if self.server.cards is not None:
            routes["/v1/cards"] = self.server.cards
        if self.server.props is not None:
            routes["/props"] = self.server.props
        self.respond(routes)


class LlmStatsCardsHeaderTest(unittest.TestCase):
    """The header must name a model the router actually holds: /v1/models' first entry is the router's
    default, not necessarily a resident (live: only qwen3.8-flash-next-vision was resident, yet the
    header named the default with its ctx). With /v1/cards, the single view shows the first resident
    and its own ctx, and the multi-resident view puts the model the header's ctx and engine facts
    belong to first among the names."""
    QWEN = "qwen4-35b-a3b"
    QWEN38 = "qwen3.8-flash-next-vision"
    DEEPSEEK = "deepseek-v4.1-flash"
    MINI = "mini-7b"     # short enough that both of a two-resident header's names fit beside the ctx
    NANO = "nano-3b"

    def header(self, models, cards=None, props=None, slots=None):
        server = LoadedCardsServer(("127.0.0.1", 0), LoadedCardsHandler)
        server.models, server.cards, server.props = models, cards, props
        server.slots = slots or []
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = run_stats(server.server_address[1])
        self.assertEqual(out.returncode, 0, out.stderr)
        return server.server_address[1], out.stdout.splitlines()[0]

    def test_single_view_names_a_resident_not_the_default(self):
        # live: only qwen3.8-flash-next-vision was resident, yet the header named /v1/models' first
        # entry, the router's default, with the default's ctx
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.QWEN38, "meta": {"n_ctx": 262144}}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.QWEN38]}]})
        self.assertEqual(head.split("   ")[1:],
                         [f"model: {self.QWEN38}", "ctx: 262144"])   # the resident's own ctx

    def test_multi_view_starts_the_names_with_the_shown_model(self):
        # live: the header showed qwen4-35b-a3b +1 with qwen3.8's ctx and engine facts: the model the
        # header's ctx belongs to comes first when it is among the residents
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                      {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.QWEN]},
                             {"card": 1, "free_mib": 100, "reserved_by": None,
                              "residents": [self.DEEPSEEK]}]},
            props={"model_alias": self.DEEPSEEK},
            slots=[{"id": 0, "resident": self.QWEN, "cards": [0], "n_ctx": 131072,
                    "is_processing": False, "ctx_used": 0},
                   {"id": 0, "resident": self.DEEPSEEK, "cards": [1], "n_ctx": 262144,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head, f"Basalt @ http://127.0.0.1:{port}   "
                               f"model: {self.DEEPSEEK} +1   ctx: 262144")

    def test_multi_view_orders_the_names_without_a_cards_map(self):
        # /v1/cards 404 (an older Basalt, a failed read): the header still puts the model whose ctx it
        # prints first among the names, exactly as it does when /v1/cards answers
        port, head = self.header(
            {"data": [{"id": self.MINI, "meta": {"n_ctx": 262144}}]},
            slots=[{"id": 0, "resident": self.NANO, "cards": [1], "n_ctx": 131072,
                    "is_processing": False, "ctx_used": 0},
                   {"id": 0, "resident": self.MINI, "cards": [0], "n_ctx": 262144,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head, f"Basalt @ http://127.0.0.1:{port}   "
                               f"model: {self.MINI} + {self.NANO}   ctx: 262144")

    def test_the_multi_view_ctx_is_the_labelled_models_own_not_the_first_rows(self):
        # the /v1/models entries name no ctx and the first slot row belongs to the other resident: the
        # header's ctx is the labelled model's own row's, never slots[0]'s (review finding 3: the old
        # header fell back to slots[0], B's row, and printed "mod-a + mod-b   ctx: 2000")
        port, head = self.header(
            {"data": [{"id": self.MINI}, {"id": self.NANO}]},
            slots=[{"id": 0, "resident": self.NANO, "cards": [1], "n_ctx": 2000,
                    "is_processing": False, "ctx_used": 0},
                   {"id": 0, "resident": self.MINI, "cards": [0], "n_ctx": 4096,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head, f"Basalt @ http://127.0.0.1:{port}   "
                               f"model: {self.MINI} + {self.NANO}   ctx: 4096")

    def test_without_a_cards_map_the_header_keeps_the_default_model(self):
        # no /v1/cards (an older Basalt, a failed read): nothing to correct the header with, so it
        # names what server_info picked, the router's default, as it always did
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.QWEN38, "meta": {"n_ctx": 262144}}]})
        self.assertEqual(head.split("   ")[1:], [f"model: {self.QWEN}", "ctx: 524288"])

    def test_single_view_names_the_resident_the_slot_rows_belong_to(self):
        # the default is not loaded and the cards name two residents, but the only slot rows are
        # deepseek's: the header names deepseek with its ctx, not the card order's first resident
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.QWEN38, "meta": {"n_ctx": 131072}},
                      {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.QWEN38]},
                             {"card": 1, "free_mib": 100, "reserved_by": None,
                              "residents": [self.DEEPSEEK]}]},
            slots=[{"id": 0, "resident": self.DEEPSEEK, "cards": [1], "n_ctx": 262144,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head.split("   ")[1:],
                         [f"model: {self.DEEPSEEK}", "ctx: 262144"])

    def test_multi_view_takes_the_ctx_of_the_first_named_resident(self):
        # the default is not loaded: the header's ctx (and the engine facts gpu_flags looks up for it)
        # follow the first named resident, not the default's
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}},
                      {"id": self.QWEN38, "meta": {"n_ctx": 131072}}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.QWEN38]},
                             {"card": 1, "free_mib": 100, "reserved_by": None,
                              "residents": [self.DEEPSEEK]}]},
            slots=[{"id": 0, "resident": self.DEEPSEEK, "cards": [1], "n_ctx": 262144,
                    "is_processing": False, "ctx_used": 0},
                   {"id": 0, "resident": self.QWEN38, "cards": [0], "n_ctx": 131072,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head, f"Basalt @ http://127.0.0.1:{port}   "
                               f"model: {self.DEEPSEEK} +1   ctx: 262144")

    def test_a_resident_with_no_entry_falls_back_to_its_slot_rows_ctx(self):
        # after the swap to a resident /v1/models does not list: no entry, so no ctx from it -- the
        # header falls back to the n_ctx of the resident's own slot rows instead of showing "-"
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.QWEN38, "meta": {"n_ctx": 131072}}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.DEEPSEEK]}]},
            slots=[{"id": 0, "resident": self.DEEPSEEK, "cards": [0], "n_ctx": 262144,
                    "is_processing": False, "ctx_used": 0}])
        self.assertEqual(head.split("   ")[1:],
                         [f"model: {self.DEEPSEEK}", "ctx: 262144"])

    def test_a_meta_that_is_not_a_dict_does_not_raise_the_frame(self):
        # a /v1/models entry whose "meta" is a truthy non-dict must not raise outside any try: the
        # entry's own context_length backs it up instead
        port, head = self.header(
            {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}},
                      {"id": self.DEEPSEEK, "meta": ["x"], "context_length": 262144}]},
            cards={"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                              "residents": [self.DEEPSEEK]}]})
        self.assertEqual(head.split("   ")[1:],
                         [f"model: {self.DEEPSEEK}", "ctx: 262144"])


# The single-resident frame LlmStatsResidentMetricsTest.test_a_single_resident_frame_is_byte_identical
# renders with its stubbed bodies, captured before the per-resident /metrics read was added: that test's
# ?model= block carries different figures and a record on purpose, so a stray fetch would change it.
RESIDENT_METRICS_SINGLE_FRAME = (
    'Basalt @ http://127.0.0.1:8123   model: qwen4-35b-a3b   ctx: 131072\n'
    '           basalt 0.6.2, Q4_K_XL, kv fp16\n'
    '------------------------------------------------------------------------\n'
    'Load       processing: 2   queued: 1\n'
    'Live       idle\n'
    'Prefill    last        - tok/s   avg/req        - tok/s   (- tok, - cached)\n'
    'Generate   last        - tok/s   avg/req        - tok/s   (- tok)\n'
    'Draft (last req) accepted -/-\n'
    'Slot 0        idle      0.0k/131k [----------------]\n'
    '        last      - in      - cached  ttft 0.25s   512 out      - tok/s  acc   -\n'
    'GPU n/a\n'
    '------------------------------------------------------------------------\n'
    'last = most recent request, avg/req = per request since start. Ctrl+C to exit.'
)


class LlmStatsResidentMetricsTest(unittest.TestCase):
    """A Basalt router with two residents loaded answers /metrics?model=<name> with that resident's own
    block: the Load line adds every resident's live figures up, each section's rows take their "last"
    record from their own resident's block, and the extras line names the model the Prefill/Generate/
    Draft/Experts figures below belong to -- those figures are that resident's own totals, engine and
    live. A single-resident frame renders byte for byte as before, and fetches one only when the header
    was corrected to a loaded resident that is not the router's default, whose facts it then shows."""
    QWEN = "qwen4-35b-a3b"
    DEEPSEEK = "deepseek-v4.1-flash"
    QWEN38 = "qwen3.8-flash-next-vision"
    REC_512 = {"slot": 0, "time": 900.0, "ttft_s": 0.25, "duration_s": 2.0, "output_tokens": 512}
    REC_256 = {"slot": 0, "time": 901.0, "ttft_s": 0.5, "duration_s": 3.0, "output_tokens": 256}

    def load(self, name, bodies, once=False):
        """The module in-process with get() stubbed by path, the ?model= queries included: a path the
        bodies do not carry raises, like a read that failed."""
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, str(SCRIPT))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1", "--port", "8123"]))
        mod.get = lambda path, **kw: bodies[path]
        mod.ONCE = once
        return mod

    @staticmethod
    def row(resident, cards, n_ctx):
        return {"id": 0, "resident": resident, "cards": cards, "n_ctx": n_ctx,
                "is_processing": False, "ctx_used": 0}

    def test_load_line_adds_every_residents_live_figures_up(self):
        # both residents run two requests each: the Load line counts four and queues two, not the
        # shown model's own two and one
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2"},
                         "live": {"state": "idle", "slots": {"active": 2}, "queued": 1},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN}, "live": {"slots": {"active": 2}, "queued": 1},
                 "requests": [], "totals": {}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK}, "live": {"slots": {"active": 2}, "queued": 1},
                 "requests": [], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_resident_load", bodies)
        out = mod.render()
        self.assertIn("Load       processing: 4   queued: 2", out)

    def test_a_rows_last_record_comes_from_its_own_residents_block(self):
        # both residents finished a request: deepseek's row shows its own block's 256 out, not the
        # all-dash line it gets while only the shown model's /metrics is read
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2"},
                         "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                         "requests": [self.REC_512], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN}, "live": {"slots": {"active": 1}, "queued": 0},
                 "requests": [self.REC_512], "totals": {}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK}, "live": {"slots": {"active": 1}, "queued": 0},
                 "requests": [self.REC_256], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_resident_own_records", bodies)
        lines = mod.render().splitlines()
        q = next(i for i, ln in enumerate(lines) if ln.startswith(self.QWEN))
        d = next(i for i, ln in enumerate(lines) if ln.startswith(self.DEEPSEEK))
        self.assertIn("512 out", lines[q + 2])   # the sub-header, the slot row, then the detail row
        self.assertIn("256 out", lines[d + 2])

    def test_extras_line_names_the_shown_model(self):
        # the extras and the Prefill/Generate/Draft/Experts lines below them are the shown model's:
        # in this view the extras line starts with the header's first name, and both residents answer
        # /metrics?model= with figures of their own, so the labelled line and the counts under it must
        # be names[0]'s -- neither the router default's nor the other resident's
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q8_0",
                                    "kv": "fp8"},
                         "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                         "requests": [],
                         "totals": {"requests": 1, "prompt": 500, "reused": 0, "written": 1000,
                                    "prompt_ms": 1000.0, "decode_ms": 1000.0}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q4_K_XL", "kv": "fp16"},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [],
                 "totals": {"requests": 1, "prompt": 5, "reused": 0, "written": 2,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK, "version": "0.6.2", "quant": "Q2_K_XL",
                            "kv": "int8"},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [],
                 "totals": {"requests": 1, "prompt": 77, "reused": 0, "written": 77,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_resident_label", bodies)
        out = mod.render()
        head = out.splitlines()
        self.assertTrue(head[1].startswith("           " + self.QWEN + ": "), head[1])
        self.assertEqual(head[1], f"           {self.QWEN}: basalt 0.6.2, Q4_K_XL, kv fp16")
        # the counts are names[0]'s own totals: neither the default's 500/1000 nor DEEPSEEK's 77/77
        self.assertEqual(rate_counts(out), (5, 0, 2))

    def test_the_labelled_residents_own_figures_are_the_ones_shown(self):
        # the router default Z is not loaded, so the view is labelled with the header's first name,
        # QWEN: the Prefill/Generate counts, the Live line and the Experts line are QWEN's own block's
        # totals, engine and live -- Z's 1000 written, its idle state and its expert_total must not show
        Z = "zephyr-7b-default"
        bodies = {
            "/v1/models": {"data": [{"id": Z, "meta": {"n_ctx": 32768}},
                                    {"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": Z, "version": "0.6.2", "expert_total": 99},
                         "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                         "requests": [],
                         "totals": {"requests": 1, "prompt": 500, "reused": 0, "written": 1000,
                                    "prompt_ms": 1000.0, "decode_ms": 1000.0}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN, "version": "0.7.0"},
                 "live": {"state": "loading", "slots": {"active": 1}, "queued": 0},
                 "requests": [],
                 "totals": {"requests": 1, "prompt": 7, "reused": 0, "written": 1,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK, "version": "0.7.0"},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [],
                 "totals": {"requests": 1, "prompt": 9, "reused": 0, "written": 1,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_labelled_figures", bodies)
        out = mod.render()
        lines = out.splitlines()
        self.assertTrue(lines[1].startswith("           " + self.QWEN + ": "), lines[1])
        self.assertEqual(rate_counts(out), (7, 0, 1))   # QWEN's totals, not Z's 500/1000
        self.assertEqual(live_line(out), "Live       loading")   # QWEN's live block, not Z's idle
        self.assertNotIn("Experts", out)   # QWEN's block names no routed experts: Z's 99 stays hidden

    def test_two_residents_busy_the_live_and_generate_counts_are_the_labelled_models_own(self):
        # both residents run one request each: the Live line and the Generate in-flight count are the
        # labelled model's own row's, not both rows' (review finding 1: under A's label the old frame
        # counted B's busy row too -- "Live 20.0 tok/s  2 req, 510 tok" and "+510 in flight")
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": "zephyr-7b-default"},
                         "live": {"state": "idle", "slots": {"active": 2}, "queued": 0},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN},
                 "live": {"state": "generating", "tok_s": 20, "slots": {"active": 1}, "queued": 0},
                 "requests": [],
                 "totals": {"requests": 1, "prompt": 100, "reused": 0, "written": 40,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            # B's busy row comes first in /slots: the header reorders A to the front, A is labelled
            "/slots": [{"id": 0, "resident": self.DEEPSEEK, "cards": [1], "n_ctx": 262144,
                        "is_processing": True, "state": "decoding", "ctx_used": 100,
                        "generated": 500, "max_tokens": 1024},
                       {"id": 0, "resident": self.QWEN, "cards": [0], "n_ctx": 131072,
                        "is_processing": True, "state": "decoding", "ctx_used": 100,
                        "generated": 10, "max_tokens": 2048}],
        }
        mod = self.load("llm_stats_two_busy", bodies)
        out = mod.render()
        live = live_line(out)
        self.assertIn("20.0 tok/s", live)   # the labelled model's live rate
        self.assertNotIn("510", live)       # the other resident's 500 tok are not counted
        self.assertNotIn("2 req", live)
        self.assertIn("generated 10", live)   # the labelled model's own busy row's count
        gen = rate_line(out, "Generate")
        self.assertIn("+10 in flight", gen)   # its in-flight count is its own row's
        self.assertNotIn("+510", gen)

    def test_two_residents_busy_the_experts_fractions_are_the_labelled_models_own(self):
        # both residents run one request each and both rows carry hit dicts: the fractions average the
        # labelled model's busy rows only (review finding 2: B's cpu-heavy row dragged the line under
        # A's label to "VRAM 1.0% ... CPU/RAM 99.0%", B's split, instead of A's own 100/0/0)
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": "zephyr-7b-default", "expert_total": 99},
                         "live": {"state": "idle", "slots": {"active": 2}, "queued": 0},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN, "expert_total": 8},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK, "expert_total": 8},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/slots": [{"id": 0, "resident": self.QWEN, "cards": [0], "n_ctx": 131072,
                        "is_processing": True, "state": "decoding", "ctx_used": 100,
                        "generated": 5,
                        "hit": {"vram": 1, "peer": 0, "cpu": 0, "lookups_s": 1}},
                       {"id": 0, "resident": self.DEEPSEEK, "cards": [1], "n_ctx": 262144,
                        "is_processing": True, "state": "decoding", "ctx_used": 100,
                        "generated": 5,
                        "hit": {"vram": 0, "peer": 0, "cpu": 1, "lookups_s": 100}}],
        }
        mod = self.load("llm_stats_two_busy_experts", bodies)
        exp = [ln for ln in mod.render().splitlines() if ln.startswith("Experts")]
        self.assertEqual(exp, ["Experts    VRAM 100.0%  peer card   0.0%  CPU/RAM   0.0%"])

    def test_a_corrected_single_view_shows_the_residents_own_facts(self):
        # the default qwen4-35b-a3b is not loaded and the only slot rows are qwen3.8's: the header names
        # that resident, so the version/quant/kv are its own /metrics?model= block's, not the
        # unqualified /metrics' default ones
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}}]},
            "/v1/cards": {"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                                     "residents": [self.QWEN38]}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q8_0", "kv": "fp8"},
                         "live": {"state": "idle", "slots": {"active": 0}, "queued": 0},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN38:
                {"engine": {"model": self.QWEN38, "version": "0.7.0", "quant": "Q4_K_XL", "kv": "fp16"},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/slots": [self.row(self.QWEN38, [0], 262144)],
        }
        mod = self.load("llm_stats_single_corrected", bodies)
        lines = mod.render().splitlines()
        self.assertEqual(lines[0], "Basalt @ http://127.0.0.1:8123   "
                                   f"model: {self.QWEN38}   ctx: 262144")
        self.assertEqual(lines[1], "           basalt 0.7.0, card 0, Q4_K_XL, kv fp16")
        # that resident's block cannot be read: no version/quant/kv at all rather than the default's
        unreadable = {k: v for k, v in bodies.items() if not k.startswith("/metrics?model=")}
        mod = self.load("llm_stats_single_unreadable", unreadable)
        self.assertEqual(mod.render().splitlines()[1], "           card 0")

    def test_a_corrected_single_view_shows_the_residents_own_live_totals_and_records(self):
        # the default qwen4-35b-a3b is not loaded and the only slot rows are qwen3.8's: the Live line,
        # the Load line, the Prefill/Generate totals and the row's record are that resident's own
        # block's, not the unqualified /metrics' default ones (review finding 4: under `model: mod-b`
        # the old frame showed "Live unloaded", the default's 999 tok and gave mod-b's rows no record)
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}}]},
            "/v1/cards": {"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                                      "residents": [self.QWEN38]}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q8_0", "kv": "fp8"},
                         "live": {"state": "unloaded", "slots": {"active": 0}, "queued": 0},
                         "requests": [{"slot": 0, "time": 800.0, "ttft_s": 0.5, "duration_s": 2.0,
                                       "output_tokens": 777}],
                         "totals": {"requests": 1, "prompt": 999, "reused": 0, "written": 999,
                                    "prompt_ms": 1000.0, "decode_ms": 1000.0}},
            "/metrics?model=" + self.QWEN38:
                {"engine": {"model": self.QWEN38, "version": "0.7.0", "quant": "Q4_K_XL", "kv": "fp16"},
                 "live": {"state": "loading", "slots": {"active": 1}, "queued": 2},
                 "requests": [self.REC_512],
                 "totals": {"requests": 1, "prompt": 500, "reused": 100, "written": 250,
                            "prompt_ms": 500.0, "decode_ms": 500.0}},
            "/slots": [self.row(self.QWEN38, [0], 262144)],
        }
        mod = self.load("llm_stats_corrected_figures", bodies)
        out = mod.render()
        lines = out.splitlines()
        self.assertEqual(lines[0], "Basalt @ http://127.0.0.1:8123   "
                                   f"model: {self.QWEN38}   ctx: 262144")
        self.assertEqual(lines[1], "           basalt 0.7.0, card 0, Q4_K_XL, kv fp16")
        self.assertIn("Load       processing: 1   queued: 2", out)   # the resident's own live figures
        self.assertEqual(live_line(out), "Live       loading")       # not the default's "unloaded"
        self.assertEqual(rate_counts(out), (400, 100, 250))          # not the default's 999
        self.assertIn("512 out", out)                                # the resident's own record
        self.assertNotIn("777 out", out)                             # not the default's

    def test_extras_engine_facts_come_from_the_labelled_models_block(self):
        # the default Z is not loaded, so the view labels the extras with X: the facts must be X's too
        # -- the unqualified /metrics is Z's and its quant must not leak into the line
        Z = "zephyr-7b-default"
        bodies = {
            "/v1/models": {"data": [{"id": Z, "meta": {"n_ctx": 32768}},
                                    {"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": Z, "version": "0.6.2", "quant": "Q8_0", "kv": "fp8"},
                         "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q4_K_XL", "kv": "fp16"},
                 "live": {"slots": {"active": 1}, "queued": 0}, "requests": [], "totals": {}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK, "version": "0.6.2", "quant": "Q2_K_XL",
                            "kv": "int8"},
                 "live": {"slots": {"active": 1}, "queued": 0}, "requests": [], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_resident_facts", bodies)
        head = mod.render().splitlines()
        self.assertEqual(head[1], f"           {self.QWEN}: basalt 0.6.2, Q4_K_XL, kv fp16")

    def test_a_labelled_block_without_a_dict_engine_shows_no_engine_facts(self):
        # the labelled resident's own block answers but names no dict engine: the extras line keeps no
        # version/quant/kv at all rather than the default's (review finding 5: the old frame kept the
        # unqualified /metrics' engine under the label, "qwen4-35b-a3b: basalt 0.6.2, Q8_0, kv fp8")
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": "zephyr-7b-default", "version": "0.6.2",
                                    "quant": "Q8_0", "kv": "fp8"},
                         "live": {"state": "idle", "slots": {"active": 2}, "queued": 0},
                         "requests": [], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": "not-a-dict",
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK, "version": "0.7.0"},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_labelled_bad_engine", bodies)
        out = mod.render()
        self.assertEqual(out.splitlines()[1], "")   # no engine facts at all, not even the label
        self.assertNotIn("0.6.2", out)              # the default's version stays hidden
        self.assertNotIn("Q8_0", out)
        # the same when the block names no engine at all
        blk = dict(bodies["/metrics?model=" + self.QWEN])
        del blk["engine"]
        no_engine = dict(bodies, **{"/metrics?model=" + self.QWEN: blk})
        mod = self.load("llm_stats_labelled_no_engine", no_engine)
        self.assertEqual(mod.render().splitlines()[1], "")

    def test_a_corrected_view_whose_resident_has_no_block_of_its_own_shows_no_figures_of_the_default(self):
        # the corrected resident's /metrics?model= fails (the bodies do not carry it, like a 500) and the
        # unqualified /metrics is the default's, another model's: the Live line, the Load line, the
        # Prefill/Generate totals and the records stay unknown rather than falling back to it -- its
        # "unloaded", its 3/1 load, its 999 totals and its 777 record must not show under the resident
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}}]},
            "/v1/cards": {"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                                      "residents": [self.QWEN38]}]},
            "/metrics": {"engine": {"model": self.QWEN},
                         "live": {"state": "unloaded", "slots": {"active": 3}, "queued": 1},
                         "requests": [{"slot": 0, "time": 800.0, "ttft_s": 0.5, "duration_s": 2.0,
                                       "output_tokens": 777}],
                         "totals": {"requests": 1, "prompt": 999, "reused": 0, "written": 999,
                                    "prompt_ms": 1000.0, "decode_ms": 1000.0}},
            "/slots": [self.row(self.QWEN38, [0], 262144)],
        }
        mod = self.load("llm_stats_corrected_foreign", bodies)
        out = mod.render()
        self.assertTrue(out.startswith("Basalt @ http://127.0.0.1:8123   model: " + self.QWEN38), out)
        self.assertEqual(live_line(out), "Live       -")             # not the default's "unloaded"
        self.assertIn("Load       processing: -   queued: -", out)   # not the default's 3/1
        self.assertEqual(rate_counts(out), (None, None, None))       # not the default's 999/999
        self.assertNotIn("999 tok", out)
        self.assertNotIn("777 out", out)                             # its record pairs with no row

    def test_two_live_frames_of_a_foreign_corrected_view_keep_the_avgs_dashed(self):
        # review finding 8: two live frames (not --once) of the corrected view labelled
        # qwen3.8-flash-next, whose /metrics?model= answers 500 (the bodies do not carry it) while
        # the unqualified /metrics is qwen4-35b-a3b's block, another model's. total_sample() fills
        # TOT from the unqualified /metrics' records every frame, and between the frames a qwen4
        # record arrives (its time after the first frame's start): the avgs it measures are another
        # model's, so both lines keep their avgs dashed rather than showing them
        label = "qwen3.8-flash-next"
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 524288}}]},
            "/v1/cards": {"cards": [{"card": 0, "free_mib": 100, "reserved_by": None,
                                     "residents": [label]}]},
            "/metrics": {"engine": {"model": self.QWEN},
                         "live": {"state": "idle", "slots": {"active": 0}, "queued": 0},
                         "requests": [], "totals": {}},
            "/slots": [self.row(label, [0], 262144)],
        }
        mod = self.load("llm_stats_corrected_foreign_avg", bodies)
        clock = TotalClock()
        mod.time = clock   # render()'s and total_sample()'s clock: the test says when a frame happens
        mod.render()   # frame 1: the view starts here, TOT's t0 is this frame's wall
        t0 = mod.TOT["t0"]
        self.assertEqual(t0, clock.wall)
        clock.t += 1.0
        clock.wall += 1.0
        bodies["/metrics"]["requests"] = [   # a qwen4 record lands between the two frames
            {"slot": 0, "time": t0 + 0.5, "ttft_s": 0.0, "duration_s": 2.0, "output_tokens": 500,
             "prompt_ms": 1000.0, "prompt_tokens": 500, "reused": 0}]
        out = mod.render()   # frame 2: the record has been measured into TOT
        self.assertGreater(mod.TOT["pre_s"], 0.0)   # the record was measured: the dashes below are
        self.assertGreaterEqual(mod.TOT["gen_s"], 1.0)   # the fix hiding another model's avgs, not nothing measured
        self.assertIn("avg        - tok/s", rate_line(out, "Prefill"))
        self.assertIn("avg        - tok/s", rate_line(out, "Generate"))

    def test_a_multi_view_whose_labelled_model_has_no_block_of_its_own_shows_no_figures_of_the_default(self):
        # names[0]'s /metrics?model= fails (the bodies do not carry it, like a 500) and the unqualified
        # /metrics is the router default Z's, another model's: the Live line, the Load line, the
        # Prefill/Generate totals and the records stay unknown -- Z's "unloaded", its 5/2 load, its 999
        # totals and its 777 record must not show under QWEN's label, and the other resident's readable
        # block does not stand in for the labelled model's
        Z = "zephyr-7b-default"
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}},
                                    {"id": self.DEEPSEEK, "meta": {"n_ctx": 262144}}]},
            "/metrics": {"engine": {"model": Z},
                         "live": {"state": "unloaded", "slots": {"active": 5}, "queued": 2},
                         "requests": [{"slot": 0, "time": 800.0, "ttft_s": 0.5, "duration_s": 2.0,
                                       "output_tokens": 777}],
                         "totals": {"requests": 1, "prompt": 999, "reused": 0, "written": 999,
                                    "prompt_ms": 1000.0, "decode_ms": 1000.0}},
            "/metrics?model=" + self.DEEPSEEK:
                {"engine": {"model": self.DEEPSEEK},
                 "live": {"state": "idle", "slots": {"active": 1}, "queued": 0},
                 "requests": [], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072), self.row(self.DEEPSEEK, [1], 262144)],
        }
        mod = self.load("llm_stats_multi_foreign", bodies)
        out = mod.render()
        self.assertTrue(out.startswith("Basalt @ http://127.0.0.1:8123   model: " + self.QWEN), out)
        self.assertEqual(live_line(out), "Live       -")             # not Z's "unloaded"
        self.assertIn("Load       processing: -   queued: -", out)   # not Z's 5/2, nor DEEPSEEK's 1/0
        self.assertEqual(rate_counts(out), (None, None, None))       # not Z's 999/999
        self.assertNotIn("999 tok", out)
        self.assertNotIn("777 out", out)                             # Z's record pairs with no row

    def test_a_single_resident_frame_is_byte_identical(self):
        # one resident: the frame never asks for /metrics?model= -- the stub's ?model= block carries
        # different figures and a record on purpose, so a stray fetch would change this golden
        bodies = {
            "/v1/models": {"data": [{"id": self.QWEN, "meta": {"n_ctx": 131072}}]},
            "/metrics": {"engine": {"model": self.QWEN, "version": "0.6.2", "quant": "Q4_K_XL",
                                    "kv": "fp16"},
                         "live": {"state": "idle", "slots": {"active": 2}, "queued": 1},
                         "requests": [self.REC_512], "totals": {}},
            "/metrics?model=" + self.QWEN:
                {"engine": {"model": self.QWEN}, "live": {"slots": {"active": 7}, "queued": 3},
                 "requests": [{"slot": 0, "time": 902.0, "output_tokens": 777}], "totals": {}},
            "/slots": [self.row(self.QWEN, [0], 131072)],
        }
        mod = self.load("llm_stats_single_resident_frame", bodies, once=True)
        self.assertEqual(mod.render(), RESIDENT_METRICS_SINGLE_FRAME)


class RouterBasaltServer(PoolBasaltServer):
    props = None           # the /props body the test sets; None leaves the path a 404 (no /props)
    models = None          # the /v1/models body when the router serves more than one pack


class RouterBasaltHandler(PoolBasaltHandler):
    # the pool stub plus a /props naming the router's active model and its alias in /v1/models
    def do_GET(self):
        if self.path == "/props" and self.server.props is not None:
            self.respond({"/props": self.server.props})
            return
        if self.path == "/v1/models" and self.server.models is not None:
            self.respond({"/v1/models": self.server.models})
            return
        super().do_GET()


class LlmStatsRouterGpuTest(unittest.TestCase):
    """A Basalt router's header flags: one engine process per model, so scanning every cmdline can take
    the --gpu-mode of one engine and the --gpu of another. Both flags must come from the process whose
    --model is /props' model_path, the active model; without a matching /props no flags at all.
    The stub ss, nvidia-smi and fake /proc machinery are LlmStatsGpuTest's methods by reference."""
    GPUS_CSV = LlmStatsGpuTest.GPUS_CSV
    UUIDS_CSV = LlmStatsGpuTest.UUIDS_CSV
    setUp = LlmStatsGpuTest.setUp
    fake_proc = LlmStatsGpuTest.fake_proc
    listen = LlmStatsGpuTest.listen
    run_dash = LlmStatsGpuTest.run_dash
    QWEN = "/models/Qwen3.8-FN-UD-Q4_K_XL.basalt"
    DEEPSEEK = "/models/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.vision.basalt"
    PARKED = ["basalt", "--serve", "--model", QWEN, "--gpu", "0"]
    ACTIVE = ["basalt", "--serve", "--model", DEEPSEEK, "--gpu", "0,1", "--gpu-mode", "split"]

    def cmdline(self, pid, argv):
        """Write the pid's cmdline in the fake /proc: argv NUL-joined, as the kernel writes it."""
        (self.proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")

    def router_run(self, model_path):
        """One frame against a router stub: listener 4000 leads the session holding the parked engine
        4001 (Qwen, one card) and the active engine 4002 (DeepSeek, split over two cards); /props names
        model_path, or answers 404 when it is None."""
        server = RouterBasaltServer(("127.0.0.1", 0), RouterBasaltHandler)
        server.props = {"model_path": model_path} if model_path else None
        server.engine = {"version": "0.6.2", "quant": "Q2_K_XL", "kv": "fp8+fp4"}
        server.slots = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000), 4002: (4000, 4000)})
        self.listen(4000)
        self.apps.write_text("4001, GPU-AAAA\n4002, GPU-BBBB\n")
        self.cmdline(4001, self.PARKED)
        self.cmdline(4002, self.ACTIVE)
        out = self.run_dash(server.server_address[1], "--engine", "basalt")
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_router_flags_come_from_the_active_engine(self):
        out = self.router_run(self.DEEPSEEK)
        self.assertIn("basalt 0.6.2, gpu-mode split, GPUs 0,1, Q2_K_XL, kv fp8+fp4", out.splitlines()[1])

    def test_router_parked_engine_flags_are_ignored(self):
        out = self.router_run(self.QWEN)   # the active Qwen engine has no gpu-mode, its --gpu 0 shows alone
        head = out.splitlines()[1]
        self.assertNotIn("gpu-mode", head)
        self.assertNotIn("GPUs", head)
        self.assertTrue(head.endswith("Q2_K_XL, kv fp8+fp4"), head)

    def test_router_without_props_shows_no_flags(self):
        # /props missing (mid-swap, 503, a timeout, different paths): the engines' flags must never be
        # mixed, so the header shows neither gpu-mode nor GPUs until /props names the active model again
        out = self.router_run(None)
        head = out.splitlines()[1]
        self.assertNotIn("gpu-mode", head)
        self.assertNotIn("GPUs", head)
        self.assertTrue(head.endswith("Q2_K_XL, kv fp8+fp4"), head)

    def load_mod(self, name):
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader(name, str(SCRIPT))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)   # module level only defines: nothing is fetched or printed
        return mod

    def test_router_flags_refresh_when_the_model_changes(self):
        # two frames in one process (in-process render, like the multi-port test): /props swaps the
        # active model between them; the second frame's flags follow the new model right away instead
        # of staying the old engine's for the rest of the 5 s gpu_flags() cache
        server = RouterBasaltServer(("127.0.0.1", 0), RouterBasaltHandler)
        server.engine = {"version": "0.6.2", "quant": "Q2_K_XL", "kv": "fp8+fp4"}
        server.slots = [{"id": 0, "n_ctx": 131072, "is_processing": False, "ctx_used": 0}]
        server.models = {"data": [{"id": "qwen", "meta": {"n_ctx": 131072}},
                                  {"id": "deepseek", "meta": {"n_ctx": 131072}}]}
        server.props = {"model_path": self.DEEPSEEK, "model_alias": "deepseek"}
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000), 4002: (4000, 4000)})
        self.listen(4000)
        self.apps.write_text("4001, GPU-AAAA\n4002, GPU-BBBB\n")
        self.cmdline(4001, self.PARKED)
        self.cmdline(4002, self.ACTIVE)
        old_path, old_proc = os.environ["PATH"], os.environ.pop("LLM_STATS_PROC", None)
        os.environ["PATH"] = f"{self.stub}{os.pathsep}{old_path}"   # the in-process render()'s ss and nvidia-smi too
        os.environ["LLM_STATS_PROC"] = str(self.proc)
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        self.addCleanup(os.environ.pop, "LLM_STATS_PROC", old_proc)
        mod = self.load_mod("llm_stats_router_swap")
        mod.configure(mod.p.parse_args(["--engine", "basalt", "--host", "127.0.0.1",
                                        "--port", str(server.server_address[1])]))
        out = mod.render().splitlines()
        self.assertIn("model: deepseek", out[0])
        self.assertIn("gpu-mode split, GPUs 0,1", out[1])
        server.props = {"model_path": self.QWEN, "model_alias": "qwen"}   # the swap, inside the 5 s window
        out = mod.render().splitlines()
        self.assertIn("model: qwen", out[0])
        head = out[1]
        self.assertNotIn("gpu-mode", head)   # the new active engine has no mode, its lone card stays hidden
        self.assertNotIn("GPUs", head)


REDISCOVER_STUB = r"""#!/bin/sh
if [ -e "__FAIL__" ]; then exit 1; fi
cat "__LIST__"
"""


class RediscoverClock:
    """A fake time module for the live view: the test advances t itself, so the 5 s rediscovery wait is exact."""
    def __init__(self, t=1000.0):
        self.t = t

    def monotonic(self):
        return self.t

    def time(self):
        return 1700000000.0 + self.t

    def sleep(self, _seconds):
        pass


class LlmStatsRediscoverTest(unittest.TestCase):
    """--rediscover: the live view asks llm-serve again every 5 s, so a server that stopped and another one
    started on its port shows up without a restart. A stub llm-serve prints the "<port> <pid>" rows the test
    wrote (and fails while a flag file exists); --gpus all plus a stub nvidia-smi keep the real machine's GPU
    output out of every assertion, so no frame ever asks the real machine who listens on a port."""
    GPUS_CSV = "0, 10, 1234, 97887, 60.5, 41\n"
    PID_A, PID_B = 4001, 4002   # only ever compared to each other: no process with these pids is touched

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-stats-rediscover-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        gpus = self.tmp / "gpus.csv"
        gpus.write_text(self.GPUS_CSV)
        nvidia = self.tmp / "nvidia-smi"
        nvidia.write_text(MULTI_NVIDIA_STUB.replace("__GPUS__", str(gpus)))
        nvidia.chmod(0o755)
        self.listing = self.tmp / "ports.txt"
        self.fail_flag = self.tmp / "fail"
        self.stub = self.tmp / "llm-serve"
        self.stub.write_text(REDISCOVER_STUB.replace("__FAIL__", str(self.fail_flag))
                                             .replace("__LIST__", str(self.listing)))
        self.stub.chmod(0o755)
        old_path = os.environ["PATH"]
        os.environ["PATH"] = f"{self.tmp}{os.pathsep}{os.environ['PATH']}"   # frame()'s nvidia-smi too
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        self.a, self.b = self.serve(), self.serve()

    def serve(self):
        server = serve(LlamaCppHandler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def load(self):
        """The module in-process against stub A on --port, live view, on the clock the test advances."""
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader("llm_stats_rediscover", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_rediscover", loader))
        loader.exec_module(mod)
        mod.configure(mod.p.parse_args(["--port", str(self.a), "--host", "127.0.0.1", "--gpus", "all",
                                      "--engine", "llamacpp", "--rediscover", str(self.stub)]))
        mod.ONCE = False
        self.clock = RediscoverClock()
        mod.time = self.clock
        self.list_servers((self.a, self.PID_A))
        return mod

    def list_servers(self, *rows):
        """What the stub answers next: "<port> <pid>" rows; none at all means it found no server."""
        self.listing.write_text("".join(f"{port} {pid}\n" for port, pid in rows))

    def advance(self, seconds):
        self.clock.t += seconds

    def ports(self, mod):
        return [t["PORT"] for t in mod.PORTS]

    def test_a_new_server_on_another_port_takes_the_screen_over(self):
        mod = self.load()
        self.assertIn(f"@ http://127.0.0.1:{self.a}", mod.frame())
        self.list_servers((self.b, self.PID_B))   # Qwen stopped, DeepSeek started in its place
        self.advance(5)
        frame = mod.frame()
        self.assertIn(f"@ http://127.0.0.1:{self.b}", frame)
        self.assertNotIn(f"@ http://127.0.0.1:{self.a}", frame)
        self.assertEqual(self.ports(mod), [self.b])

    def test_earlier_than_five_seconds_nothing_is_rediscovered(self):
        mod = self.load()
        mod.frame()   # the first frame asks right away
        self.list_servers((self.b, self.PID_B))
        self.advance(2)
        frame = mod.frame()
        self.assertIn(f"@ http://127.0.0.1:{self.a}", frame)   # the old target is still shown
        self.assertNotIn(f"@ http://127.0.0.1:{self.b}", frame)
        self.assertEqual(self.ports(mod), [self.a])

    def test_a_new_pid_on_the_same_port_starts_a_fresh_target(self):
        mod = self.load()
        mod.frame()
        old, old_tot = mod.PORTS[0], mod.PORTS[0]["TOT"]
        self.list_servers((self.a, self.PID_B))   # the same port, another process holds it now
        self.advance(5)
        frame = mod.frame()
        self.assertIsNot(mod.PORTS[0], old)
        self.assertIsNot(mod.PORTS[0]["TOT"], old_tot)   # no measured numbers carry across servers
        self.assertEqual(self.ports(mod), [self.a])
        self.assertIn(f"@ http://127.0.0.1:{self.a}", frame)

    def test_the_same_pid_on_the_same_port_keeps_the_target_and_its_state(self):
        mod = self.load()
        mod.frame()
        old, old_tot = mod.PORTS[0], mod.PORTS[0]["TOT"]
        self.advance(5)
        mod.frame()   # the same pid answers again: the very same dict, state and all
        self.assertIs(mod.PORTS[0], old)
        self.assertIs(mod.PORTS[0]["TOT"], old_tot)

    def test_a_failing_discovery_changes_nothing(self):
        mod = self.load()
        mod.frame()
        old = mod.PORTS[0]
        self.list_servers((self.b, self.PID_B))
        self.fail_flag.write_text("")
        self.advance(5)
        frame = mod.frame()
        self.assertIs(mod.PORTS[0], old)
        self.assertEqual(self.ports(mod), [self.a])
        self.assertIn(f"@ http://127.0.0.1:{self.a}", frame)

    def test_nothing_listed_falls_back_to_the_ports_given_at_start(self):
        mod = self.load()
        mod.frame()
        self.list_servers((self.b, self.PID_B))
        self.advance(5)
        mod.frame()
        self.assertEqual(self.ports(mod), [self.b])
        self.list_servers()   # llm-serve found no server: it falls back to the ports it was given
        self.advance(5)
        mod.frame()
        self.assertEqual(self.ports(mod), [self.a])

    def test_once_never_asks_the_llm_serve(self):
        mod = self.load()
        mod.ONCE = True   # one frame, no live view: the stub is never consulted
        self.list_servers((self.b, self.PID_B))
        self.advance(60)
        frame = mod.frame()
        self.assertIn(f"@ http://127.0.0.1:{self.a}", frame)
        self.assertNotIn(f"@ http://127.0.0.1:{self.b}", frame)
        self.assertEqual(self.ports(mod), [self.a])


class LlmStatsMultiPortTest(unittest.TestCase):
    """Several --port targets on one screen: one block per port in the order given, one blank line
    between the blocks, the footer once at the end. --gpus all plus a stub nvidia-smi printing a
    fixed CSV keep the real machine's GPU output out of every assertion."""
    GPUS_CSV = ("0, 10, 1234, 97887, 60.5, 41\n"
                "1, 99, 89498, 97887, 300.2, 61\n")
    FOOTER = "last = most recent request, avg = since server start. Ctrl+C to exit."
    BASALT_FOOTER = "all slots; last = newest done, avg = since this view started. Ctrl+C to exit."
    MAYA_FOOTER = "last = newest request, avg(N) = over the N listed. Ctrl+C to exit."
    CLEAR = "\033[H\033[2J"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-stats-multi-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        self.stub.mkdir()
        gpus = self.stub / "gpus.csv"
        gpus.write_text(self.GPUS_CSV)
        nvidia = self.stub / "nvidia-smi"
        nvidia.write_text(MULTI_NVIDIA_STUB.replace("__GPUS__", str(gpus)))
        nvidia.chmod(0o755)
        self.env = {**ENV, "PATH": f"{self.stub}{os.pathsep}{os.environ['PATH']}"}
        old_path = os.environ["PATH"]
        os.environ["PATH"] = self.env["PATH"]   # the in-process render() below reaches nvidia-smi too
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)

    def serve(self):
        server = serve(LlamaCppHandler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    @staticmethod
    def dead_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def run_stats(self, *ports):
        args = [sys.executable, str(SCRIPT), "--once", "--host", "127.0.0.1", "--gpus", "all"]
        for port in ports:
            args += ["--port", str(port)]
        return subprocess.run(args, capture_output=True, text=True, timeout=30, env=self.env)

    def test_two_ports_render_one_block_each_in_the_order_given(self):
        pa, pb = self.serve(), self.serve()
        out = self.run_stats(pb, pa)   # the order given on the command line, whatever the port numbers
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        ib = next(i for i, ln in enumerate(lines) if f"http://127.0.0.1:{pb}   model" in ln)
        ia = next(i for i, ln in enumerate(lines) if f"http://127.0.0.1:{pa}   model" in ln)
        self.assertLess(ib, ia)
        self.assertEqual(ib, 0)                          # the first block starts the output
        self.assertEqual(lines[ia - 1], "")              # one blank line separates the blocks
        self.assertNotEqual(lines[ia - 2], "")           # ... and only one
        self.assertEqual(len([ln for ln in lines if ln.startswith("Prefill")]), 2)
        self.assertEqual(out.stdout.count("GPU 0 "), 2)   # every block keeps its own GPU lines
        self.assertEqual(out.stdout.count("Ctrl+C to exit."), 1)   # the footer once, at the very end
        self.assertEqual(lines[-1], self.FOOTER)

    def test_unreachable_port_gets_its_own_block(self):
        port, dead = self.serve(), self.dead_port()
        for first, second in ((dead, port), (port, dead)):   # the dead port first, and last
            out = self.run_stats(first, second)
            self.assertEqual(out.returncode, 0, out.stderr)
            lines = out.stdout.splitlines()
            at = {v: next(i for i, ln in enumerate(lines)
                          if ln.startswith(f"Cannot reach http://127.0.0.1:{v}")
                          or f"http://127.0.0.1:{v}   model" in ln)
                  for v in (port, dead)}
            self.assertLess(at[first], at[second])           # blocks keep the order given
            self.assertIn(f"Cannot reach http://127.0.0.1:{dead}", out.stdout)
            self.assertIn(f"http://127.0.0.1:{port}   model", out.stdout)   # the other keeps rendering
            self.assertEqual(out.stdout.count("Ctrl+C to exit."), 1)
            self.assertEqual(lines[-1], self.FOOTER)

    def test_repeated_port_renders_once(self):
        port = self.serve()
        twice = self.run_stats(port, port)
        once = self.run_stats(port)
        self.assertEqual(twice.returncode, 0, twice.stderr)
        self.assertEqual(once.stdout.count("Prefill"), 1)
        self.assertEqual(twice.stdout, once.stdout)   # deduplicated, the same single block

    def test_single_port_output_is_render_output(self):
        # one --port: byte-identical to what render() (the pre-multi-port path) prints directly
        port = self.serve()
        out = self.run_stats(port)
        self.assertEqual(out.returncode, 0, out.stderr)
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader("llm_stats_multi_single", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_multi_single", loader))
        loader.exec_module(mod)
        mod.configure(mod.p.parse_args(["--host", "127.0.0.1", "--gpus", "all", "--port", str(port)]))
        self.assertEqual(out.stdout, mod.render() + "\n")

    def test_live_mode_clears_once_per_frame_for_the_whole_set(self):
        pa, pb = self.serve(), self.serve()
        proc = subprocess.Popen([sys.executable, str(SCRIPT), "--host", "127.0.0.1",
                                 "--gpus", "all", "--interval", "0.2",
                                 "--port", str(pa), "--port", str(pb)],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, env=self.env)
        try:
            data = ""
            deadline = time.monotonic() + 30
            while data.count(self.CLEAR) < 2 and time.monotonic() < deadline:
                data += proc.stdout.read(4096)
        finally:
            proc.kill()
            proc.wait(timeout=10)
        self.assertGreaterEqual(data.count(self.CLEAR), 2, "no second live frame arrived")
        first, _, rest = data.partition(self.CLEAR)
        frame1, _, _ = rest.partition(self.CLEAR)
        self.assertEqual(first, "")   # a frame starts with the clear, not with a block
        self.assertNotIn(self.CLEAR, frame1)   # one clear per frame, not one per block
        self.assertEqual(frame1.count("Ctrl+C to exit."), 1)
        self.assertIn(f"http://127.0.0.1:{pa}   model", frame1)
        self.assertIn(f"http://127.0.0.1:{pb}   model", frame1)

    def serve_handler(self, handler, cls=HTTPServer):
        server = cls(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def load_frames_module(self, *ports):
        """The module in-process, frame() over every given port (--gpus all: the stub nvidia-smi answers)."""
        import importlib.util
        from importlib.machinery import SourceFileLoader
        loader = SourceFileLoader("llm_stats_footer_frames", str(SCRIPT))
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("llm_stats_footer_frames", loader))
        loader.exec_module(mod)
        args = []
        for port in ports:
            args += ["--port", str(port)]
        mod.configure(mod.p.parse_args(["--host", "127.0.0.1", "--gpus", "all", *args]))
        return mod

    def test_frame_prints_every_distinct_footer_once(self):
        # mixed engines on one screen: each engine's footer once, in the order first seen, at the end
        basalt = self.serve_handler(BasaltHandler)
        maya = self.serve_handler(MayaHandler, MayaServer)
        frame = self.load_frames_module(basalt, maya).frame()
        self.assertEqual(frame.splitlines()[-2:], [self.BASALT_FOOTER, self.MAYA_FOOTER])
        self.assertEqual(frame.count(self.BASALT_FOOTER), 1)   # the block itself no longer carries it
        self.assertEqual(frame.count(self.MAYA_FOOTER), 1)
        frame = self.load_frames_module(maya, basalt).frame()   # order follows the blocks, not the engine
        self.assertEqual(frame.splitlines()[-2:], [self.MAYA_FOOTER, self.BASALT_FOOTER])
        self.assertEqual(frame.count("Ctrl+C to exit."), 2)

    def test_frame_prints_one_footer_for_two_same_engine_servers(self):
        frame = self.load_frames_module(self.serve_handler(BasaltHandler),
                                        self.serve_handler(BasaltHandler)).frame()
        self.assertIn("Basalt @", frame)
        self.assertEqual(frame.count("Ctrl+C to exit."), 1)
        self.assertEqual(frame.splitlines()[-1], self.BASALT_FOOTER)   # in-process frame(): the live footer


WIDTH_MODEL = "m" * 60
LONG_MODEL = "m" * 120
WIDE_SLOT_READ = {
    "id": 0, "n_ctx": 999999999, "is_processing": True, "state": "prefill",
    "ctx_used": 999999999, "prompt_read": 111111111, "prompt_total": 999999999,
    "prefill_done": 111111111, "prompt_tokens": 999999999, "reused": None,
    "generated": 0, "max_tokens": 999999999, "tok_s": 123456.7,
    "drafts_offered": 999999999, "drafts_accepted": 888888888, "card": 0,
}
WIDE_SLOT_GEN = {
    "id": 1, "n_ctx": 999999999, "is_processing": True, "state": "decoding",
    "ctx_used": 999999999, "prompt_read": 999999999, "prompt_total": 999999999,
    "prefill_done": 999999999, "prompt_tokens": 999999999, "reused": 0,
    "generated": 499999999, "max_tokens": 999999999, "tok_s": 123456.7,
    "drafts_offered": 999999999, "drafts_accepted": 888888888, "card": 1,
}
WIDE_PROM = (
    "llamacpp:prompt_tokens_total{model=\"wide\"} 999999999\n"
    "llamacpp:prompt_tokens_cached_total{model=\"wide\"} 123456789\n"
    "llamacpp:prompt_seconds_total{model=\"wide\"} 1234.5\n"
    "llamacpp:tokens_predicted_total{model=\"wide\"} 999999999\n"
    "llamacpp:tokens_predicted_seconds_total{model=\"wide\"} 1234.5\n"
    "llamacpp:requests_processing{model=\"wide\"} 2\n"
    "llamacpp:requests_deferred{model=\"wide\"} 99999999\n"
)
WIDE_POOL_ENGINE = {"version": "0.5.7", "quant": "Q4_K_XL", "kv": "int8", "slot_cards": "0,1"}
WIDE_POOL_LIVE = {
    "state": "generating", "phase": "thinking", "prompt_tokens": 999999999,
    "generated": 499999999, "elapsed_s": 9999.9, "tok_s": 123456.7,
    "prefill_tok_s_mean": 777777.7, "slots": {"active": 2}, "queued": 99999999,
}
WIDE_POOL_TOTALS = {
    "requests": 123456789, "prompt": 999999999, "reused": 123456789,
    "prompt_ms": 12345678.9, "written": 999999999, "decode_ms": 12345678.9,
}
WIDE_MAYA_LIVE = {
    "state": "reading", "phase": "reading the prompt", "prompt_read": 111111111,
    "prompt_total": 999999999, "prompt_tokens": 999999999, "prompt_reused": 222222222,
    "generated": 0, "max_tokens": 999999999, "elapsed_s": 9999.9, "tok_s": 123456.7,
    "tok_s_mean": 111111.1, "prefill_tok_s_mean": 777777.7,
}
WIDE_MAYA_REQUEST = {
    "prompt_tokens": 999999999, "reused": 222222222, "prompt_ms": 12345.6,
    "engine_generated": 999999999, "decode_ms": 12345.6, "output_tokens": 999999999,
    "prefill_tok_s": 888888.8, "decode_tok_s": 123456.7,
}
WIDE_MAYA_BODY = {
    "engine": {"model_label": "Wide V4.1", "version": "wide-0.1", "kv": "fp4"},
    "live": WIDE_MAYA_LIVE, "requests": [WIDE_MAYA_REQUEST],
    "totals": {"prompt_tokens": 999999999, "reused": 123456789, "output_tokens": 999999999},
}


class WidePoolServer(HTTPServer):
    model = WIDTH_MODEL
    engine = WIDE_POOL_ENGINE
    slots = [WIDE_SLOT_READ, WIDE_SLOT_GEN]


class WidePoolHandler(StubHandler):
    def do_GET(self):
        self.respond({
            "/health": {"service": "basalt", "status": "ok"},
            "/v1/models": {"data": [{"id": self.server.model, "meta": {"n_ctx": 999999999}}]},
            "/metrics": {"engine": self.server.engine, "live": WIDE_POOL_LIVE,
                         "totals": WIDE_POOL_TOTALS},
            "/slots": self.server.slots,
        })


class WideMayaServer(MayaServer):
    model = WIDTH_MODEL
    slots = [WIDE_SLOT_READ, WIDE_SLOT_GEN]


class WideMayaHandler(MayaHandler):
    def do_GET(self):
        if self.path == "/v1/status":
            self.respond({"/v1/status": {"service": "maya", "model": self.server.model}})
        elif self.path == "/v1/models":
            self.respond({"/v1/models": {"data": [{"id": self.server.model}]}})
        elif self.path == "/slots":
            self.respond({"/slots": self.server.slots})
        else:
            super().do_GET()


class WideLlamaServer(HTTPServer):
    model = WIDTH_MODEL
    metrics = WIDE_PROM
    slots = [WIDE_SLOT_READ, WIDE_SLOT_GEN]


class WideLlamaHandler(StubHandler):
    def do_GET(self):
        self.respond({
            "/health": {"status": "ok"},
            "/v1/models": {"data": [{"id": self.server.model, "meta": {"n_ctx": 999999999}}]},
            "/metrics": self.server.metrics,
            "/slots": self.server.slots,
        })


class LlmStatsWidth80Test(unittest.TestCase):
    """Every visible dashboard line fits 80 columns, even with huge counts and a 60-character model."""
    GPUS_CSV = LlmStatsGpuTest.GPUS_CSV
    UUIDS_CSV = LlmStatsGpuTest.UUIDS_CSV
    setUp = LlmStatsGpuTest.setUp
    fake_proc = LlmStatsGpuTest.fake_proc
    listen = LlmStatsGpuTest.listen
    run_dash = LlmStatsGpuTest.run_dash
    cmdline = LlmStatsPoolTest.cmdline
    POOL = LlmStatsPoolTest.POOL

    def serve(self, handler, server_cls=HTTPServer, attrs=None):
        server = server_cls(("127.0.0.1", 0), handler)
        for k, v in (attrs or {}).items():
            setattr(server, k, v)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def assert_width(self, out):
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout)
        for i, line in enumerate(out.stdout.splitlines()):
            self.assertLessEqual(len(line), 80, line)
            if i:   # only the header (a long model name) may need render()'s last-resort cut: every other
                self.assertFalse(line.endswith("~"), line)   # line has to fit by its own layout

    def test_basalt_pool_frame_fits_80_columns(self):
        port = self.serve(WidePoolHandler, WidePoolServer, {"model": WIDTH_MODEL})
        self.fake_proc({4000: (1, 4000), 4001: (4000, 4000)})
        self.listen(4000)
        self.apps.write_text("4001, GPU-AAAA\n4001, GPU-BBBB\n")
        self.cmdline(4001, self.POOL)
        self.assert_width(self.run_dash(port, "--engine", "basalt", "--gpus", "all"))

    def test_maya_frame_fits_80_columns(self):
        port = self.serve(WideMayaHandler, WideMayaServer,
                          {"model": WIDTH_MODEL, "metrics_body": WIDE_MAYA_BODY,
                           "prometheus": WIDE_PROM})
        self.assert_width(self.run_dash(port, "--engine", "maya", "--gpus", "all"))

    def test_llamacpp_frame_fits_80_columns(self):
        port = self.serve(WideLlamaHandler, WideLlamaServer, {"model": WIDTH_MODEL})
        self.assert_width(self.run_dash(port, "--engine", "llamacpp", "--gpus", "all"))

    def test_long_model_line_is_cut_to_80_columns(self):
        port = self.serve(WideMayaHandler, WideMayaServer,
                          {"model": LONG_MODEL, "metrics_body": WIDE_MAYA_BODY,
                           "prometheus": WIDE_PROM})
        out = self.run_dash(port, "--engine", "maya", "--gpus", "all")
        self.assert_width(out)
        self.assertEqual(len(out.stdout.splitlines()[0]), 80)
        self.assertTrue(out.stdout.splitlines()[0].endswith("~"))

    def test_cannot_reach_line_fits_80_columns(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        out = self.run_dash(port, "--engine", "basalt", "--gpus", "all")
        self.assertEqual(out.returncode, 0, out.stderr)
        line = next(ln for ln in out.stdout.splitlines() if ln.startswith("Cannot reach"))
        self.assertLessEqual(len(line), 80)


if __name__ == "__main__":
    unittest.main()
