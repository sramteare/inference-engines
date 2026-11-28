"""loadtest.py against a stub OpenAI-compatible server (agent-turn mode)."""

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOADTEST = ROOT / "bench" / "loadtest.py"


def load_loadtest():
    import importlib.util
    from importlib.machinery import SourceFileLoader

    loader = SourceFileLoader("loadtest_under_test", str(LOADTEST))
    spec = importlib.util.spec_from_loader("loadtest_under_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


MOD = load_loadtest()


class FakeServer(ThreadingHTTPServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.last_prompt = {}
        self.slots = {}
        self.requests = []
        self.request_count = 0
        self.skip_done_index = None
        self.delays = {}
        self.log = None


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        session_id = self.headers.get("x-session-id", "")
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or 0)
        arrival = time.monotonic()
        server = self.server
        with server.lock:
            prompt_tokens = sum(len((m.get("content") or "").split()) for m in messages)
            previous = server.last_prompt.get(session_id, 0)
            reused = min(previous, prompt_tokens)
            server.last_prompt[session_id] = prompt_tokens
            if session_id not in server.slots:
                server.slots[session_id] = "s%d" % (len(server.slots) + 1)
            slot = server.slots[session_id]
            completion_tokens = min(max_tokens, 40)
            server.request_count += 1
            skip = server.request_count == server.skip_done_index
            delay = server.delays.get(session_id, 0.0)
            record = {
                "session_id": session_id,
                "messages": messages,
                "arrival": arrival,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reused": reused,
                "slot": slot,
            }
            server.requests.append(record)

        if delay:
            time.sleep(delay)

        content = " ".join(["reply"] * completion_tokens)
        ttft = 0.4
        tps = completion_tokens / ttft
        line = (
            f"[server] {slot} done  pp={prompt_tokens}/{reused}c 0.0s  "
            f"tg={completion_tokens} {tps:.1f}t/s acc=73% dl=2.7  "
            f"ttft={ttft:.1f}s  end=length"
        )
        if not skip:
            with server.log_lock:
                server.log.write(line + "\n")
                server.log.flush()

        response = {
            "model": body.get("model") or "stub-model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "length",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        }
        data = json.dumps(response).encode("utf-8")
        record["responded"] = time.monotonic()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def log_message(self, *args):
        pass


class LoadtestTest(unittest.TestCase):
    MODEL = "stub-model"
    LABEL = "t"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_path = os.path.join(self.tmp.name, "server.log")
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.addCleanup(self.log.close)
        self.server = FakeServer(("127.0.0.1", 0), FakeHandler)
        self.server.log = self.log
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        for name, value in (
            ("DONE_WAIT_S", 0.5),
            ("POLL_S", 0.01),
            ("IDLE_POLL_S", 0.01),
            ("IDLE_WAIT_S", 5.0),
        ):
            old = getattr(MOD, name)
            setattr(MOD, name, value)
            self.addCleanup(setattr, MOD, name, old)
        self.port = self.server.server_address[1]

    def target(self, count=2):
        return f"{self.port}:{self.log_path}:{self.MODEL}:{count}"

    def base_args(self, *extra):
        return [
            "--target",
            self.target(),
            "--ctx-tokens",
            "10",
            "--max-tokens",
            "40",
            "--rounds",
            "1",
            "--label",
            self.LABEL,
            *extra,
        ]

    def run_main(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = MOD.main(argv)
        return rc, buf.getvalue()

    def read_json(self, path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def requests_for(self, session_id):
        return sorted(
            [r for r in self.server.requests if r["session_id"] == session_id],
            key=lambda r: r["arrival"],
        )

    def test_existing_mode_unchanged(self):
        out_path = os.path.join(self.tmp.name, "out.json")
        rc, stdout = self.run_main(self.base_args("--json", out_path))
        self.assertEqual(rc, 0, stdout)
        self.assertIn("valid rounds: 1", stdout)
        data = self.read_json(out_path)
        self.assertNotIn("mode", data)
        self.assertNotIn("turns", data)
        for key in (
            "label",
            "ctx_tokens",
            "max_tokens",
            "rounds",
            "targets",
            "round_records",
            "summary",
        ):
            self.assertIn(key, data)
        self.assertTrue(data["round_records"][0]["valid"], stdout)

    def test_turns_mode_chains_messages_and_matches_done_lines(self):
        out_path = os.path.join(self.tmp.name, "out.json")
        rc, stdout = self.run_main(self.base_args("--turns", "3", "--json", out_path))
        self.assertEqual(rc, 0, stdout)
        data = self.read_json(out_path)
        self.assertEqual(data["mode"], "turns")
        self.assertEqual(data["turns"], 3)
        self.assertEqual(data["think_s"], 0.0)
        round_rec = data["round_records"][0]
        self.assertTrue(round_rec["valid"], stdout)
        self.assertEqual(len(round_rec["turns"]), 6)
        self.assertEqual(round_rec["generated_tokens"], 6 * 40)
        self.assertEqual(len(self.server.requests), 6)

        by_session = {}
        for record in self.server.requests:
            by_session.setdefault(record["session_id"], []).append(record)
        self.assertEqual(len(by_session), 2)
        for session_id, records in by_session.items():
            records.sort(key=lambda r: r["arrival"])
            self.assertEqual(len(records), 3)
            for index in range(2):
                previous = records[index]["messages"]
                current = records[index + 1]["messages"]
                self.assertEqual(len(current), len(previous) + 2)
                self.assertEqual(current[: len(previous)], previous)
                self.assertEqual(current[-2]["role"], "assistant")
                self.assertEqual(
                    current[-2]["content"],
                    " ".join(["reply"] * records[index]["completion_tokens"]),
                )
                self.assertEqual(current[-1]["role"], "user")
                self.assertEqual(current[-1]["content"], MOD.FOLLOWUPS[index % 3])

        per_session_turns = {}
        for turn in round_rec["turns"]:
            per_session_turns.setdefault(turn["session"], []).append(turn)
        for turns in per_session_turns.values():
            turns.sort(key=lambda t: t["turn"])
            self.assertEqual(turns[0]["reused_tokens"], 0)
            for index, turn in enumerate(turns):
                self.assertEqual(turn["ttft"], 0.4)
                self.assertEqual(turn["tps"], 100.0)
                self.assertEqual(turn["generated_tokens"], 40)
                if index:
                    self.assertEqual(
                        turn["reused_tokens"],
                        turns[index - 1]["prompt_tokens"],
                    )

    def test_sessions_run_independently(self):
        self.server.delays = {f"{self.LABEL}-s0": 0.4}
        rc, stdout = self.run_main(self.base_args("--turns", "3"))
        self.assertEqual(rc, 0, stdout)
        slow = self.requests_for(f"{self.LABEL}-s0")
        fast = self.requests_for(f"{self.LABEL}-s1")
        self.assertEqual(len(slow), 3)
        self.assertEqual(len(fast), 3)
        self.assertLess(fast[2]["arrival"], slow[1]["arrival"])

    def test_think_time_between_turns(self):
        rc, stdout = self.run_main(self.base_args("--turns", "3", "--think-s", "0.3"))
        self.assertEqual(rc, 0, stdout)
        for session_id in (f"{self.LABEL}-s0", f"{self.LABEL}-s1"):
            records = self.requests_for(session_id)
            self.assertEqual(len(records), 3)
            for previous, current in zip(records, records[1:]):
                self.assertGreaterEqual(current["arrival"] - previous["responded"], 0.3)

    def test_missing_done_line_makes_round_invalid(self):
        self.server.skip_done_index = 1
        rc, stdout = self.run_main(self.base_args("--turns", "2"))
        self.assertEqual(rc, 0, stdout)
        self.assertIn("round 1: INVALID", stdout)
        self.assertIn("INVALID", stdout)

    def test_think_without_turns_is_an_argparse_error(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                MOD.main(self.base_args("--think-s", "0.1"))
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--think-s requires --turns", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
