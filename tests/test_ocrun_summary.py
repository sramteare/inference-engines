"""ocrun-summary: run lines, export metrics, outcome refusals, concurrency.

Runs bin/ocrun-summary as a subprocess against synthetic export JSON built here
(no real session files). Temp folders are plain tempfile.TemporaryDirectory() dirs
(the system temp, cleaned up per test), like tests/test_llm_stats.py.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "bin" / "ocrun-summary"

METRIC_KEYS = (
    "session_id",
    "model_id",
    "steps",
    "finish",
    "tokens_in",
    "tokens_out",
    "max_step_input",
    "tool_calls",
    "tools_before_first_edit",
    "first_edit_step",
    "length_stops",
    "outside_path_cmds",
    "files_edited_n",
    "wall_s",
)


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("OCRUN_")}
    if extra:
        env.update(extra)
    return env


def fake_opencode(tmp, body):
    d = tmp / "fakebin"
    d.mkdir(exist_ok=True)
    script = d / "opencode"
    script.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    script.chmod(0o755)
    return {"PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}


def fixture_export():
    """Five assistant messages: bash, bash, edit + patch, a length stop with reasoning
    only, a stop with text. Every metric worked out by hand:

      steps                  5 assistant messages (msg1..msg5 below)
      finish                 tool-calls x3 (msg1-3), length x1 (msg4), stop x1 (msg5)
      tokens_in              100+200+300+400+500 = 1500
      tokens_out             10+20+30+40+50 = 150
      max_step_input         max(100, 200, 300, 400, 500) = 500
      tool_calls             bash x2 (msg1, msg2), edit x1 (msg3)
      tools_before_first_edit  the edit sits in msg3, the 3rd assistant message;
                             the 2 tool parts of msg1 and msg2 come before it -> 2
      first_edit_step        msg3 is the 3rd assistant message, 0-based index -> 2
      length_stops           msg4: finish=length with only a reasoning part -> 1
      outside_path_cmds      msg2 bash runs `echo hi /tmp/x`, contains /tmp/ -> 1
      files_edited_n         edit filePath a.py + patch files [a.py, b.py]
                             -> 2 distinct paths
      wall_s                 last assistant completed 9000 minus first message
                             (user) created 1000, /1000 -> 8.0
      session_id / model_id  from info.id / info.model.id
    """
    return {
        "info": {"id": "ses_fixture", "model": {"id": "fixture-model"}},
        "messages": [
            {
                "info": {"role": "user", "time": {"created": 1000}},
                "parts": [{"type": "text", "text": "do the thing"}],
            },
            {
                "info": {
                    "role": "assistant",
                    "finish": "tool-calls",
                    "tokens": {"input": 100, "output": 10},
                    "time": {"created": 1100, "completed": 2000},
                },
                "parts": [
                    {
                        "type": "tool",
                        "tool": "bash",
                        "state": {"input": {"command": "ls"}},
                    }
                ],
            },
            {
                "info": {
                    "role": "assistant",
                    "finish": "tool-calls",
                    "tokens": {"input": 200, "output": 20},
                    "time": {"created": 2100, "completed": 3500},
                },
                "parts": [
                    {
                        "type": "tool",
                        "tool": "bash",
                        "state": {"input": {"command": "echo hi /tmp/x"}},
                    }
                ],
            },
            {
                "info": {
                    "role": "assistant",
                    "finish": "tool-calls",
                    "tokens": {"input": 300, "output": 30},
                    "time": {"created": 3600, "completed": 5000},
                },
                "parts": [
                    {
                        "type": "tool",
                        "tool": "edit",
                        "state": {"input": {"filePath": "a.py"}},
                    },
                    {"type": "patch", "files": ["a.py", "b.py"]},
                ],
            },
            {
                "info": {
                    "role": "assistant",
                    "finish": "length",
                    "tokens": {"input": 400, "output": 40},
                    "time": {"created": 5100, "completed": 6000},
                },
                "parts": [{"type": "reasoning", "text": "still thinking"}],
            },
            {
                "info": {
                    "role": "assistant",
                    "finish": "stop",
                    "tokens": {"input": 500, "output": 50},
                    "time": {"created": 6100, "completed": 9000},
                },
                "parts": [{"type": "text", "text": "done"}],
            },
        ],
    }


class OcrunSummaryTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="ocrun-summary-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.runs = self.tmp / "runs.jsonl"
        self.export_file = self.tmp / "export.json"
        self.export_file.write_text(json.dumps(fixture_export()), encoding="utf-8")

    def run_summary(self, *args, extra_env=None, timeout=60):
        return subprocess.run(
            [str(SCRIPT), *args],
            env=clean_env(extra_env),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def record_cmd(self, *, export=None, session_id=None, export_out=None,
                   guards="", opencode=("do the thing",)):
        cmd = [
            "record",
            "--runs-file", str(self.runs),
            "--dir", str(self.tmp),
            "--rc", "0",
            "--started", "1000",
            "--ended", "2000",
            "--try", "1",
            "--resume-n", "0",
            "--base-commit", "abc123",
            "--branch", "main",
            "--guards", guards,
        ]
        if export is not None:
            cmd += ["--export", str(export)]
        if session_id is not None:
            cmd += ["--session-id", session_id]
        if export_out is not None:
            cmd += ["--export-out", str(export_out)]
        cmd += ["--", *opencode]
        return cmd

    def lines(self):
        text = self.runs.read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]


class FixtureMetricsTest(OcrunSummaryTestCase):
    def test_all_metrics(self):
        proc = self.run_summary(*self.record_cmd(export=self.export_file))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["type"], "run")
        self.assertEqual(line["v"], 1)
        datetime.fromisoformat(line["ts"])
        self.assertEqual(line["dir"], str(self.tmp))
        self.assertEqual(line["rc"], 0)
        self.assertEqual(line["started"], 1000)
        self.assertEqual(line["ended"], 2000)
        self.assertEqual(line["try"], 1)
        self.assertEqual(line["resume_n"], 0)
        self.assertEqual(line["base_commit"], "abc123")
        self.assertEqual(line["branch"], "main")
        self.assertEqual(line["export_ok"], True)
        self.assertIsNone(line["export_error"])
        self.assertEqual(line["session_id"], "ses_fixture")
        self.assertEqual(line["model_id"], "fixture-model")
        self.assertEqual(line["steps"], 5)
        self.assertEqual(line["finish"], {"tool-calls": 3, "length": 1, "stop": 1})
        self.assertEqual(line["tokens_in"], 1500)
        self.assertEqual(line["tokens_out"], 150)
        self.assertEqual(line["max_step_input"], 500)
        self.assertEqual(line["tool_calls"], {"bash": 2, "edit": 1})
        self.assertEqual(line["tools_before_first_edit"], 2)
        self.assertEqual(line["first_edit_step"], 2)
        self.assertEqual(line["length_stops"], 1)
        self.assertEqual(line["outside_path_cmds"], 1)
        self.assertEqual(line["files_edited_n"], 2)
        self.assertEqual(line["wall_s"], 8.0)


class PromptHandlingTest(OcrunSummaryTestCase):
    def test_prompt_text_never_stored(self):
        secret = "SECRET PROMPT 42: rewrite everything now"
        proc = self.run_summary(
            *self.record_cmd(export=self.export_file, opencode=["-m", "m1", secret])
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(secret, self.runs.read_text(encoding="utf-8"))
        (line,) = self.lines()
        self.assertEqual(
            line["prompt_sha256"], hashlib.sha256(secret.encode("utf-8")).hexdigest()
        )
        self.assertEqual(line["prompt_chars"], len(secret))
        self.assertEqual(line["model"], "m1")

    def test_opencode_flags_parsed(self):
        proc = self.run_summary(
            *self.record_cmd(
                export=self.export_file,
                opencode=[
                    "--model", "mx", "--variant", "vx", "--title", "T t",
                    "-s", "ses_old", "--dir", "/elsewhere", "the prompt",
                ],
            )
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["model"], "mx")
        self.assertEqual(line["variant"], "vx")
        self.assertEqual(line["title"], "T t")
        self.assertEqual(line["resumed_from"], "ses_old")
        self.assertEqual(line["dir"], str(self.tmp))
        self.assertEqual(line["prompt_chars"], len("the prompt"))

    def test_other_value_opts_are_not_the_prompt(self):
        # Values of other `opencode run` value-taking options must be skipped,
        # not mistaken for the prompt (the last non-flag word wins otherwise).
        proc = self.run_summary(
            *self.record_cmd(
                export=self.export_file,
                opencode=[
                    "-m", "a", "the prompt", "--format", "json",
                    "--agent", "build", "-f", "notes.md", "--file", "extra.py",
                    "--port", "4040", "--attach", "ses_at", "--log-level", "DEBUG",
                    "--variant", "vx", "--title", "T",
                ],
            )
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["prompt_chars"], len("the prompt"))
        self.assertEqual(
            line["prompt_sha256"], hashlib.sha256(b"the prompt").hexdigest()
        )
        self.assertEqual(line["model"], "a")
        self.assertEqual(line["variant"], "vx")
        self.assertEqual(line["title"], "T")
        proc = self.run_summary(
            *self.record_cmd(
                export=self.export_file,
                opencode=["--format=json", "--log-level=DEBUG", "the prompt"],
            )
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.lines()[-1]["prompt_chars"], len("the prompt"))

    def test_dir_falls_back_to_opencode_arg(self):
        cmd = [
            "record", "--runs-file", str(self.runs), "--rc", "0",
            "--export", str(self.export_file), "--", "--dir", "/elsewhere", "p",
        ]
        proc = self.run_summary(*cmd)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["dir"], "/elsewhere")


class GuardsTest(OcrunSummaryTestCase):
    def test_valid_invalid_split(self):
        proc = self.run_summary(
            *self.record_cmd(export=self.export_file, guards="P01, P07 x9 P1")
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["guards"], ["P01", "P07"])
        self.assertEqual(line["guards_invalid"], ["x9", "P1"])


class ExportFailureTest(OcrunSummaryTestCase):
    def test_export_exits_1(self):
        env = fake_opencode(self.tmp, "exit 1")
        out = self.tmp / "out.json"
        proc = self.run_summary(
            *self.record_cmd(session_id="ses_x", export_out=out), extra_env=env
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["export_ok"], False)
        self.assertIn("exited 1", line["export_error"])
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)

    def test_export_timeout(self):
        env = fake_opencode(self.tmp, "exec sleep 30")
        out = self.tmp / "out.json"
        proc = self.run_summary(
            *self.record_cmd(session_id="ses_x", export_out=out),
            extra_env={**env, "OCRUN_SUMMARY_EXPORT_TIMEOUT": "2"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["export_ok"], False)
        self.assertIn("timed out", line["export_error"])
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)

    def test_bad_timeout_env_falls_back_to_120(self):
        # An unparsable or non-positive OCRUN_SUMMARY_EXPORT_TIMEOUT must not stop
        # the run line from being written; the default 120 s timeout is used.
        env = fake_opencode(self.tmp, "exit 1")
        out = self.tmp / "out.json"
        for bad in ("abc", "0", "-5"):
            proc = self.run_summary(
                *self.record_cmd(session_id="ses_x", export_out=out),
                extra_env={**env, "OCRUN_SUMMARY_EXPORT_TIMEOUT": bad},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(self.runs.exists(), f"no line written for timeout={bad}")
            line = self.lines()[-1]
            self.assertEqual(line["export_ok"], False)
            self.assertIn("exited 1", line["export_error"])
            for key in METRIC_KEYS:
                self.assertIsNone(line[key], key)


class NoSessionTest(OcrunSummaryTestCase):
    def test_no_export_options_writes_line(self):
        proc = self.run_summary(*self.record_cmd())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["type"], "run")
        self.assertEqual(line["export_ok"], False)
        self.assertEqual(line["export_error"], "no session id")
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)

    def test_empty_session_id_with_export_out_writes_line(self):
        out = self.tmp / "out.json"
        proc = self.run_summary(*self.record_cmd(session_id="", export_out=out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["type"], "run")
        self.assertEqual(line["export_ok"], False)
        self.assertEqual(line["export_error"], "no session id")
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)
        self.assertFalse(out.exists())

    def test_session_id_without_export_out_writes_line(self):
        # --session-id without --export-out is not a usage error: the line is
        # written as if there were no export file at all.
        proc = self.run_summary(*self.record_cmd(session_id="ses_x"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["type"], "run")
        self.assertEqual(line["export_ok"], False)
        self.assertEqual(line["export_error"], "no --export-out for the export")
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)


class BigExportTest(OcrunSummaryTestCase):
    def test_export_stdout_goes_straight_to_the_file(self):
        # 300000 bytes of valid JSON; an opencode piping its stdout through a snap
        # wrapper would be cut at 131072, so the file must hold all of it. The fake
        # refuses to run with stdout on a pipe (it exits 3 unless fd 1 is a regular
        # file), so a run_export that pipes stdout and copies it into the file fails.
        body = """[ -f /proc/self/fd/1 ] || exit 3
python3 - <<'PYEOF'
import sys
s = '{"info": {"id": "ses_big", "model": {"id": "big"}}}'
sys.stdout.write(s + " " * (300000 - len(s)))
PYEOF"""
        env = fake_opencode(self.tmp, body)
        out = self.tmp / "out.json"
        proc = self.run_summary(
            *self.record_cmd(session_id="ses_big", export_out=out), extra_env=env
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(out.stat().st_size, 300000)
        self.assertEqual(
            json.loads(out.read_text(encoding="utf-8"))["info"]["id"], "ses_big"
        )
        (line,) = self.lines()
        self.assertEqual(line["export_ok"], True)
        self.assertEqual(line["session_id"], "ses_big")
        self.assertEqual(line["model_id"], "big")


class OutcomeTest(OcrunSummaryTestCase):
    def test_outcome_and_refusal(self):
        proc = self.run_summary(*self.record_cmd(export=self.export_file))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "ses_fixture", "--result", "pass",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "ses_fixture", "--result", "fail",
            "--record", "R-1", "--note", "bad test",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = self.lines()
        self.assertEqual(len(lines), 3)
        out = lines[1]
        self.assertEqual(out["type"], "outcome")
        self.assertEqual(out["v"], 1)
        datetime.fromisoformat(out["ts"])
        self.assertEqual(out["session_id"], "ses_fixture")
        self.assertEqual(out["result"], "pass")
        self.assertIsNone(out["record"])
        self.assertIsNone(out["note"])
        self.assertEqual(lines[2]["result"], "fail")
        self.assertEqual(lines[2]["record"], "R-1")
        self.assertEqual(lines[2]["note"], "bad test")
        before = self.runs.read_bytes()
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "ses_nope", "--result", "pass",
        )
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(self.runs.read_bytes(), before)
        self.assertEqual(len(self.lines()), 3)

    def test_outcome_usage_errors(self):
        proc = self.run_summary(*self.record_cmd(export=self.export_file))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "nope_1", "--result", "pass",
        )
        self.assertEqual(proc.returncode, 2)
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "ses_fixture", "--result", "fail",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(len(self.lines()), 1)

    def test_outcome_skips_non_object_lines(self):
        # Valid JSON lines that are not objects (a list, a string, a number)
        # must be skipped like unparsable ones, not crash the scan.
        self.runs.write_text("[1]\n\"text\"\n42\n", encoding="utf-8")
        proc = self.run_summary(*self.record_cmd(export=self.export_file))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.run_summary(
            "outcome", "--runs-file", str(self.runs),
            "--session", "ses_fixture", "--result", "pass",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = self.lines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[0], [1])
        self.assertEqual(lines[1], "text")
        self.assertEqual(lines[2], 42)
        self.assertEqual(lines[3]["type"], "run")
        self.assertEqual(lines[4]["type"], "outcome")
        self.assertEqual(lines[4]["session_id"], "ses_fixture")


class LockTest(OcrunSummaryTestCase):
    def test_record_waits_for_a_held_lock(self):
        # Small lines are atomic with O_APPEND even without a lock, so appending
        # 20 lines cannot prove the flock works. Hold an exclusive flock on the
        # runs file, start record: it must not write (or exit) until the lock is
        # released, then its line must appear.
        fh = open(self.runs, "a+", encoding="utf-8")
        self.addCleanup(fh.close)
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        cmd = [
            str(SCRIPT), "record", "--runs-file", str(self.runs),
            "--dir", str(self.tmp), "--rc", "0", "--try", "7", "--", "p",
        ]
        proc = subprocess.Popen(
            cmd, env=clean_env(),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(1)
        self.assertEqual(
            proc.poll(), None, "record exited while the lock was held"
        )
        self.assertEqual(self.runs.read_text(encoding="utf-8"), "")
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        stdout, stderr = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, stderr)
        (line,) = self.lines()
        self.assertEqual(line["type"], "run")
        self.assertEqual(line["try"], 7)
        self.assertEqual(line["export_error"], "no session id")


class RunsFileAndUsageTest(OcrunSummaryTestCase):
    def test_runs_file_env_default_creates_parents(self):
        nested = self.tmp / "a" / "b" / "runs.jsonl"
        cmd = [
            "record", "--dir", str(self.tmp), "--rc", "0",
            "--export", str(self.export_file), "--", "p",
        ]
        proc = self.run_summary(*cmd, extra_env={"OCRUN_RUNS_FILE": str(nested)})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(nested.exists())
        self.assertEqual(len(self.read_lines(nested)), 1)

    def read_lines(self, path):
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_bad_usage_exits_2(self):
        proc = self.run_summary(
            "record", "--dir", str(self.tmp),
            "--export", str(self.export_file), "--", "p",
        )
        self.assertEqual(proc.returncode, 2)
        proc = self.run_summary(
            "record", "--runs-file", str(self.runs), "--dir", str(self.tmp),
            "--rc", "0", "--export", str(self.export_file), "p",
        )
        self.assertEqual(proc.returncode, 2)

    def test_missing_export_file_still_writes_a_line(self):
        proc = self.run_summary(*self.record_cmd(export=self.tmp / "nope.json"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (line,) = self.lines()
        self.assertEqual(line["export_ok"], False)
        self.assertTrue(line["export_error"])
        for key in METRIC_KEYS:
            self.assertIsNone(line[key], key)


if __name__ == "__main__":
    unittest.main()