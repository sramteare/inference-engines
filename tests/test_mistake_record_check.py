"""mistake-record-check against small temp datasets."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "bin" / "mistake-record-check"

ENV = {k: v for k, v in os.environ.items() if k != "MISTAKE_DATASET"}
ENV["PYTHONIOENCODING"] = "utf-8"

VALID_ID = "20251219-1706-ab12"
OTHER_ID = "20251219-1707-cd34"
BRIEF_REL = "briefs/b1.md"
EXPORT_REL = "exports/ses_abc123.json"
BRIEF_TEXT = "Never edit files outside the worktree.\n\nSecond paragraph here.\n"
EXPORT = {
    "messages": [
        {"info": {"id": "msg_aaa"}, "parts": [{"id": "prt_111"}, {"id": "prt_222"}]},
        {"info": {"id": "msg_bbb"}, "parts": [{"id": "prt_333"}]},
    ]
}


def make_record(**overrides):
    rec = {
        "schema_version": 2,
        "id": VALID_ID,
        "when": "2025-12-19T17:06:00+00:00",
        "project": "engines",
        "repo": "engines",
        "base_commit": "0123456789abcdef0123456789abcdef01234567",
        "model": {
            "alias": "opus",
            "pack": "default",
            "engine": "llama.cpp",
            "effort": "high",
            "sampling": {"temperature": 0.2},
            "context": 32768,
            "output_cap": 4096,
        },
        "session": {"id": "ses_abc123", "export": EXPORT_REL},
        "prompt": {"brief": BRIEF_REL},
        "pattern_id": "P01",
        "pattern": "Edited a file outside the dataset",
        "cause": "instruction",
        "guard_in_brief": {"present": True, "quote": "Never edit files outside the worktree."},
        "turn": {"message_id": "msg_aaa", "part_id": "prt_111", "summary": "Edited outside the worktree"},
        "wrong_action": "Edited outside the worktree",
        "counterfactual": "Stopped and asked first",
        "check_cmd": "git status",
        "severity": "high",
        "signal": "the user complained",
        "rejected": {"option": "edit anyway"},
        "chosen": {"option": "ask first"},
        "feedback": "ask first next time",
        "critique": "the brief already said not to",
    }
    rec.update(overrides)
    return rec


def build_dataset(root):
    ds = root / "dataset"
    (ds / "artifacts" / VALID_ID).mkdir(parents=True)
    (ds / "briefs").mkdir(parents=True)
    (ds / "briefs" / "b1.md").write_text(BRIEF_TEXT, encoding="utf-8")
    (ds / "exports").mkdir(parents=True)
    (ds / "exports" / "ses_abc123.json").write_text(json.dumps(EXPORT), encoding="utf-8")
    patterns = {"patterns": [{"id": f"P0{i}", "name": f"pattern {i}"} for i in (1, 2, 3)]}
    (ds / "patterns.json").write_text(json.dumps(patterns), encoding="utf-8")
    (ds / "records.jsonl").write_text("", encoding="utf-8")
    return ds


class MistakeRecordCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="mistake-record-check-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ds = build_dataset(self.root)
        self.records = self.ds / "records.jsonl"

    def run_cli(self, *args, env_extra=None):
        env = dict(ENV)
        if env_extra:
            env.update(env_extra)
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True, encoding="utf-8", env=env, timeout=120)

    def run_check(self):
        return self.run_cli("check", "--dataset", str(self.ds))

    def append_record(self, rec, raw=None):
        src = self.root / "incoming.json"
        src.write_text(raw if raw is not None else json.dumps(rec, ensure_ascii=False),
                       encoding="utf-8")
        return self.run_cli("append", str(src), "--dataset", str(self.ds))

    def write_records(self, *items, raw=None):
        if raw is not None:
            self.records.write_text(raw, encoding="utf-8")
            return
        lines = [item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                 for item in items]
        self.records.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    def test_valid_record_passes_check(self):
        self.write_records(make_record())
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("1 records: 1 v2 ok, 0 with errors, 0 legacy (not validated)", proc.stdout)

    def test_empty_records_passes_check(self):
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("0 records: 0 v2 ok, 0 with errors, 0 legacy (not validated)", proc.stdout)

    def test_optional_keys_ok(self):
        self.write_records(make_record(context={"k": "v"}, note="fine"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_append_valid_record(self):
        rec = make_record()
        proc = self.append_record(rec)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn(f"appended {VALID_ID}", proc.stdout)
        self.assertEqual(self.records.read_text(encoding="utf-8"),
                         json.dumps(rec, ensure_ascii=False) + "\n")

    def test_append_without_trailing_newline(self):
        (self.ds / "artifacts" / OTHER_ID).mkdir(parents=True)
        first = make_record()
        self.records.write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")
        second = make_record(id=OTHER_ID)
        proc = self.append_record(second)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        expected = (json.dumps(first, ensure_ascii=False) + "\n"
                    + json.dumps(second, ensure_ascii=False) + "\n")
        self.assertEqual(self.records.read_text(encoding="utf-8"), expected)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("2 records: 2 v2 ok, 0 with errors, 0 legacy (not validated)", proc.stdout)

    def test_missing_required_key(self):
        rec = make_record()
        del rec["cause"]
        self.write_records(rec)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"line 1 {VALID_ID}: cause: missing required key", proc.stdout)

    def test_unknown_key(self):
        rec = make_record()
        rec["bogus"] = 1
        self.write_records(rec)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"line 1 {VALID_ID}: bogus: unknown key", proc.stdout)

    def test_bad_id_pattern(self):
        self.write_records(make_record(id="not-an-id"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("line 1 not-an-id: id: must match", proc.stdout)

    def test_id_without_artifacts_folder(self):
        self.write_records(make_record(id=OTHER_ID))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"line 1 {OTHER_ID}: id: no artifacts/{OTHER_ID}/ folder", proc.stdout)

    def test_duplicate_id(self):
        self.write_records(make_record(), make_record())
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"line 2 {VALID_ID}: id: duplicate id", proc.stdout)
        self.assertIn("2 records: 1 v2 ok, 1 with errors, 0 legacy (not validated)", proc.stdout)

    def test_append_duplicate_id_leaves_file_unchanged(self):
        self.write_records(make_record())
        before = self.records.read_bytes()
        proc = self.append_record(make_record())
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("id: duplicate id", proc.stdout)
        self.assertEqual(self.records.read_bytes(), before)

    def test_when_without_offset(self):
        self.write_records(make_record(when="2025-12-19T17:06:00"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("when: must carry a UTC offset", proc.stdout)

    def test_model_as_string(self):
        self.write_records(make_record(model="opus"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("model: must be an object", proc.stdout)

    def test_model_output_cap_zero(self):
        rec = make_record()
        rec["model"]["output_cap"] = 0
        self.write_records(rec)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("model.output_cap: must be a positive integer", proc.stdout)

    def test_absolute_and_home_paths(self):
        self.write_records(make_record(prompt={"brief": "/abs/brief.md"},
                                       session={"id": "ses_abc123", "export": "~/x.json"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("prompt.brief: must not be an absolute path", proc.stdout)
        self.assertIn("session.export: must not start with ~", proc.stdout)

    def test_dotdot_path_escape(self):
        self.write_records(make_record(prompt={"brief": "../../outside.md"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("prompt.brief: path escapes the dataset directory", proc.stdout)

    def test_missing_path_file(self):
        self.write_records(make_record(prompt={"brief": "briefs/nope.md"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("prompt.brief: file does not exist", proc.stdout)

    def test_unknown_pattern_id(self):
        self.write_records(make_record(pattern_id="P99"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("pattern_id:", proc.stdout)

    def test_new_pattern_id_ok(self):
        self.write_records(make_record(pattern_id="new"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_bad_cause(self):
        self.write_records(make_record(cause="magic"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("cause: must be one of", proc.stdout)

    def test_bad_severity(self):
        self.write_records(make_record(severity="critical"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("severity: must be one of", proc.stdout)

    def test_guard_quote_not_in_brief(self):
        self.write_records(make_record(guard_in_brief={"present": True, "quote": "Not in the brief at all."}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("guard_in_brief.quote: does not occur in the brief", proc.stdout)

    def test_guard_quote_whitespace_collapsed(self):
        (self.ds / "briefs" / "b1.md").write_text(
            "Never edit  files\noutside   the worktree.", encoding="utf-8")
        self.write_records(make_record(guard_in_brief={"present": True,
                                                       "quote": "Never edit files outside the worktree."}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_guard_present_false_with_quote(self):
        ok = make_record(guard_in_brief={"present": False, "quote": ""})
        bad = make_record(guard_in_brief={"present": False, "quote": "leftover"})
        self.write_records(ok, bad)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn('guard_in_brief.quote: must be "" when present is false', proc.stdout)
        self.assertIn("2 records: 1 v2 ok, 1 with errors, 0 legacy (not validated)", proc.stdout)

    def test_turn_message_missing(self):
        self.write_records(make_record(turn={"message_id": "msg_zzz", "part_id": "prt_111",
                                             "summary": "x"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("turn.message_id: message not in export", proc.stdout)

    def test_turn_part_missing(self):
        self.write_records(make_record(turn={"message_id": "msg_bbb", "part_id": "prt_111",
                                             "summary": "x"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("turn.part_id: part not in that message", proc.stdout)

    def test_counterfactual_equals_wrong_action(self):
        self.write_records(make_record(counterfactual="Edited outside the worktree"))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("counterfactual: must differ from wrong_action", proc.stdout)

    def test_check_cmd_missing(self):
        rec = make_record()
        del rec["check_cmd"]
        self.write_records(rec)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("check_cmd: missing required key", proc.stdout)

    def test_check_cmd_null_ok(self):
        self.write_records(make_record(check_cmd=None))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_reports_all_errors_of_a_record(self):
        rec = make_record(severity="critical")
        del rec["cause"]
        rec["bogus"] = 1
        rec["when"] = "yesterday"
        self.write_records(rec)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        for fragment in ("cause: missing required key", "bogus: unknown key",
                         "severity: must be one of", "when: is not valid ISO 8601"):
            self.assertIn(fragment, proc.stdout)
        self.assertIn("1 records: 0 v2 ok, 1 with errors, 0 legacy (not validated)", proc.stdout)

    def test_malformed_and_non_object_lines(self):
        self.write_records(raw='{"schema_version": 2\n[1, 2]\n' + json.dumps(make_record()) + "\n")
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("line 1 ?: json: not valid JSON", proc.stdout)
        self.assertIn("line 2 ?: json: not a JSON object", proc.stdout)
        self.assertIn("3 records: 1 v2 ok, 2 with errors, 0 legacy (not validated)", proc.stdout)

    def test_legacy_lines_counted_not_validated(self):
        self.write_records('{"id": "legacy-thing", "cause": 5}', make_record())
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("2 records: 1 v2 ok, 0 with errors, 1 legacy (not validated)", proc.stdout)

    def test_check_reports_v2_duplicate_of_legacy_id(self):
        self.write_records('{"id": "' + VALID_ID + '", "cause": 5}', make_record())
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"line 2 {VALID_ID}: id: duplicate id", proc.stdout)
        self.assertIn("2 records: 0 v2 ok, 1 with errors, 1 legacy (not validated)", proc.stdout)

    def test_append_rejects_id_held_only_by_legacy_line(self):
        self.write_records('{"id": "' + VALID_ID + '", "cause": 5}')
        before = self.records.read_bytes()
        proc = self.append_record(make_record())
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("id: duplicate id", proc.stdout)
        self.assertEqual(self.records.read_bytes(), before)

    def test_schema_version_other_than_2(self):
        self.write_records(make_record(schema_version=3))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("schema_version: must be 2", proc.stdout)
        self.assertNotIn("missing required key", proc.stdout)

    def test_append_rejects_bad_schema_version(self):
        self.write_records(make_record(id=OTHER_ID))
        before = self.records.read_bytes()
        for version in (3, "2", True):
            proc = self.append_record(make_record(schema_version=version))
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("schema_version: must be 2", proc.stdout)
            self.assertEqual(self.records.read_bytes(), before)

    def test_append_bad_record_leaves_file_unchanged(self):
        self.write_records(make_record())
        before = self.records.read_bytes()
        proc = self.append_record(make_record(cause="magic"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("cause: must be one of", proc.stdout)
        self.assertEqual(self.records.read_bytes(), before)

    def test_append_malformed_file(self):
        proc = self.append_record(None, raw="{not json")
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("not valid JSON", proc.stdout)

    def test_append_missing_file_exit_2(self):
        proc = self.run_cli("append", str(self.root / "nope.json"), "--dataset", str(self.ds))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_no_dataset_exit_2(self):
        proc = self.run_cli("check")
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("MISTAKE_DATASET", proc.stderr)

    def test_dataset_from_environment(self):
        proc = self.run_cli("check", env_extra={"MISTAKE_DATASET": str(self.ds)})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_missing_records_jsonl_exit_2(self):
        empty = self.root / "empty"
        empty.mkdir()
        proc = self.run_cli("check", "--dataset", str(empty))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("records.jsonl", proc.stderr)

    def test_missing_patterns_json_exit_2(self):
        ds = self.root / "partial"
        ds.mkdir()
        (ds / "records.jsonl").write_text("", encoding="utf-8")
        proc = self.run_cli("check", "--dataset", str(ds))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("patterns.json", proc.stderr)

    def test_append_record_with_u2028_in_note(self):
        rec = make_record(note="before\u2028after")
        proc = self.append_record(rec)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        before = self.records.read_bytes()
        proc = self.append_record(rec)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("id: duplicate id", proc.stdout)
        self.assertEqual(self.records.read_bytes(), before)

    def test_guard_quote_whitespace_only_rejected(self):
        self.write_records(make_record(guard_in_brief={"present": True, "quote": "   "}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("guard_in_brief.quote: must be non-empty when present is true",
                      proc.stdout)

    def test_nul_byte_in_path_field(self):
        self.write_records(make_record(prompt={"brief": "b\u0000.md"}))
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("prompt.brief: must not contain a NUL byte", proc.stdout)

    def test_check_reports_invalid_utf8_line(self):
        good = json.dumps(make_record(), ensure_ascii=False) + "\n"
        self.records.write_bytes(good.encode("utf-8") + b"\x80broken\n")
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("line 2 ?: json: not valid UTF-8", proc.stdout)
        self.assertIn("2 records: 1 v2 ok, 1 with errors, 0 legacy (not validated)",
                      proc.stdout)

    def test_append_refuses_invalid_utf8_line(self):
        self.records.write_bytes(b"\x80broken\n")
        before = self.records.read_bytes()
        proc = self.append_record(make_record())
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("line 1 ?: json: not valid UTF-8", proc.stdout)
        self.assertEqual(self.records.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()