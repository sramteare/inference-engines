"""Tests for the Flowtilla swap-history functions in bin/llm-stats (T-B swap history, r1).

Flowtilla writes every model load/unload as JSON lines to daily swaps.YYYY-MM-DD.jsonl files.
swap_events_dir() finds that directory, swap_history() reads the newest ops out of it (pairing
start/end), swap_history_text() renders the newest op as one short line for the dashboard Swap row.
"""
import datetime
import importlib.util
import json
import os
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "bin" / "llm-stats"
FIXTURE = HERE / "data" / "router" / "swaps-sample.jsonl"
UTC = datetime.timezone.utc


def load_stats_module():
    """Exec bin/llm-stats in-process the way load_stats_module() in tests/test_llm_stats.py does, minus
    configure(): module level only defines, so importing runs nothing (no parsing, fetching or printing)."""
    loader = SourceFileLoader("llm_stats_swaps_under_test", str(SCRIPT))
    spec = importlib.util.spec_from_loader("llm_stats_swaps_under_test", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


MOD = load_stats_module()


def epoch(iso):
    return datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def jline(**fields):
    return json.dumps(fields)


def fixture_lines(*numbers):
    lines = FIXTURE.read_text().splitlines()
    return [lines[n - 1] for n in numbers]


def op(at, kind, model, cards, for_model: str | None = None,
       duration_s: float | str | bool | None = 5.0, result: str | None = "ok", running=False):
    # duration_s/result may be None for ops whose end has not been seen yet; the sanitizing tests
    # pass wrong types on purpose - they must never reach a display function
    return {"at": at, "kind": kind, "model": model, "cards": cards, "for": for_model,
            "duration_s": duration_s, "result": result, "running": running}


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write_day(self, lines, name="swaps.2026-12-20.jsonl"):
        (self.dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


class SwapEventsDirTests(TempDirCase):
    def _live_env(self, home, content):
        state = home / ".local" / "state" / "flowtilla-live"
        state.mkdir(parents=True)
        (state / "live.env").write_text(content, encoding="utf-8")

    def test_env_var_wins(self):
        self._live_env(self.dir, 'FLOWTILLA_EVENTS_DIR="/from-live-env"\n')
        (self.dir / ".local" / "state" / "flowtilla-live" / "events").mkdir()
        got = MOD.swap_events_dir(env={"FLOWTILLA_EVENTS_DIR": "/from-env"}, home=self.dir)
        self.assertEqual(got, Path("/from-env"))

    def test_os_environ_used_when_env_is_none(self):
        with mock.patch.dict(os.environ, {"FLOWTILLA_EVENTS_DIR": "/from-os"}, clear=False):
            got = MOD.swap_events_dir(home=self.dir)
        self.assertEqual(got, Path("/from-os"))

    def test_live_env_line_used_when_env_unset(self):
        self._live_env(self.dir, "# managed by flowtilla\n\nFLOWTILLA_EVENTS_DIR='/quoted/path'\n")
        got = MOD.swap_events_dir(env={}, home=self.dir)
        self.assertEqual(got, Path("/quoted/path"))

    def test_default_dir_only_when_it_exists(self):
        (self.dir / ".local" / "state" / "flowtilla-live" / "events").mkdir(parents=True)
        self.assertEqual(MOD.swap_events_dir(env={}, home=self.dir),
                         self.dir / ".local" / "state" / "flowtilla-live" / "events")
        bare = self.dir / "bare"
        bare.mkdir()
        self.assertIsNone(MOD.swap_events_dir(env={}, home=bare))

    def test_live_env_without_line_falls_through_to_default(self):
        self._live_env(self.dir, "# nothing configured here\n")
        (self.dir / ".local" / "state" / "flowtilla-live" / "events").mkdir()
        self.assertEqual(MOD.swap_events_dir(env={}, home=self.dir),
                         self.dir / ".local" / "state" / "flowtilla-live" / "events")


class SwapHistoryTests(TempDirCase):
    def test_pairs_start_and_end_newest_first(self):
        self.write_day(fixture_lines(*range(1, 17)))
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 8)
        self.assertTrue(all(o["running"] is False for o in ops))
        self.assertEqual(ops[0]["at"], epoch("2026-12-20T03:53:04.507017Z"))
        self.assertEqual(ops[0]["kind"], "load")
        self.assertEqual(ops[0]["model"], "qwen4-35b-a3b")
        self.assertEqual(ops[0]["cards"], (0,))
        self.assertIsNone(ops[0]["for"])
        self.assertEqual(ops[0]["duration_s"], 14.054004651)
        self.assertEqual(ops[0]["result"], "ok")
        self.assertEqual(ops[1]["kind"], "unload")
        self.assertEqual(ops[1]["model"], "muse-glimmer-1.5")
        self.assertEqual(ops[1]["for"], "qwen4-35b-a3b")
        self.assertEqual(ops[4]["at"], epoch("2026-12-20T03:49:42.669218Z"))
        self.assertEqual(ops[4]["model"], "deepseek-v4.1-flash")
        self.assertEqual(ops[4]["cards"], (0, 1))
        self.assertEqual(ops[4]["for"], "muse-glimmer-1.5")
        self.assertEqual(ops[4]["duration_s"], 5.303481658)
        self.assertEqual(ops[7]["at"], epoch("2026-12-19T02:07:05.107602Z"))
        self.assertEqual(ops[7]["result"], "failed")
        self.assertEqual(ops[7]["duration_s"], 29.705487337)

    def test_limit_caps_results(self):
        self.write_day(fixture_lines(*range(1, 17)))
        ops = MOD.swap_history(self.dir, limit=3)
        self.assertEqual([o["model"] for o in ops],
                         ["qwen4-35b-a3b", "muse-glimmer-1.5", "deepseek-v4.1-flash"])

    def test_newest_file_with_enough_ops_does_not_read_previous(self):
        self.write_day(fixture_lines(13, 14, 15, 16), name="swaps.2026-12-20.jsonl")
        self.write_day(fixture_lines(1, 2), name="swaps.2026-12-19.jsonl")
        ops = MOD.swap_history(self.dir, limit=2)
        self.assertEqual([o["model"] for o in ops], ["qwen4-35b-a3b", "muse-glimmer-1.5"])

    def test_previous_day_file_when_newest_has_too_few(self):
        self.write_day(fixture_lines(15, 16), name="swaps.2026-12-21.jsonl")
        self.write_day(fixture_lines(1, 2, 3, 4, 5, 6, 7, 8), name="swaps.2026-12-20.jsonl")
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 5)
        self.assertEqual(ops[0]["model"], "qwen4-35b-a3b")     # from the 12-21 file, newest first
        self.assertEqual(ops[1]["model"], "deepseek-v4.1-flash")
        self.assertEqual(ops[1]["kind"], "unload")
        self.assertEqual(ops[-1]["result"], "failed")          # the 12-19 failure ends the list

    def test_malformed_and_non_dict_lines_skipped(self):
        self.write_day([
            "not json at all",
            "[1, 2, 3]",
            '"just a string"',
            jline(event="start", op=1, kind="load", model="m", replica=1, cards="0"),
            jline(timestamp="not-a-time", event="start", op=1, kind="load", model="m", replica=1, cards="0"),
            jline(timestamp="2026-12-20T03:53:03Z", event="start", op=2, kind="load",
                  model="m", replica=1, cards="x,y"),
            jline(timestamp="2026-12-20T03:53:03Z", event="start", op=3, kind="load",
                  model="m", replica=1, cards="0"),
            jline(timestamp="2026-12-20T03:53:09Z", event="end", op=3, kind="load",
                  model="m", replica=1, cards="0", duration_s=6.0, result="ok"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0]["model"], "m")
        self.assertEqual(ops[0]["cards"], (0,))
        self.assertEqual(ops[0]["at"], epoch("2026-12-20T03:53:03Z"))
        self.assertEqual(ops[0]["duration_s"], 6.0)

    def test_running_op_is_newest_when_start_has_no_end(self):
        self.write_day(fixture_lines(15))
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 1)
        self.assertTrue(ops[0]["running"])
        self.assertEqual(ops[0]["at"], epoch("2026-12-20T03:53:04.507017Z"))
        self.assertEqual(ops[0]["kind"], "load")
        self.assertEqual(ops[0]["model"], "qwen4-35b-a3b")
        self.assertEqual(ops[0]["cards"], (0,))
        self.assertIsNone(ops[0]["for"])
        self.assertIsNone(ops[0]["duration_s"])
        self.assertIsNone(ops[0]["result"])

    def test_only_newest_unmatched_start_survives_running(self):
        self.write_day([
            jline(timestamp="2026-12-20T03:00:00Z", event="start", op=1, kind="load",
                  model="alpha", replica=1, cards="0", for_model="-"),
            jline(timestamp="2026-12-20T03:10:00Z", event="start", op=2, kind="load",
                  model="beta", replica=1, cards="1", for_model="-"),
            jline(timestamp="2026-12-20T03:10:30Z", event="end", op=2, kind="load",
                  model="beta", replica=1, cards="1", for_model="-", duration_s=30.0, result="ok"),
            jline(timestamp="2026-12-20T03:20:00Z", event="start", op=3, kind="unload",
                  model="gamma", replica=1, cards="0", for_model="-"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["gamma", "beta"])
        self.assertTrue(ops[0]["running"])
        self.assertEqual(ops[0]["at"], epoch("2026-12-20T03:20:00Z"))
        self.assertFalse(ops[1]["running"])

    def test_unmatched_end_stands_alone(self):
        self.write_day(fixture_lines(16))
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0]["at"], epoch("2026-12-20T03:53:18.560954Z"))
        self.assertFalse(ops[0]["running"])
        self.assertEqual(ops[0]["model"], "qwen4-35b-a3b")
        self.assertEqual(ops[0]["duration_s"], 14.054004651)
        self.assertEqual(ops[0]["result"], "ok")

    def test_restart_drops_open_starts_from_before(self):
        # op numbers reset when the router restarts: a line whose op is lower than the previous
        # line's op means a restart, and opens from before the restart can never end -> dropped
        self.write_day([
            jline(timestamp="2026-12-20T03:00:00Z", event="start", op=7, kind="load",
                  model="old-router", replica=1, cards="0", for_model="-"),
            jline(timestamp="2026-12-20T03:01:00Z", event="start", op=2, kind="load",
                  model="new-router", replica=1, cards="1", for_model="-"),
            jline(timestamp="2026-12-20T03:01:30Z", event="end", op=2, kind="load",
                  model="new-router", replica=1, cards="1", for_model="-", duration_s=30.0,
                  result="ok"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["new-router"])
        self.assertFalse(ops[0]["running"])

    def test_running_start_dropped_when_not_the_newest_op(self):
        # the open start is within 3600 s of the newest line but a paired op is newer:
        # only the newest op of all can be running -> the start is dropped
        self.write_day([
            jline(timestamp="2026-12-20T10:30:00Z", event="start", op=1, kind="load",
                  model="stale", replica=1, cards="0", for_model="-"),
            jline(timestamp="2026-12-20T11:00:00Z", event="start", op=2, kind="load",
                  model="fresh", replica=1, cards="1", for_model="-"),
            jline(timestamp="2026-12-20T11:00:30Z", event="end", op=2, kind="load",
                  model="fresh", replica=1, cards="1", for_model="-", duration_s=30.0,
                  result="ok"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["fresh"])
        self.assertFalse(ops[0]["running"])

    def test_running_start_dropped_when_more_than_an_hour_behind_newest_line(self):
        # the open start is the newest op of all, but the file's newest line is 3 h newer
        # (the middle line has no kind, so it makes no op of its own): stale, not running
        self.write_day([
            jline(timestamp="2026-12-20T10:00:00Z", event="start", op=1, kind="load",
                  model="stale", replica=1, cards="0", for_model="-"),
            jline(timestamp="2026-12-20T13:00:00Z", event="start", op=2, kind=None,
                  model="skipped", replica=1, cards="1", for_model="-"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual(ops, [])

    def test_non_string_kind_or_model_drops_the_op(self):
        self.write_day([
            jline(timestamp="2026-12-20T03:00:00Z", event="start", op=1, kind=123,
                  model="m", replica=1, cards="0"),
            jline(timestamp="2026-12-20T03:00:01Z", event="end", op=1, kind=123,
                  model="m", replica=1, cards="0", duration_s=1.0, result="ok"),
            jline(timestamp="2026-12-20T03:00:02Z", event="start", op=2, kind="load",
                  model=["not", "a", "string"], replica=1, cards="0"),
            jline(timestamp="2026-12-20T03:00:03Z", event="end", op=2, kind="load",
                  model=["not", "a", "string"], replica=1, cards="0", duration_s=1.0,
                  result="ok"),
            jline(timestamp="2026-12-20T03:00:04Z", event="start", op=3, kind="load",
                  model="fine", replica=1, cards="0"),
            jline(timestamp="2026-12-20T03:00:05Z", event="end", op=3, kind="load",
                  model="fine", replica=1, cards="0", duration_s=1.0, result="ok"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["fine"])

    def test_non_string_for_and_non_numeric_duration_become_none(self):
        self.write_day([
            jline(timestamp="2026-12-20T03:00:00Z", event="start", op=1, kind="load",
                  model="m", replica=1, cards="0", for_model=42),
            jline(timestamp="2026-12-20T03:00:05Z", event="end", op=1, kind="load",
                  model="m", replica=1, cards="0", for_model=42, duration_s="5.0",
                  result="ok"),
            jline(timestamp="2026-12-20T03:00:06Z", event="start", op=2, kind="unload",
                  model="n", replica=1, cards="1", for_model=True),
            jline(timestamp="2026-12-20T03:00:09Z", event="end", op=2, kind="unload",
                  model="n", replica=1, cards="1", for_model=True, duration_s=True,
                  result="ok"),
        ])
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["n", "m"])
        self.assertIsNone(ops[0]["for"])          # for_model=True -> None
        self.assertIsNone(ops[0]["duration_s"])   # duration_s=True -> None (bool is not a number)
        self.assertIsNone(ops[1]["for"])          # for_model=42 -> None
        self.assertIsNone(ops[1]["duration_s"])   # duration_s="5.0" -> None

    def test_missing_dir_returns_empty_list(self):
        self.assertEqual(MOD.swap_history(self.dir / "no-such-dir"), [])

    def test_only_last_256kib_is_read(self):
        head = "\n".join([
            jline(timestamp="2026-12-20T01:00:00Z", event="start", op=1, kind="load",
                  model="alpha", replica=1, cards="0", for_model="-"),
            jline(timestamp="2026-12-20T01:00:30Z", event="end", op=1, kind="load",
                  model="alpha", replica=1, cards="0", for_model="-", duration_s=30.0, result="ok"),
        ])
        tail = "\n".join([
            jline(timestamp="2026-12-20T03:00:00Z", event="start", op=2, kind="unload",
                  model="beta", replica=1, cards="1", for_model="-"),
            jline(timestamp="2026-12-20T03:00:05Z", event="end", op=2, kind="unload",
                  model="beta", replica=1, cards="1", for_model="-", duration_s=5.0, result="ok"),
        ])
        (self.dir / "swaps.2026-12-20.jsonl").write_text(
            head + "\n" + "p" * 300000 + "\n" + tail + "\n", encoding="utf-8")
        ops = MOD.swap_history(self.dir)
        self.assertEqual([o["model"] for o in ops], ["beta"])


class SwapHistoryTextTests(TempDirCase):
    def test_running_load(self):
        at = epoch("2026-12-20T03:53:03.495454Z")
        text = MOD.swap_history_text([op(at, "load", "qwen4-35b-a3b", (0,), duration_s=None,
                                         result=None, running=True)],
                                     now=at + 12.5, tz=UTC)
        self.assertEqual(text, "03:53 loading qwen4-35b-a3b card 0, 12.5 s so far")

    def test_running_unload_two_cards(self):
        at = epoch("2026-12-20T03:49:42Z")
        text = MOD.swap_history_text([op(at, "unload", "glimmer", (0, 1), duration_s=None,
                                         result=None, running=True)],
                                     now=at + 3, tz=UTC)
        self.assertEqual(text, "03:49 unloading glimmer cards 0,1, 3.0 s so far")

    def test_replacing_from_fixture(self):
        self.write_day(fixture_lines(5, 6, 7, 8, 9, 10, 11, 12))
        ops = MOD.swap_history(self.dir)
        self.assertEqual(len(ops), 4)
        text = MOD.swap_history_text(ops, tz=UTC)
        self.assertEqual(text, "03:49 re-place deepseek-v4.1-flash 0,1->1, 30.9 s")
        self.assertLessEqual(len(text), 55)

    def test_replacing_blocked_by_intermediate_load(self):
        self.write_day(fixture_lines(5, 6, 7, 8) + [
            jline(timestamp="2026-12-20T03:49:45Z", event="start", op=7, kind="load",
                  model="deepseek-v4.1-flash", replica=1, cards="0, 1", for_model="-"),
            jline(timestamp="2026-12-20T03:49:46Z", event="end", op=7, kind="load",
                  model="deepseek-v4.1-flash", replica=1, cards="0, 1", for_model="-",
                  duration_s=1.0, result="ok"),
        ] + fixture_lines(11, 12))
        ops = MOD.swap_history(self.dir)
        text = MOD.swap_history_text(ops, tz=UTC)
        self.assertEqual(text, "03:49 load deepseek-v4.1-flash card 1, 25.6 s")

    def test_replacing_needs_different_cards(self):
        at = epoch("2026-12-20T12:00:00Z")
        text = MOD.swap_history_text([
            op(at, "load", "glimmer", (1,), duration_s=5.0),
            op(at - 60, "unload", "glimmer", (1,), duration_s=2.0),
        ], tz=UTC)
        self.assertEqual(text, "12:00 load glimmer card 1, 5.0 s")

    def test_plain_load_with_for(self):
        text = MOD.swap_history_text(
            [op(epoch("2026-12-20T03:53:03Z"), "unload", "glimmer", (0,), for_model="qwen4",
                duration_s=1.011557843)], tz=UTC)
        self.assertEqual(text, "03:53 unload glimmer card 0 for qwen4, 1.0 s")

    def test_failed_shows_failed(self):
        text = MOD.swap_history_text(
            [op(epoch("2026-12-19T02:07:05Z"), "load", "deepseek-v4.1-flash", (0,),
                duration_s=29.705487337, result="failed")], tz=UTC)
        self.assertEqual(text, "02:07 load deepseek-v4.1-flash card 0, 29.7 s FAILED")

    def test_failed_with_reason_result(self):
        text = MOD.swap_history_text(
            [op(epoch("2026-12-19T02:07:05Z"), "load", "glimmer", (0,),
                duration_s=29.705487337, result="failed: RAM ran out")], tz=UTC)
        self.assertEqual(text, "02:07 load glimmer card 0, 29.7 s FAILED")

    def test_over_55_chars_truncates_model_with_tilde(self):
        text = MOD.swap_history_text(
            [op(epoch("2026-12-20T12:34:00Z"), "load", "a" * 60, (0,), duration_s=5.0)], tz=UTC)
        self.assertEqual(text, "12:34 load " + "a" * 29 + "~ card 0, 5.0 s")
        self.assertEqual(len(text), 55)

    def test_over_55_chars_drops_for_first(self):
        text = MOD.swap_history_text(
            [op(epoch("2026-12-20T12:34:00Z"), "load", "b" * 20, (0,), for_model="c" * 15,
                duration_s=5.0)], tz=UTC)
        self.assertEqual(text, "12:34 load " + "b" * 20 + " card 0, 5.0 s")
        self.assertNotIn("~", text)

    def test_no_ops_returns_none(self):
        self.assertIsNone(MOD.swap_history_text([]))
        self.assertIsNone(MOD.swap_history_text(None))


class SwapReplaceOfTests(TempDirCase):
    def test_load_must_start_within_120s_after_unload_end(self):
        # the unload ends at 12:00:10 (12:00:00 + 10 s); the load must start within 120 s after
        unload_at = epoch("2026-12-20T12:00:00Z")
        late = [op(unload_at + 210, "load", "glimmer", (1,), duration_s=5.0),
                op(unload_at, "unload", "glimmer", (0,), duration_s=10.0)]
        self.assertIsNone(MOD.swap_replace_of(late))        # 200 s after the end: too late
        edge = [op(unload_at + 130, "load", "glimmer", (1,), duration_s=5.0),
                op(unload_at, "unload", "glimmer", (0,), duration_s=10.0)]
        self.assertIs(MOD.swap_replace_of(edge), edge[1])   # exactly 120 s after the end: ok
        fresh = [op(unload_at + 70, "load", "glimmer", (1,), duration_s=5.0),
                 op(unload_at, "unload", "glimmer", (0,), duration_s=10.0)]
        self.assertIs(MOD.swap_replace_of(fresh), fresh[1])  # 60 s after the end: a re-place
        text = MOD.swap_history_text(late, tz=UTC)
        self.assertEqual(text, "12:03 load glimmer card 1, 5.0 s")

    def test_replace_of_checks_durations_with_is_num(self):
        at = epoch("2026-12-20T12:00:00Z")
        str_load = [op(at + 70, "load", "glimmer", (1,), duration_s="5.0"),
                    op(at, "unload", "glimmer", (0,), duration_s=10.0)]
        self.assertIsNone(MOD.swap_replace_of(str_load))
        str_unload = [op(at + 70, "load", "glimmer", (1,), duration_s=5.0),
                      op(at, "unload", "glimmer", (0,), duration_s="10.0")]
        self.assertIsNone(MOD.swap_replace_of(str_unload))
        bool_dur = [op(at + 70, "load", "glimmer", (1,), duration_s=5.0),
                    op(at, "unload", "glimmer", (0,), duration_s=True)]
        self.assertIsNone(MOD.swap_replace_of(bool_dur))

    def test_same_card_unload_between_stops_the_scan(self):
        # newest: ok load of glimmer on card 1; between it and an older ok unload on card 0
        # (which would otherwise match) sits an unload of glimmer on card 1 - a reload, not a
        # re-place: the scan stops at that unload
        at = epoch("2026-12-20T12:00:00Z")
        ops = [op(at + 100, "load", "glimmer", (1,), duration_s=5.0),
               op(at + 60, "unload", "glimmer", (1,), duration_s=10.0),
               op(at + 10, "unload", "glimmer", (0,), duration_s=10.0)]
        self.assertIsNone(MOD.swap_replace_of(ops))
        text = MOD.swap_history_text(ops, tz=UTC)
        self.assertEqual(text, "12:01 load glimmer card 1, 5.0 s")


if __name__ == "__main__":
    unittest.main()