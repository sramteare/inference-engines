"""llm-serve refuses to launch while another server still holds GPU memory."""
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "bin" / "llm-serve"
MARKER = "STUB-LLAMA-SERVER-LAUNCHED"
WAIT_MSG = "Waiting for GPU memory"

NVIDIA_STUB = r"""#!/bin/sh
data="__DATA__"
[ -f "$data" ] || exit 1
while IFS= read -r line; do
  [ -n "$line" ] || continue
  pid="${line%%,*}"
  kill -0 "$pid" 2>/dev/null && printf '%s\n' "$line"
done < "$data"
exit 0
"""

# Answers --query-gpu from the holder's state (held: 2000 MiB free, gone: 90000),
# and --query-compute-apps from the data file, filtered by liveness.
FLEX_NVIDIA_STUB = r"""#!/bin/sh
holder="__HOLDER__"
case "$*" in
  *--query-gpu*)
    if kill -0 "$holder" 2>/dev/null; then echo 2000; else echo 90000; fi
    exit 0
    ;;
esac
data="__DATA__"
[ -f "$data" ] || exit 1
while IFS= read -r line; do
  [ -n "$line" ] || continue
  pid="${line%%,*}"
  kill -0 "$pid" 2>/dev/null && printf '%s\n' "$line"
done < "$data"
exit 0
"""

# Ignores SIGTERM (ignored dispositions survive exec), so only the
# timeout --kill-after can end it.
TERM_NVIDIA_STUB = r"""#!/bin/sh
trap '' TERM
exec sleep 30
"""

# Reports normally, fails (exit 1) on the second call, then reports again.
FAIL_MID_NVIDIA_STUB = r"""#!/bin/sh
counter="__COUNTER__"
n=$(cat "$counter" 2>/dev/null || echo 0)
n=$((n + 1))
printf '%s\n' "$n" > "$counter"
[ "$n" -eq 2 ] && exit 1
data="__DATA__"
[ -f "$data" ] || exit 1
while IFS= read -r line; do
  [ -n "$line" ] || continue
  pid="${line%%,*}"
  kill -0 "$pid" 2>/dev/null && printf '%s\n' "$line"
done < "$data"
exit 0
"""

# Reports normally, but on the second call hangs for 30 s (execs sleep), so a
# poll during the wait would block unless its timeout is capped by the deadline.
SLOW_SECOND_NVIDIA_STUB = r"""#!/bin/sh
counter="__COUNTER__"
n=$(cat "$counter" 2>/dev/null || echo 0)
n=$((n + 1))
printf '%s\n' "$n" > "$counter"
[ "$n" -eq 2 ] && exec sleep 30
data="__DATA__"
[ -f "$data" ] || exit 1
while IFS= read -r line; do
  [ -n "$line" ] || continue
  pid="${line%%,*}"
  kill -0 "$pid" 2>/dev/null && printf '%s\n' "$line"
done < "$data"
exit 0
"""


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlmServeGpuWaitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-serve-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        self.stub.mkdir()
        self.models = self.tmp / "models"
        self.models.mkdir()
        self.logs = self.tmp / "logs"
        self.data = self.stub / "nvidia.csv"

        # Real ELF copied (under the name llama-server) to build holders so that
        # /proc/<pid>/exe resolves to a file called llama-server, exactly like a
        # genuine server. bash is a standalone ELF (coreutils' sleep is a
        # multicall keyed on argv[0] and would exit when renamed).
        shell = shutil.which("bash")
        if shell is None:
            self.skipTest("bash not found on this machine")
        self.holder_shell = shell
        # A PROC_ROOT that never exists: readlink $PROC_ROOT/<pid>/exe fails, so
        # gpu_holders falls back to matching the reported name.
        self.no_proc = self.tmp / "no-proc"

        self.nvidia = self.stub / "nvidia-smi"
        self.nvidia.write_text(NVIDIA_STUB.replace("__DATA__", str(self.data)))
        self.nvidia.chmod(0o755)

        self.marker_bin = self.tmp / "fake-llama-server"
        self.marker_bin.write_text(f"#!/bin/sh\necho {MARKER}\n")
        self.marker_bin.chmod(0o755)

        # Same marker, plus the argument list: lets tests inspect the real launch args.
        self.args_bin = self.tmp / "fake-llama-args"
        self.args_bin.write_text(f"#!/bin/sh\necho {MARKER}\nprintf '%s ' \"$@\"\necho\n")
        self.args_bin.chmod(0o755)

        self.children = []
        self.reapers = []
        self.addCleanup(self._kill_children)

    def _kill_children(self):
        for p in self.children:
            if p.poll() is None:
                p.terminate()
        for t in self.reapers:
            t.join(timeout=5)
        for p in self.children:
            if p.poll() is None:
                p.kill()
        # Holders block reading their stdin pipe: close it only now that they are
        # gone, so the fd is not leaked (closing earlier would send EOF, ending
        # a holder mid-test).
        for p in self.children:
            if p.stdin is not None:
                p.stdin.close()

    def spawn(self, args, **kwargs):
        # DEVNULL: a leaked/orphaned child must never hold the runner's stdout
        # pipe open, or piped test output cannot reach EOF.
        kwargs.setdefault("stdout", subprocess.DEVNULL)
        kwargs.setdefault("stderr", subprocess.DEVNULL)
        p = subprocess.Popen(args, **kwargs)
        self.children.append(p)
        # Reap promptly: a zombie still answers kill -0, which would keep the
        # stub nvidia-smi reporting the holder after it has exited.
        t = threading.Thread(target=p.wait, daemon=True)
        t.start()
        self.reapers.append(t)
        return p

    def holder_proc(self, sleep_for=100, name="llama-server", directory=None):
        # A real ELF named `name` (a copy of bash): /proc/<pid>/exe resolves to
        # it, so llm-serve identifies this holder by its executable, exactly as
        # it does for a genuine server. It blocks reading a line from a pipe that
        # stays open, so it lives until terminated. directory may contain spaces.
        directory = self.stub if directory is None else directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        shutil.copy(self.holder_shell, path)
        return self.spawn([str(path), "-c", "read -r _"], stdin=subprocess.PIPE)

    def holder(self, sleep_for=100):
        return self.holder_proc(sleep_for).pid

    def non_ours_process(self):
        return self.spawn(["sleep", "30"]).pid

    def write_holders(self, *rows):
        self.data.write_text("".join(f"{pid}, {name}, {mem}\n" for pid, name, mem in rows))

    def install_nvidia_stub(self, text):
        self.nvidia.write_text(text)
        self.nvidia.chmod(0o755)

    def serve_env(self, port, **env):
        base = {
            "PATH": f"{self.stub}:{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "MODELS": str(self.models),
            "LOG_DIR": str(self.logs),
            "LLAMA_BIN": str(self.marker_bin),
            "OPENCODE_SYNC": "0",
            "PORT": str(port),
        }
        base.update(env)
        return base

    def run_serve(self, port, profile="qwen-llama", **env):
        return subprocess.run(
            [str(SCRIPT), profile],
            capture_output=True, text=True, timeout=30, env=self.serve_env(port, **env))

    def wait_for_line(self, proc, needle, timeout=15):
        """Read proc stdout line by line until needle appears; fail otherwise."""
        pipe = proc.stdout
        if pipe is None:
            self.fail("stdout pipe missing")
        seen = ""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and needle not in seen:
            if select.select([pipe], [], [], 0.1)[0]:
                line = pipe.readline()
                if not line:
                    break
                seen += line
        self.assertIn(needle, seen, "expected output never appeared")
        return seen

    def test_no_holders_launches(self):
        self.write_holders()
        out = self.run_serve(free_port())
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_holder_exits_then_launches(self):
        holder = self.holder_proc(100)   # long-lived: the test kills it, not a timer
        self.write_holders((holder.pid, "/tmp/llama-server", 90000))
        port = free_port()
        proc = subprocess.Popen([str(SCRIPT), "qwen-llama"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=self.serve_env(port, GPU_WAIT_S="30"))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        seen = self.wait_for_line(proc, WAIT_MSG)
        holder.terminate()
        out, err = proc.communicate(timeout=15)
        self.assertEqual(proc.returncode, 0, seen + out + err)
        self.assertIn(WAIT_MSG, seen)
        self.assertIn(MARKER, out)

    def test_holder_stays_refuses(self):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        start = time.monotonic()
        out = self.run_serve(free_port(), GPU_WAIT_S="2")
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 1.9, f"waited only {elapsed:.2f}s")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(str(pid), out.stderr)
        self.assertIn("Stop pid", out.stderr)
        self.assertIn("llama-server", out.stderr)
        self.assertIn("ALLOW_SHARED_GPU=1", out.stderr)
        self.assertNotIn("Stop it with: llm-serve --stop,", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertEqual(list(self.logs.iterdir()), [])

    def test_invalid_gpu_wait_s_refuses(self):
        self.write_holders()
        out = self.run_serve(free_port(), GPU_WAIT_S="abc")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("GPU_WAIT_S", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertEqual(list(self.logs.iterdir()) if self.logs.exists() else [], [])

    def test_comma_separated_process_name_keeps_ours(self):
        pid = self.holder(100)
        other = self.non_ours_process()
        self.write_holders(
            (pid, "/tmp/llama-server", 90000),
            (other, "/opt/google/chrome/chrome --type=gpu-process --x=a,b,c", 500),
        )
        out = self.run_serve(free_port(), GPU_WAIT_S="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("90000 MiB", out.stdout)
        self.assertIn(str(pid), out.stdout)
        self.assertNotIn("chrome", out.stdout)

    def test_process_name_with_spaces_and_args(self):
        # A holder whose /proc exe is a stub binary named llama-server, launched
        # through a path that contains spaces. Identifying by the real executable
        # is immune to the spaces and never misled by the whole command line
        # nvidia-smi reports.
        spaced_dir = self.tmp / "my engines" / "llama.cpp build"
        spaced = self.holder_proc(100, directory=spaced_dir)
        with_args = self.holder_proc(100)
        self.write_holders(
            (spaced.pid, f"{spaced_dir / 'llama-server'} --host 127.0.0.1 --metrics", 90000),
            (with_args.pid, "/opt/llama.cpp/build/bin/llama-server --host 127.0.0.1 --metrics", 80000),
        )
        out = self.run_serve(free_port(), GPU_WAIT_S="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(WAIT_MSG, out.stdout)
        self.assertIn(str(spaced.pid), out.stderr)
        self.assertIn(str(with_args.pid), out.stderr)
        self.assertIn("llama-server", out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_deleted_exe_link_still_counts(self):
        # A binary rebuilt while its process runs: the kernel reports the exe
        # link as "/path/llama-server (deleted)", so the bare basename check
        # would miss it. A fake PROC_ROOT whose <pid>/exe symlink dangles onto
        # such a target must still count the pid as a llama-server holder.
        pid = self.non_ours_process()
        fake_proc = self.tmp / "fake-proc"
        (fake_proc / str(pid)).mkdir(parents=True)
        os.symlink("/x/build/bin/llama-server (deleted)", fake_proc / str(pid) / "exe")
        self.write_holders((pid, "/x/build/bin/llama-server (deleted) --host 127.0.0.1", 90000))
        out = self.run_serve(free_port(), GPU_WAIT_S="0", PROC_ROOT=str(fake_proc))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(WAIT_MSG, out.stdout)
        self.assertIn(str(pid), out.stdout)
        self.assertIn("llama-server", out.stdout)
        self.assertNotIn(MARKER, out.stdout)

    def test_leading_zero_gpu_wait_s_honoured(self):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        start = time.monotonic()
        out = self.run_serve(free_port(), GPU_WAIT_S="02")
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 1.9, f"waited only {elapsed:.2f}s")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        for bad in ("arithmetic", "syntax error", "value too great"):
            self.assertNotIn(bad, out.stderr)

    def test_too_long_gpu_wait_s_refuses(self):
        self.write_holders()
        out = self.run_serve(free_port(), GPU_WAIT_S="1234567")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("GPU_WAIT_S", out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_nvidia_smi_failure_mid_wait_keeps_waiting(self):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        counter = self.stub / "count"
        self.install_nvidia_stub(FAIL_MID_NVIDIA_STUB
                                 .replace("__DATA__", str(self.data))
                                 .replace("__COUNTER__", str(counter)))
        out = self.run_serve(free_port(), GPU_WAIT_S="2")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertIn(str(pid), out.stderr)

    def test_poll_timeout_capped_by_deadline(self):
        # A poll that blocks (nvidia-smi hangs) must not overrun GPU_WAIT_S by a
        # whole poll: the poll timeout is capped at the seconds left. The stub
        # hangs 30 s on the second call (the first wait poll); with GPU_WAIT_S=2
        # the refusal must arrive within about 5 s, not ~10-12 s.
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        counter = self.stub / "pollcount"
        self.install_nvidia_stub(SLOW_SECOND_NVIDIA_STUB
                                 .replace("__DATA__", str(self.data))
                                 .replace("__COUNTER__", str(counter)))
        start = time.monotonic()
        out = self.run_serve(free_port(), GPU_WAIT_S="2")
        elapsed = time.monotonic() - start
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertLess(elapsed, 5, f"poll not capped by deadline: {elapsed:.1f}s")
        self.assertIn(str(pid), out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_name_only_maya_holder_waits(self):
        # The pid is a real sleep (its /proc exe resolves to sleep, not maya-ds4),
        # so point PROC_ROOT at a nonexistent dir to make the exe read fail and
        # exercise the name fallback, which the fake name then matches.
        pid = self.non_ours_process()
        self.write_holders((pid, "/x/bin/maya-ds4", 91000))
        out = self.run_serve(free_port(), GPU_WAIT_S="0", PROC_ROOT=str(self.no_proc))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(WAIT_MSG, out.stdout)
        self.assertIn("maya-ds4", out.stdout)

    def test_name_only_basalt_helper_ignored(self):
        # Same fallback path (exe unreadable): the name fallback must match the
        # executable part exactly, so basalt-helper is not basalt.
        pid = self.non_ours_process()
        self.write_holders((pid, "/x/bin/basalt-helper", 500))
        out = self.run_serve(free_port(), PROC_ROOT=str(self.no_proc))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_arg_mentioning_our_name_not_counted(self):
        # A non-ours process whose nvidia-smi command line merely mentions
        # /tmp/llama-server in an argument must not be counted. A real sleep's
        # /proc exe resolves to sleep, so the executable check rejects it.
        pid = self.non_ours_process()
        self.write_holders(
            (pid, "python3 /opt/train/run.py --save /tmp/llama-server --epochs 10", 500))
        out = self.run_serve(free_port())
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_arg_mentioning_our_name_not_counted_by_name_fallback(self):
        # Same command line, but with the exe unreadable (PROC_ROOT fake) the
        # name fallback is used; the reference is past the first " -", i.e. in
        # the arguments, so the executable part (run.py) still does not match.
        pid = self.non_ours_process()
        self.write_holders(
            (pid, "python3 /opt/train/run.py --save /tmp/llama-server --epochs 10", 500))
        out = self.run_serve(free_port(), PROC_ROOT=str(self.no_proc))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_port_taken_during_wait_refuses(self):
        holder = self.holder_proc(100)   # long-lived: stays until we kill it
        self.write_holders((holder.pid, "/tmp/llama-server", 90000))
        port = free_port()
        proc = subprocess.Popen([str(SCRIPT), "qwen-llama"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=self.serve_env(port, GPU_WAIT_S="30"))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        seen = self.wait_for_line(proc, WAIT_MSG)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
        try:
            holder.terminate()           # GPU frees while the port is taken
            out, err = proc.communicate(timeout=15)
        finally:
            sock.close()
        self.assertEqual(proc.returncode, 1, seen + out + err)
        self.assertIn("Something is already listening", err)
        self.assertNotIn(MARKER, seen + out + err)

    def test_busy_port_fails_fast_before_gpu_wait(self):
        # A GPU holder is present AND the port is taken: report the busy port
        # immediately instead of waiting GPU_WAIT_S for the GPU.
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        port = free_port()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
        self.addCleanup(sock.close)
        start = time.monotonic()
        out = self.run_serve(port, GPU_WAIT_S="30")
        elapsed = time.monotonic() - start
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertLess(elapsed, 3, f"took {elapsed:.1f}s instead of failing fast")
        self.assertIn("Something is already listening", out.stderr)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_unknown_profile_fails_fast_before_gpu_wait(self):
        # A typo (profile or mistyped flag) must fail instantly, not after a
        # GPU_WAIT_S-long GPU wait.
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        for bad, msg in (("qwn", "Unknown profile or flag: qwn"),
                         ("--stauts", "Unknown profile or flag: --stauts")):
            start = time.monotonic()
            out = self.run_serve(free_port(), profile=bad, GPU_WAIT_S="30")
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 3, f"{bad}: {elapsed:.1f}s instead of failing fast")
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
            self.assertIn(msg, out.stderr)
            self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def interrupt_during_wait(self, sig, profile="qwen-llama", extra_env=None):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        proc = subprocess.Popen([str(SCRIPT), profile],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=self.serve_env(free_port(), GPU_WAIT_S="30",
                                                              **(extra_env or {})))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        seen = ""
        try:
            seen = self.wait_for_line(proc, WAIT_MSG)
            proc.send_signal(sig)
            out, err = proc.communicate(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertTrue(proc.returncode < 0 or proc.returncode == 130,
                        f"llm-serve exited with {proc.returncode} instead of dying on {sig.name}")
        self.assertNotIn(MARKER, seen + out + err)
        return proc, seen + out + err

    def test_sigint_during_wait_dies(self):
        self.interrupt_during_wait(signal.SIGINT)

    def test_sigterm_during_wait_dies(self):
        self.interrupt_during_wait(signal.SIGTERM)

    def interrupt_during_config_generation(self, sig):
        # The GPU wait runs before profile setup, so interrupting there never
        # sees a CONFIG_TMP. The qwen profile instead generates its config with
        # jq: a stub jq that leaves a marker, sleeps, then execs the real jq
        # holds llm-serve right after mktemp put CONFIG_TMP in TMPDIR. bash
        # defers the signal trap until jq exits, so the cleanup runs while the
        # temp file still exists and must remove it before llm-serve dies.
        real_jq = shutil.which("jq")
        if real_jq is None:
            self.skipTest("jq not found on this machine")
        tmpdir = self.tmp / "tmpdir"
        tmpdir.mkdir()
        started = self.tmp / "jq-stub-started"
        jq_stub = self.stub / "jq"
        jq_stub.write_text(
            "#!/bin/sh\n"
            f"printf x > '{started}'\n"
            "sleep 5\n"
            f"exec '{real_jq}' \"$@\"\n"
        )
        jq_stub.chmod(0o755)
        proc = subprocess.Popen([str(SCRIPT), "qwen"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True,
                                env=self.serve_env(free_port(), TMPDIR=str(tmpdir)))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not started.exists():
            time.sleep(0.05)
        self.assertTrue(started.exists(), "qwen's jq was never called: no config was generated")
        proc.send_signal(sig)
        try:
            out, err = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertLess(proc.returncode, 0,
                        f"llm-serve exited with {proc.returncode} instead of dying on {sig.name}")
        self.assertEqual(list(tmpdir.iterdir()), [], "CONFIG_TMP survived the interrupt")
        self.assertNotIn(MARKER, out + err)
        self.assertFalse((self.logs / "basalt-qwen.json").exists(),
                         "the live config was written despite the interrupt")

    def test_sigint_after_config_created_removes_tmp(self):
        self.interrupt_during_config_generation(signal.SIGINT)

    def test_sigterm_after_config_created_removes_tmp(self):
        self.interrupt_during_config_generation(signal.SIGTERM)

    def test_inherited_config_tmp_is_untouched(self):
        # An inherited CONFIG_TMP env var must not become the EXIT trap's victim.
        victim = self.tmp / "victim"
        victim.mkdir()
        victim_file = victim / "secret.json"
        victim_file.write_text("hello")
        port = free_port()
        for args in (["--help"], ["--status", "--port", str(port)], ["no-such-profile"]):
            out = subprocess.run([str(SCRIPT), *args], capture_output=True, text=True,
                                 timeout=30, env=self.serve_env(port, CONFIG_TMP=str(victim_file)))
            self.assertTrue(victim_file.exists(),
                            f"{' '.join(args)} deleted an inherited CONFIG_TMP (rc={out.returncode})")
        self.assertEqual(victim_file.read_text(), "hello")

    def test_help_names_basalt_main_build(self):
        port = free_port()
        out = subprocess.run([str(SCRIPT), "--help"], capture_output=True, text=True,
                             timeout=30, env=self.serve_env(port))
        text = out.stdout + out.stderr
        self.assertEqual(out.returncode, 0, text)
        self.assertIn("~/dev/basalt-builds/basalt-main", text)
        self.assertIn("Basalt main", text)
        self.assertIn("0.5.7", text)
        self.assertIn("PR #481", text)
        self.assertIn("all = every visible card", text)
        self.assertIn("GPU_MODE=MODE", text)
        self.assertNotIn("~/dev/basalt-builds/basalt-056", text)
        self.assertNotIn("~/dev/basalt-builds/basalt-ds41-056", text)
        self.assertNotIn("~/dev/engines/basalt", text)
        self.assertNotIn("default: ~/dev/basalt-src", text)
        self.assertNotIn("basalt-ds41-serve", text)
        self.assertNotIn("auto = every Blackwell", text)

    def test_dry_run_qwen_defaults_to_basalt_main(self):
        out = self.run_serve(free_port(), profile="qwen", DRY_RUN="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(str(self.tmp / "home" / "dev" / "basalt-builds" / "basalt-main" / "bin" / "basalt"),
                      out.stdout)
        self.assertNotIn("basalt-src", out.stdout)

    def test_dry_run_deepseek_defaults_to_basalt_main(self):
        # With no BASALT_DS_DIR override deepseek uses the default basalt-main
        # build, and BASALT_DS_PYTHON defaults inside it too. Materialise the
        # expected files under the test HOME so deepseek's existence check passes.
        home = self.tmp / "home"
        basalt = home / "dev" / "basalt-builds" / "basalt-main" / "bin" / "basalt"
        basalt.parent.mkdir(parents=True)
        basalt.write_text("#!/bin/sh\nexit 0\n")
        basalt.chmod(0o755)
        ds_python = home / "dev" / "basalt-builds" / "basalt-main" / ".venv" / "bin" / "python"
        ds_python.parent.mkdir(parents=True)
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        out = self.run_serve(free_port(), profile="deepseek", DRY_RUN="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(str(basalt), out.stdout)
        self.assertIn(str(ds_python), out.stdout)
        self.assertNotIn("basalt-056", out.stdout)
        self.assertNotIn("basalt-ds41-056", out.stdout)

    def test_stop_does_not_kill_maya_ds4_lookalike(self):
        # Make global pgrep find nothing, so --stop can never signal a real
        # llama-server that happens to be running on the developer machine.
        pgrep = self.stub / "pgrep"
        pgrep.write_text("#!/bin/sh\nexit 1\n")
        pgrep.chmod(0o755)

        directory = self.tmp / "maya-ds4"
        directory.mkdir()
        port = free_port()
        p = subprocess.Popen([sys.executable, "-m", "http.server", str(port),
                              "--bind", "127.0.0.1", "--directory", str(directory)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                self.fail("http.server did not start")
            out = subprocess.run([str(SCRIPT), "--stop", str(port)],
                                 capture_output=True, text=True, timeout=30,
                                 env=self.serve_env(port))
            self.assertIsNone(p.poll(), "non-ours process was killed")
            self.assertIn("not a server we manage", out.stdout + out.stderr)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()

    def test_allow_shared_gpu_launches(self):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        out = self.run_serve(free_port(), ALLOW_SHARED_GPU="1")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_non_ours_gpu_process_ignored(self):
        pid = self.non_ours_process()
        self.write_holders((pid, "/usr/bin/Xwayland", 500))
        out = self.run_serve(free_port())
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_nvidia_smi_unavailable_launches(self):
        # no data file: the stub nvidia-smi exits 1, like a missing/failing one
        out = self.run_serve(free_port())
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def test_missing_timeout_still_detects_holder(self):
        # A box without coreutils' timeout: nvidia-smi must still be queried
        # (unguarded) and the holder still found. PATH is the stub dir plus a
        # dir of symlinks to just the commands the launch path needs.
        needed = ("bash date dirname grep mkdir readlink sleep ss")
        bindir = self.tmp / "no-timeout-bin"
        bindir.mkdir()
        for cmd in needed.split():
            src = shutil.which(cmd)
            if src is None:
                self.skipTest(f"{cmd} not found on this machine")
            os.symlink(src, bindir / cmd)
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        port = free_port()
        env = self.serve_env(port, GPU_WAIT_S="0")
        env["PATH"] = f"{self.stub}:{bindir}"
        for d in env["PATH"].split(":"):
            self.assertFalse(os.access(os.path.join(d, "timeout"), os.X_OK),
                             "timeout must not be reachable on the test PATH")
        out = subprocess.run([str(SCRIPT), "qwen-llama"], capture_output=True,
                             text=True, timeout=30, env=env)
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(WAIT_MSG, out.stdout)
        self.assertIn(str(pid), out.stderr)
        self.assertIn("llama-server", out.stderr)
        self.assertIn("ALLOW_SHARED_GPU=1", out.stderr)
        self.assertNotIn("could not query nvidia-smi", out.stderr)
        self.assertNotIn("timeout", out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_nvidia_smi_ignoring_term_fails_open(self):
        # The stub ignores SIGTERM; only timeout's --kill-after ends it.
        self.install_nvidia_stub(TERM_NVIDIA_STUB)
        start = time.monotonic()
        out = self.run_serve(free_port())
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 15, f"hung for {elapsed:.1f}s")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertIn("could not query nvidia-smi", out.stderr)

    def test_moe_cache_sized_after_the_wait(self):
        # deepseek-llama must size its MoE cache from the VRAM freed by the
        # wait, not from the reading taken while the holder is still up.
        holder = self.holder_proc(100)
        self.write_holders((holder.pid, "/tmp/llama-server", 90000))
        self.install_nvidia_stub(FLEX_NVIDIA_STUB
                                 .replace("__HOLDER__", str(holder.pid))
                                 .replace("__DATA__", str(self.data)))
        port = free_port()
        proc = subprocess.Popen([str(SCRIPT), "deepseek-llama"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True,
                                env=self.serve_env(port, GPU_WAIT_S="30",
                                                   LLAMA_BIN=str(self.args_bin)))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        seen = self.wait_for_line(proc, WAIT_MSG)
        holder.terminate()
        out, err = proc.communicate(timeout=30)
        allout = seen + out + err
        self.assertEqual(proc.returncode, 0, allout)
        want = 90000 - 3072 - 23000   # free-after - reserve - non-cache
        self.assertIn(f"--moe-cache-mib {want}", out)
        self.assertIn("free 90000", out)
        self.assertNotIn("free 2000", out)

    def test_dry_run_skips_check(self):
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        out = self.run_serve(free_port(), DRY_RUN="1", GPU_WAIT_S="1")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(str(self.marker_bin), out.stdout)
        self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_dry_run_accepts_every_profile(self):
        # The early profile check must accept exactly the names the profile
        # case accepts after the alias mapping, or a valid name dies as
        # "Unknown profile" before DRY_RUN ever prints a command.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        maya_dir = self.tmp / "maya-dir"
        maya_dir.mkdir()
        (maya_dir / "maya-ds4.json").write_text(
            '{"args": ["--max-context", "131072", "--reserve-mib", "4096",'
            ' "--ablate", "refusal.gguf"], "ablate": {"refusal": 1},'
            ' "sampling": {"ablate": 2}}\n'
        )
        stub_env = {
            "DRY_RUN": "1",
            "BASALT_DS_DIR": str(ds_dir),
            "BASALT_DS_PYTHON": str(ds_python),
            "MAYA_DIR": str(maya_dir),
            "MOE_CACHE_MIB": "65536",
        }
        for profile in ("qwen", "deepseek", "deepseek-maya", "qwen-llama",
                        "deepseek-llama", "qwen-basalt", "deepseek-basalt"):
            out = self.run_serve(free_port(), profile=profile, **stub_env)
            self.assertEqual(out.returncode, 0,
                             f"{profile}: {out.stdout}{out.stderr}")
            self.assertNotIn("Unknown profile", out.stdout + out.stderr)
        # unknown names still fail fast: a GPU holder is up and GPU_WAIT_S=30,
        # so a check that ran after the wait would take 30 s to answer.
        pid = self.holder(100)
        self.write_holders((pid, "/tmp/llama-server", 90000))
        for bad in ("deepseek-mayas", "qwen-maya", "deepseek-basal"):
            start = time.monotonic()
            out = self.run_serve(free_port(), profile=bad, GPU_WAIT_S="30")
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 3, f"{bad}: {elapsed:.1f}s instead of failing fast")
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
            self.assertIn(f"Unknown profile or flag: {bad}", out.stderr)
            self.assertNotIn(WAIT_MSG, out.stdout + out.stderr)

    def dry_run_config(self, profile, **env):
        # DRY_RUN prints the launch command, then "# <config path>" and the config.
        out = self.run_serve(free_port(), profile=profile, DRY_RUN="1", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        _, sep, config = out.stdout.partition("\n# ")
        self.assertTrue(sep, out.stdout)
        return json.loads(config.split("\n", 1)[1])

    def test_qwen_vision(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        cfg = self.dry_run_config("qwen")
        self.assertEqual(cfg["engine"]["vision"], "dynamic")
        self.assertNotIn("vision", cfg["server"])
        for value, want in (("cpu", "cpu"), ("off", "off"), ("1", 1), ("dynamic", "dynamic")):
            engine = self.dry_run_config("qwen", VISION=value)["engine"]
            self.assertEqual(engine["vision"], want, value)
            self.assertIs(type(engine["vision"]), type(want), value)

    def test_qwen_gpus(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        # default: one card, no gpu-mode
        cfg = self.dry_run_config("qwen")
        self.assertEqual(cfg["models"][0]["gpu"], "0")
        self.assertNotIn("gpu-mode", cfg["models"][0])
        # card numbers and all are accepted (auto is gone)
        for value, want in (("0", "0"), ("0,1", "0,1"), ("all", "all"), ("1,0", "1,0")):
            gpu = self.dry_run_config("qwen", GPUS=value)["models"][0]["gpu"]
            self.assertEqual(gpu, want, value)
            self.assertIs(type(gpu), str, value)
        # two or more cards (or all): gpu-mode written, split is the qwen default
        for value in ("0,1", "1,0", "all"):
            model = self.dry_run_config("qwen", GPUS=value)["models"][0]
            self.assertEqual(model["gpu-mode"], "split", value)
            self.assertIs(type(model["gpu-mode"]), str, value)
        # one card: no gpu-mode
        self.assertNotIn("gpu-mode", self.dry_run_config("qwen", GPUS="0")["models"][0])
        # GPU_MODE overrides the default
        model = self.dry_run_config("qwen", GPUS="0,1", GPU_MODE="peer")["models"][0]
        self.assertEqual(model["gpu-mode"], "peer")
        model = self.dry_run_config("qwen", GPUS="0,1", GPU_MODE="pool")["models"][0]
        self.assertEqual(model["gpu-mode"], "pool")

    def test_qwen_parallel_default(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        model = self.dry_run_config("qwen")["models"][0]
        self.assertEqual(model["kv"], "fp16")
        self.assertNotIn("parallel", model)
        self.assertNotIn("slot-full-context", model)

    def test_qwen_parallel_two(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        model = self.dry_run_config("qwen", PARALLEL="2")["models"][0]
        self.assertEqual(model["kv"], "int8")
        self.assertEqual(model["parallel"], 2)
        self.assertIs(type(model["parallel"]), int)
        self.assertIs(model["slot-full-context"], True)

    def test_deepseek_parallel_default(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        cfg = self.dry_run_config("deepseek", BASALT_DS_DIR=str(ds_dir),
                                  BASALT_DS_PYTHON=str(ds_python))
        model = cfg["models"][0]
        self.assertNotIn("parallel", model)
        self.assertNotIn("kv", model)
        self.assertNotIn("slot-full-context", model)
        self.assertEqual(cfg["engine"]["max-context"], 716800)

    def test_deepseek_parallel_two(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        model = self.dry_run_config("deepseek", PARALLEL="2", BASALT_DS_DIR=str(ds_dir),
                                    BASALT_DS_PYTHON=str(ds_python))["models"][0]
        self.assertEqual(model["parallel"], 2)
        self.assertIs(type(model["parallel"]), int)
        self.assertNotIn("kv", model)
        self.assertIs(model["slot-full-context"], True)

    def test_deepseek_ctx_override_parallel(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        cfg = self.dry_run_config("deepseek", PARALLEL="2", CTX="524288",
                                  BASALT_DS_DIR=str(ds_dir),
                                  BASALT_DS_PYTHON=str(ds_python))
        self.assertEqual(cfg["engine"]["max-context"], 524288)
        self.assertIs(cfg["models"][0]["slot-full-context"], True)

    def test_invalid_parallel_deepseek(self):
        # deepseek reads PARALLEL too: the same 1-8 check as for qwen, before
        # the GPU wait or any start (also under DRY_RUN).
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        for bad in ("0", "9", "x", "2 "):
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile="deepseek", PARALLEL=bad,
                                     BASALT_DS_DIR=str(ds_dir),
                                     BASALT_DS_PYTHON=str(ds_python), DRY_RUN=dry)
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("PARALLEL must be a number from 1 to 8", out.stderr)
                self.assertNotIn(MARKER, out.stdout)

    def test_invalid_parallel(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        self.write_holders()
        for bad in ("0", "9", "x", "2 "):
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile="qwen", PARALLEL=bad,
                                     BASALT_DIR=str(basalt_dir), DRY_RUN=dry)
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("PARALLEL must be a number from 1 to 8", out.stderr)
                self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def pair_configs(self, stdout):
        # qwen-pair under DRY_RUN prints two blocks: command line,
        # "# <config path>", config JSON. raw_decode stops at the end of each
        # JSON object, so the next block's command line is ignored.
        dec = json.JSONDecoder()
        blocks = []
        for chunk in stdout.split("\n# ")[1:]:
            path, rest = chunk.split("\n", 1)
            cfg, _ = dec.raw_decode(rest.lstrip())
            blocks.append((path, cfg))
        return blocks

    def test_qwen_pair_dry_run(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        port = free_port()
        out = self.run_serve(port, profile="qwen-pair", DRY_RUN="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        (path1, first), (path2, second) = blocks
        self.assertTrue(path1.endswith("/basalt-qwen.json"), path1)
        self.assertEqual(first["models"][0]["gpu"], "0")
        self.assertNotIn("gpu-mode", first["models"][0])
        self.assertEqual(first["server"]["port"], port)
        self.assertNotIn("conversation-cache-dir", first["engine"])
        self.assertTrue(path2.endswith("/basalt-qwen-gpu1.json"), path2)
        self.assertEqual(second["models"][0]["gpu"], "1")
        self.assertNotIn("gpu-mode", second["models"][0])
        self.assertEqual(second["server"]["port"], port + 1)
        self.assertNotIn("parallel", first["models"][0])
        self.assertNotIn("parallel", second["models"][0])
        self.assertTrue(
            second["engine"]["conversation-cache-dir"].endswith("qwen-gpu1/conversations"),
            second["engine"].get("conversation-cache-dir"))
        port = free_port()
        out = self.run_serve(port, profile="qwen-pair", DRY_RUN="1", PORT2=str(port + 77))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertEqual(blocks[1][1]["server"]["port"], port + 77)

    def test_qwen_pair_gpu_mode_not_inherited(self):
        # qwen-pair starts one single-card server per card, so an exported
        # GPU_MODE must not reach them: Basalt 0.5.7 would refuse a mode on a
        # single card, and the configs must never carry a gpu-mode.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        port = free_port()
        out = self.run_serve(port, profile="qwen-pair", DRY_RUN="1", GPU_MODE="split")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertEqual(blocks[0][1]["models"][0]["gpu"], "0")
        self.assertEqual(blocks[1][1]["models"][0]["gpu"], "1")
        for _, cfg in blocks:
            self.assertNotIn("gpu-mode", cfg["models"][0])

    def test_qwen_pair_bad_port2(self):
        out = self.run_serve(free_port(), profile="qwen-pair", DRY_RUN="1", PORT2="x")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("PORT2 must be a number", out.stderr)

    def test_qwen_pair_needs_daemon(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        out = self.run_serve(free_port(), profile="qwen-pair", BASALT_DIR=str(basalt_dir))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("llm-serve: qwen-pair runs two background servers: "
                      "use llm-serve -d qwen-pair", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_duo_dry_run(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        port = free_port()
        out = self.run_serve(port, profile="duo", DRY_RUN="1", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        (path1, first), (path2, second) = blocks
        self.assertTrue(path1.endswith("/basalt-qwen.json"), path1)
        self.assertEqual(first["models"][0]["gpu"], "0")
        self.assertNotIn("gpu-mode", first["models"][0])
        self.assertEqual(first["server"]["port"], port)
        self.assertTrue(path2.endswith("/basalt-deepseek.json"), path2)
        self.assertEqual(second["models"][0]["gpu"], "1")
        self.assertNotIn("gpu-mode", second["models"][0])
        self.assertEqual(second["server"]["port"], port + 1)
        port = free_port()
        out = self.run_serve(port, profile="duo", DRY_RUN="1", PORT2=str(port + 77), **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertEqual(blocks[1][1]["server"]["port"], port + 77)

    def test_duo_parallel_two(self):
        # duo ignores PARALLEL: always 2 slots on each server, plus a note.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        port = free_port()
        out = self.run_serve(port, profile="duo", DRY_RUN="1",
                             PARALLEL="3", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("duo always runs 2 slots on each server", out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        (path1, first), (path2, second) = blocks
        self.assertTrue(path1.endswith("/basalt-qwen.json"), path1)
        self.assertEqual(first["models"][0]["parallel"], 2)
        self.assertEqual(first["models"][0]["kv"], "int8")
        self.assertTrue(path2.endswith("/basalt-deepseek.json"), path2)
        self.assertEqual(second["models"][0]["parallel"], 2)
        self.assertIs(type(second["models"][0]["parallel"]), int)
        self.assertNotIn("kv", second["models"][0])
        self.assertIs(second["models"][0]["slot-full-context"], True)
        self.assertEqual(second["engine"]["max-context"], 716800)

    def test_duo_parallel_two_explicit(self):
        # duo with PARALLEL=2 set explicitly: 2 slots on each server, no note.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        port = free_port()
        out = self.run_serve(port, profile="duo", DRY_RUN="1", PARALLEL="2", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("duo always runs 2 slots", out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertEqual(blocks[0][1]["models"][0]["parallel"], 2)
        self.assertEqual(blocks[0][1]["models"][0]["kv"], "int8")
        self.assertEqual(blocks[1][1]["models"][0]["parallel"], 2)

    def test_duo_default_two_slots(self):
        # duo with PARALLEL unset: 2 slots on each server.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        port = free_port()
        out = self.run_serve(port, profile="duo", DRY_RUN="1", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        (path1, first), (path2, second) = blocks
        self.assertTrue(path1.endswith("/basalt-qwen.json"), path1)
        self.assertEqual(first["models"][0]["parallel"], 2)
        self.assertEqual(first["models"][0]["kv"], "int8")
        self.assertIs(first["models"][0]["slot-full-context"], True)
        self.assertTrue(path2.endswith("/basalt-deepseek.json"), path2)
        self.assertEqual(second["models"][0]["parallel"], 2)
        self.assertIs(type(second["models"][0]["parallel"]), int)
        self.assertNotIn("kv", second["models"][0])

    def test_qwen_pair_parallel(self):
        # qwen-pair: both Qwen servers follow PARALLEL (default 1).
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        port = free_port()
        out = self.run_serve(port, profile="qwen-pair", DRY_RUN="1", PARALLEL="2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertEqual(blocks[0][1]["models"][0]["parallel"], 2)
        self.assertEqual(blocks[1][1]["models"][0]["parallel"], 2)

    def test_duo_bad_port2(self):
        out = self.run_serve(free_port(), profile="duo", DRY_RUN="1", PORT2="x")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("PORT2 must be a number", out.stderr)

    def test_duo_needs_daemon(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        out = self.run_serve(free_port(), profile="duo", BASALT_DIR=str(basalt_dir))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("llm-serve: duo runs two background servers: "
                      "use llm-serve -d duo", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_pair_port2_same_as_port(self):
        for profile in ("qwen-pair", "duo"):
            port = free_port()
            out = self.run_serve(port, profile=profile, DRY_RUN="1", PORT2=str(port))
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
            self.assertIn("PORT2 must differ from PORT", out.stderr)

    def test_pair_port2_out_of_range(self):
        for port2 in ("70000", "0"):
            out = self.run_serve(free_port(), profile="qwen-pair", DRY_RUN="1", PORT2=port2)
            self.assertEqual(out.returncode, 1, f"{port2}: {out.stdout}{out.stderr}")
            self.assertIn("between 1 and 65535", out.stderr)

    def test_pair_port2_busy(self):
        # A listener held open by this test: bind to 0 and take the port, so no
        # free_port()-style gap lets another process claim it in between.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        busy_port = listener.getsockname()[1]
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        out = self.run_serve(free_port(), profile="qwen-pair",
                             PORT2=str(busy_port), BASALT_DIR=str(basalt_dir))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(f"already listening on port {busy_port}", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_pair_ignores_inherited_instance(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        out = self.run_serve(free_port(), profile="qwen-pair", DRY_RUN="1",
                             LLM_SERVE_INSTANCE="foo")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        blocks = self.pair_configs(out.stdout)
        self.assertEqual(len(blocks), 2, out.stdout)
        self.assertTrue(blocks[0][0].endswith("/basalt-qwen.json"), blocks[0][0])
        self.assertTrue(blocks[1][0].endswith("/basalt-qwen-gpu1.json"), blocks[1][0])

    def test_invalid_instance(self):
        out = self.run_serve(free_port(), profile="qwen", LLM_SERVE_INSTANCE="a b")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("LLM_SERVE_INSTANCE", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_invalid_vision_refuses_before_starting(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        self.write_holders()
        for bad in ("gpu", "-1", "1.5", "GPU0"):
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile="qwen", VISION=bad,
                                     BASALT_DIR=str(basalt_dir), DRY_RUN=dry)
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("VISION must be", out.stderr)
                self.assertNotIn(MARKER, out.stdout)
                self.assertNotIn(str(basalt), out.stdout)
        self.assertFalse(self.logs.exists())

    def test_invalid_gpus_refuses_before_starting(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        self.write_holders()
        profiles = (
            ("qwen", {"BASALT_DIR": str(basalt_dir)}),
            ("deepseek", {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}),
        )
        for profile, extra in profiles:
            for bad in ("0 1", "0,,1", "a", "-1", "0,1,"):
                for dry in ("0", "1"):
                    out = self.run_serve(free_port(), profile=profile, GPUS=bad,
                                         DRY_RUN=dry, **extra)
                    self.assertEqual(out.returncode, 1,
                                     f"{profile} {bad!r}: {out.stdout}{out.stderr}")
                    self.assertIn("GPUS must be", out.stderr)
                    self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_auto_gpus_refuses_before_starting(self):
        # GPUS=auto was removed in Basalt 0.5.7: it is refused with its own
        # message, before the GPU wait or any start (also under DRY_RUN).
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        self.write_holders()
        profiles = (
            ("qwen", {"BASALT_DIR": str(basalt_dir)}),
            ("deepseek", {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}),
        )
        for profile, extra in profiles:
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile=profile, GPUS="auto",
                                     DRY_RUN=dry, **extra)
                self.assertEqual(out.returncode, 1,
                                 f"{profile} dry={dry}: {out.stdout}{out.stderr}")
                self.assertIn("auto was removed in Basalt 0.5.7", out.stderr)
                self.assertNotIn("GPUS must be", out.stderr)
                self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_invalid_gpu_mode_refuses_before_starting(self):
        # GPU_MODE must be peer, split or pool; tensor, x and the empty string all
        # refuse before the GPU wait or any start (also under DRY_RUN). GPUS is
        # multi-card here, so the mode value itself is what the regex rejects.
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        self.write_holders()
        profiles = (
            ("qwen", {"BASALT_DIR": str(basalt_dir)}),
            ("deepseek", {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}),
        )
        for profile, extra in profiles:
            for bad in ("tensor", "x", ""):
                for dry in ("0", "1"):
                    out = self.run_serve(free_port(), profile=profile, GPUS="0,1",
                                         GPU_MODE=bad, DRY_RUN=dry, **extra)
                    self.assertEqual(out.returncode, 1, f"{profile} {bad!r} dry={dry}: "
                                                        f"{out.stdout}{out.stderr}")
                    self.assertIn("GPU_MODE must be peer, split or pool", out.stderr)
                    self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_gpu_mode_one_card_refuses(self):
        # A set GPU_MODE needs two or more cards: with a single card Basalt 0.5.7
        # makes gpu-mode an error, so the launcher refuses it (also under DRY_RUN).
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        self.write_holders()
        profiles = (
            ("qwen", {"BASALT_DIR": str(basalt_dir)}),
            ("deepseek", {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}),
        )
        for profile, extra in profiles:
            for mode in ("peer", "split"):
                for dry in ("0", "1"):
                    out = self.run_serve(free_port(), profile=profile, GPUS="1",
                                         GPU_MODE=mode, DRY_RUN=dry, **extra)
                    self.assertEqual(out.returncode, 1, f"{profile} {mode} dry={dry}: "
                                                        f"{out.stdout}{out.stderr}")
                    self.assertIn("GPU_MODE needs GPUS with two or more cards", out.stderr)
                    self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_gpu_mode_pool_deepseek_refuses(self):
        # pool is for qwen only: deepseek with GPU_MODE=pool on two cards is
        # refused before any start (also under DRY_RUN).
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_python.chmod(0o755)
        self.write_holders()
        out = self.run_serve(free_port(), profile="deepseek", GPUS="0,1",
                             GPU_MODE="pool", DRY_RUN="1", BASALT_DS_DIR=str(ds_dir),
                             BASALT_DS_PYTHON=str(ds_python))
        self.assertEqual(out.returncode, 1, f"{out.stdout}{out.stderr}")
        self.assertIn("GPU_MODE=pool is for qwen only", out.stderr)
        self.assertNotIn(MARKER, out.stdout)

    def test_qwen_conversation_cache(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        engine = self.dry_run_config("qwen")["engine"]
        for key, want in (("conversation-cache-mib", 16384),
                          ("conversation-cache-slots", 4),
                          ("conversation-cache-min-tokens", 32768),
                          ("conversation-cache-disk-mib", 65536)):
            self.assertEqual(engine[key], want, key)
            self.assertIs(type(engine[key]), int, key)
        # The qwen-basalt alias is qwen: same defaults.
        engine = self.dry_run_config("qwen-basalt")["engine"]
        self.assertEqual(engine["conversation-cache-mib"], 16384)
        self.assertEqual(engine["conversation-cache-slots"], 4)
        # RAM tier off: its key goes, but min-tokens stays while the disk tier is on.
        engine = self.dry_run_config("qwen", CONV_CACHE_MIB="0", CONV_CACHE_DISK_MIB="65536",
                                     CONV_CACHE_MIN_TOKENS="65536")["engine"]
        self.assertNotIn("conversation-cache-mib", engine)
        self.assertNotIn("conversation-cache-slots", engine)
        self.assertEqual(engine["conversation-cache-disk-mib"], 65536)
        self.assertEqual(engine["conversation-cache-min-tokens"], 65536)
        # 0 slots is accepted once the RAM tier is off: the launcher skips that rule.
        engine = self.dry_run_config("qwen", CONV_CACHE_MIB="0", CONV_CACHE_SLOTS="0")["engine"]
        self.assertNotIn("conversation-cache-mib", engine)
        self.assertNotIn("conversation-cache-slots", engine)
        engine = self.dry_run_config("qwen", CONV_CACHE_DISK_MIB="0")["engine"]
        self.assertNotIn("conversation-cache-disk-mib", engine)
        self.assertEqual(engine["conversation-cache-mib"], 16384)
        self.assertEqual(engine["conversation-cache-min-tokens"], 32768)
        # Both tiers off: no key at all, whatever min-tokens says.
        engine = self.dry_run_config("qwen", CONV_CACHE_MIB="0", CONV_CACHE_DISK_MIB="0",
                                     CONV_CACHE_MIN_TOKENS="65536")["engine"]
        for key in ("conversation-cache-mib", "conversation-cache-slots",
                    "conversation-cache-min-tokens", "conversation-cache-disk-mib"):
            self.assertNotIn(key, engine)
        engine = self.dry_run_config("qwen", CONV_CACHE_MIB="2048", CONV_CACHE_SLOTS="8",
                                     CONV_CACHE_MIN_TOKENS="4096",
                                     CONV_CACHE_DISK_MIB="131072")["engine"]
        for key, want in (("conversation-cache-mib", 2048),
                          ("conversation-cache-slots", 8),
                          ("conversation-cache-min-tokens", 4096),
                          ("conversation-cache-disk-mib", 131072)):
            self.assertEqual(engine[key], want, key)
            self.assertIs(type(engine[key]), int, key)

    def test_invalid_conversation_cache_refuses_before_starting(self):
        basalt_dir = self.tmp / "basalt-dir"
        (basalt_dir / "bin").mkdir(parents=True)
        basalt = basalt_dir / "bin" / "basalt"
        basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        basalt.chmod(0o755)
        self.write_holders()
        for name in ("CONV_CACHE_MIB", "CONV_CACHE_MIN_TOKENS", "CONV_CACHE_DISK_MIB",
                     "CONV_CACHE_SLOTS"):
            # "" stays refused (an explicitly set value wins over the profile
            # default), "012" has a leading zero and "1000000000" is more than
            # 9 digits.
            for bad in ("-1", "1.5", "abc", "", "012", "1000000000"):
                for dry in ("0", "1"):
                    out = self.run_serve(free_port(), profile="qwen", BASALT_DIR=str(basalt_dir),
                                         DRY_RUN=dry, **{name: bad})
                    self.assertEqual(out.returncode, 1, f"{name}={bad!r}: {out.stdout}{out.stderr}")
                    self.assertIn(f"{name} must be a non-negative integer of at most 9 digits (got: {bad})", out.stderr)
                    self.assertNotIn(MARKER, out.stdout)
                    self.assertNotIn(str(basalt), out.stdout)
        # 0 slots is refused with its own message: CONV_CACHE_MIB=0 is how the
        # RAM tier gets turned off, not a slot count of zero.
        for dry in ("0", "1"):
            out = self.run_serve(free_port(), profile="qwen", BASALT_DIR=str(basalt_dir),
                                 DRY_RUN=dry, CONV_CACHE_SLOTS="0")
            self.assertEqual(out.returncode, 1, f"dry={dry}: {out.stdout}{out.stderr}")
            self.assertIn("CONV_CACHE_SLOTS must be at least 1 (got: 0)", out.stderr)
            self.assertNotIn(MARKER, out.stdout)
            self.assertNotIn(str(basalt), out.stdout)
        self.assertFalse(self.logs.exists())

    def test_deepseek_basalt_conversation_cache(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        # DeepSeek prompts cost about 30x less KV than Qwen's, so its cache
        # defaults are smaller: 2048 / 8192 / 16384.
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        engine = self.dry_run_config("deepseek", **env)["engine"]
        for key, want in (("conversation-cache-mib", 2048),
                          ("conversation-cache-slots", 16),
                          ("conversation-cache-min-tokens", 8192),
                          ("conversation-cache-disk-mib", 16384)):
            self.assertEqual(engine[key], want, key)
            self.assertIs(type(engine[key]), int, key)
        engine = self.dry_run_config("deepseek", CONV_CACHE_MIB="1024", CONV_CACHE_SLOTS="32",
                                     CONV_CACHE_MIN_TOKENS="512",
                                     CONV_CACHE_DISK_MIB="2048", **env)["engine"]
        for key, want in (("conversation-cache-mib", 1024),
                          ("conversation-cache-slots", 32),
                          ("conversation-cache-min-tokens", 512),
                          ("conversation-cache-disk-mib", 2048)):
            self.assertEqual(engine[key], want, key)
            self.assertIs(type(engine[key]), int, key)
        # Only one knob set: it wins, the other three still take deepseek defaults.
        engine = self.dry_run_config("deepseek", CONV_CACHE_MIB="4096", **env)["engine"]
        for key, want in (("conversation-cache-mib", 4096),
                          ("conversation-cache-slots", 16),
                          ("conversation-cache-min-tokens", 8192),
                          ("conversation-cache-disk-mib", 16384)):
            self.assertEqual(engine[key], want, key)
        # The deepseek-basalt alias is deepseek: same defaults.
        engine = self.dry_run_config("deepseek-basalt", **env)["engine"]
        self.assertEqual(engine["conversation-cache-mib"], 2048)
        self.assertEqual(engine["conversation-cache-slots"], 16)
        # 0 slots is accepted once the RAM tier is off: the launcher skips that rule.
        engine = self.dry_run_config("deepseek", CONV_CACHE_MIB="0", CONV_CACHE_SLOTS="0",
                                     **env)["engine"]
        self.assertNotIn("conversation-cache-mib", engine)
        self.assertNotIn("conversation-cache-slots", engine)
        # RAM tier off: its key goes, min-tokens stays while the disk tier is on.
        engine = self.dry_run_config("deepseek", CONV_CACHE_MIB="0", **env)["engine"]
        self.assertNotIn("conversation-cache-mib", engine)
        self.assertNotIn("conversation-cache-slots", engine)
        self.assertEqual(engine["conversation-cache-min-tokens"], 8192)
        self.assertEqual(engine["conversation-cache-disk-mib"], 16384)
        # Both tiers off: no key at all, whatever min-tokens says.
        engine = self.dry_run_config("deepseek", CONV_CACHE_MIB="0", CONV_CACHE_DISK_MIB="0",
                                     CONV_CACHE_MIN_TOKENS="65536", **env)["engine"]
        for key in ("conversation-cache-mib", "conversation-cache-slots",
                    "conversation-cache-min-tokens", "conversation-cache-disk-mib"):
            self.assertNotIn(key, engine)
        # Deepseek validates the knobs too, before Basalt starts.
        self.write_holders()
        for name in ("CONV_CACHE_MIB", "CONV_CACHE_MIN_TOKENS", "CONV_CACHE_DISK_MIB",
                     "CONV_CACHE_SLOTS"):
            for bad in ("-1", "1.5", "abc", "", "012", "1000000000"):
                for dry in ("0", "1"):
                    out = self.run_serve(free_port(), profile="deepseek",
                                         BASALT_DS_DIR=str(ds_dir),
                                         BASALT_DS_PYTHON=str(ds_python),
                                         DRY_RUN=dry, **{name: bad})
                    self.assertEqual(out.returncode, 1, f"{name}={bad!r}: {out.stdout}{out.stderr}")
                    self.assertIn(f"{name} must be a non-negative integer of at most 9 digits "
                                  f"(got: {bad})", out.stderr)
                    self.assertNotIn(MARKER, out.stdout)
                    self.assertNotIn(str(ds_basalt), out.stdout)
        # And 0 slots refuses while the RAM tier is on, with its own message.
        for dry in ("0", "1"):
            out = self.run_serve(free_port(), profile="deepseek", CONV_CACHE_SLOTS="0",
                                 BASALT_DS_DIR=str(ds_dir), BASALT_DS_PYTHON=str(ds_python),
                                 DRY_RUN=dry)
            self.assertEqual(out.returncode, 1, f"dry={dry}: {out.stdout}{out.stderr}")
            self.assertIn("CONV_CACHE_SLOTS must be at least 1 (got: 0)", out.stderr)
            self.assertNotIn(MARKER, out.stdout)
            self.assertNotIn(str(ds_basalt), out.stdout)
        self.assertFalse(self.logs.exists())

    def test_qwen_llama_ignores_conversation_cache(self):
        out = self.run_serve(free_port(), profile="qwen-llama", DRY_RUN="1",
                             CONV_CACHE_MIB="abc", CONV_CACHE_MIN_TOKENS="abc",
                             CONV_CACHE_DISK_MIB="abc", CONV_CACHE_SLOTS="abc")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("conversation-cache", out.stdout)

    def test_deepseek_llama_ignores_conversation_cache(self):
        out = self.run_serve(free_port(), profile="deepseek-llama", DRY_RUN="1",
                             MOE_CACHE_MIB="65536",
                             CONV_CACHE_MIB="abc", CONV_CACHE_MIN_TOKENS="abc",
                             CONV_CACHE_DISK_MIB="abc", CONV_CACHE_SLOTS="abc")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("conversation-cache", out.stdout)

    def test_deepseek_maya_ignores_conversation_cache(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        maya_dir = self.maya_dir_with({"args": ["--max-context", "524288"]})
        out = self.run_serve(free_port(), profile="deepseek-maya", DRY_RUN="1",
                             MAYA_DIR=maya_dir, CONV_CACHE_MIB="abc", CONV_CACHE_SLOTS="abc")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("conversation-cache", out.stdout)

    def test_deepseek_basalt_vision(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        cfg = self.dry_run_config("deepseek", **env)
        self.assertEqual(cfg["engine"]["vision"], "dynamic")
        self.assertNotIn("vision", cfg["server"])
        self.assertTrue(cfg["models"][0]["model"].endswith("UD-Q2_K_XL.vision.basalt"),
                        cfg["models"][0]["model"])
        for value, want in (("cpu", "cpu"), ("off", "off"), ("1", 1), ("dynamic", "dynamic")):
            engine = self.dry_run_config("deepseek", VISION=value, **env)["engine"]
            self.assertEqual(engine["vision"], want, value)
            self.assertIs(type(engine["vision"]), type(want), value)

    def test_deepseek_basalt_gpus(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text("#!/bin/sh\nexit 0\n")
        ds_basalt.chmod(0o755)
        ds_python = self.tmp / "basalt-ds-python"
        ds_python.write_text("#!/bin/sh\nexit 0\n")
        ds_python.chmod(0o755)
        env = {"BASALT_DS_DIR": str(ds_dir), "BASALT_DS_PYTHON": str(ds_python)}
        cfg = self.dry_run_config("deepseek", **env)
        # default GPUS is 0,1 (two cards): gpu-mode written, peer for deepseek
        self.assertEqual(cfg["models"][0]["gpu"], "0,1")
        self.assertEqual(cfg["models"][0]["gpu-mode"], "peer")
        for value, want in (("0", "0"), ("1,0", "1,0"), ("all", "all")):
            gpu = self.dry_run_config("deepseek", GPUS=value, **env)["models"][0]["gpu"]
            self.assertEqual(gpu, want, value)
            self.assertIs(type(gpu), str, value)
        for value in ("0,1", "1,0", "all"):
            self.assertEqual(
                self.dry_run_config("deepseek", GPUS=value, **env)["models"][0]["gpu-mode"],
                "peer", value)
        self.assertNotIn("gpu-mode", self.dry_run_config("deepseek", GPUS="0", **env)["models"][0])
        model = self.dry_run_config("deepseek", GPUS="0,1", GPU_MODE="split", **env)["models"][0]
        self.assertEqual(model["gpu-mode"], "split")

    def test_deepseek_basalt_invalid_vision_refuses_before_starting(self):
        ds_dir = self.tmp / "basalt-ds-dir"
        (ds_dir / "bin").mkdir(parents=True)
        ds_basalt = ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        self.write_holders()
        for bad in ("gpu", "-1", "1.5", "GPU0", "on"):
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile="deepseek", VISION=bad,
                                     BASALT_DS_DIR=str(ds_dir), DRY_RUN=dry)
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("deepseek: VISION must be", out.stderr)
                self.assertNotIn(MARKER, out.stdout)
                self.assertNotIn(str(ds_basalt), out.stdout)
        self.assertFalse(self.logs.exists())

    def maya_dir_with(self, template):
        maya_dir = self.tmp / "maya-dir"
        maya_dir.mkdir(exist_ok=True)
        (maya_dir / "maya-ds4.json").write_text(json.dumps(template) + "\n")
        return str(maya_dir)

    def test_deepseek_maya_vision(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        template = {"args": ["--max-context", "131072", "--vision", "off",
                             "--reserve-mib", "4096", "--ablate", "refusal.gguf",
                             "--ablate-default", "0.5"],
                    "ablate": {"refusal": 1}, "sampling": {"ablate": 2}}
        maya_dir = self.maya_dir_with(template)
        for vision, want in ((None, "on"), ("on", "on"), ("dynamic", "on"), ("off", "off")):
            extra = {"MAYA_DIR": maya_dir, "CTX": "65536"}
            if vision is not None:
                extra["VISION"] = vision
            cfg = self.dry_run_config("deepseek-maya", **extra)
            args = cfg["args"]
            self.assertEqual(args.count("--vision"), 1, args)
            self.assertEqual(args[args.index("--vision") + 1], want, vision)
            # ablation still stripped, ctx/reserve still replaced
            self.assertEqual(args, ["--max-context", "65536", "--vision", want,
                                    "--reserve-mib", "3072"])
            self.assertNotIn("ablate", cfg)
            self.assertNotIn("ablate", cfg["sampling"])
        # a template without --vision gets it appended
        maya_dir = self.maya_dir_with({"args": ["--max-context", "131072"]})
        for vision, want in ((None, "on"), ("off", "off")):
            extra = {"MAYA_DIR": maya_dir}
            if vision is not None:
                extra["VISION"] = vision
            args = self.dry_run_config("deepseek-maya", **extra)["args"]
            self.assertEqual(args, ["--max-context", "524288", "--vision", want])

    def test_deepseek_maya_invalid_vision_refuses_before_starting(self):
        maya_dir = self.maya_dir_with({"args": ["--vision", "off"]})
        self.write_holders()
        for bad in ("cpu", "1", "gpu"):
            for dry in ("0", "1"):
                out = self.run_serve(free_port(), profile="deepseek-maya", VISION=bad,
                                     MAYA_DIR=maya_dir, DRY_RUN=dry)
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("deepseek-maya: VISION must be on, dynamic or off", out.stderr)
                self.assertNotIn("maya.py", out.stdout)
        self.assertFalse(self.logs.exists())

    def test_qwen_rejects_on(self):
        out = self.run_serve(free_port(), profile="qwen", VISION="on", DRY_RUN="1")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("VISION must be off, dynamic, cpu or a GPU number", out.stderr)


class LlmServeStatsTest(unittest.TestCase):
    """--stats passes every --port it is given, in order, on to llm-stats."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-serve-stats-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # bin/llm-serve copied next to a stub llm-stats: llm-serve resolves
        # ENGINES as the parent of its script's real directory, so the copy
        # calls the stub instead of the real llm-stats.
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        serve = self.bin / "llm-serve"
        shutil.copy(SCRIPT, serve)
        serve.chmod(0o755)
        stats = self.bin / "llm-stats"
        stats.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\nexit 0\n")
        stats.chmod(0o755)
        self.logs = self.tmp / "logs"
        self.logs.mkdir()
        # Stub `ss` first on PATH: the real machine has live servers listening
        # on 8000/8001 that these tests must never see.
        self.stub_bin = self.tmp / "stub"
        self.stub_bin.mkdir()
        ss = self.stub_bin / "ss"
        ss.write_text("#!/bin/sh\nexit 0\n")
        ss.chmod(0o755)
        self.procs = []

    def tearDown(self):
        # Kill only by the pids we started: a name or pattern kill could match
        # this test runner itself.
        for p in self.procs:
            try:
                os.kill(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()

    def fake_server(self, port):
        # A session leader named *basalt* (see is_our_cmd), like a real
        # setsid-launched server, plus the pid file find_servers reads:
        # "<pid> <starttime>" with starttime field 22 of /proc/<pid>/stat.
        p = subprocess.Popen(["setsid", "bash", "-c", "exec -a basalt sleep 60"])
        self.procs.append(p)
        cmdline = Path(f"/proc/{p.pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv0 = cmdline.read_bytes().split(b"\0", 1)[0]
            except OSError:
                argv0 = b""
            if argv0 == b"basalt":
                break  # exec -a has happened: the name is final
            if time.monotonic() > deadline:
                self.fail(f"fake server on port {port} never renamed itself")
            time.sleep(0.05)
        stat = Path(f"/proc/{p.pid}/stat").read_text()
        rest = stat.rsplit(") ", 1)[1]  # remainder starts at field 3
        starttime = rest.split()[19]  # so field 22 is at index 19
        (self.logs / f"serve-{port}.pid").write_text(f"{p.pid} {starttime}\n")

    def run_stats(self, *args, extra_env=None):
        env = {
            "PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "LOG_DIR": str(self.logs),
        }
        if extra_env:
            env.update(extra_env)
        out = subprocess.run(
            [str(self.bin / "llm-serve"), "--stats", *args],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return out.stdout.split()

    def test_discovers_every_pid_file_server_in_order(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(self.run_stats(),
                         ["--port", "9101", "--port", "9102",
                          "--rediscover", str(self.bin / "llm-serve")])

    def test_no_servers_falls_back_to_default_port(self):
        self.assertEqual(self.run_stats(),
                         ["--port", "8000", "--rediscover", str(self.bin / "llm-serve")])

    def test_single_port_flag_skips_discovery(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(self.run_stats("--port", "9000"), ["--port", "9000"])

    def test_every_port_flag_is_passed_on(self):
        self.fake_server(9101)
        self.assertEqual(
            self.run_stats("--port", "9000", "--port=9001"),
            ["--port", "9000", "--port", "9001"],
        )

    def test_extra_args_follow_the_ports(self):
        self.fake_server(9101)
        self.assertEqual(
            self.run_stats("--once"),
            ["--port", "9101", "--rediscover", str(self.bin / "llm-serve"), "--once"],
        )

    def test_remote_host_skips_discovery(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(
            self.run_stats("--host", "10.0.0.5"),
            ["--port", "8000", "--host", "10.0.0.5"],
        )

    def test_local_host_still_discovers(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(
            self.run_stats("--host", "127.0.0.1"),
            ["--port", "9101", "--port", "9102",
             "--rediscover", str(self.bin / "llm-serve"), "--host", "127.0.0.1"],
        )

    def test_env_port_skips_discovery(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(
            self.run_stats(extra_env={"PORT": "9200"}),
            ["--port", "9200"],
        )

    def run_ports(self):
        # --ports the way run_stats runs --stats: the same env, so the same stub `ss`
        env = {
            "PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "LOG_DIR": str(self.logs),
        }
        out = subprocess.run(
            [str(self.bin / "llm-serve"), "--ports"],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return out.stdout.splitlines()

    def test_ports_prints_every_server_in_order_with_its_pid(self):
        self.fake_server(9101)
        self.fake_server(9102)
        self.assertEqual(self.run_ports(),
                         [f"9101 {self.procs[0].pid}", f"9102 {self.procs[1].pid}"])

    def test_ports_prints_nothing_and_exits_0_when_no_server_runs(self):
        self.assertEqual(self.run_ports(), [])

    def stub_ss(self, *specs, alive_only=False):
        # Rewrite the stub `ss` so it reports these (port, pid) pairs, in the
        # line format of `ss -ltnpH`. With alive_only, each line is guarded by
        # `kill -0 <pid>`, so a listener disappears from `ss` once its pid dies.
        script = ["#!/bin/sh"]
        for port, pid in specs:
            line = (f'LISTEN 0 256 127.0.0.1:{port} 0.0.0.0:* '
                    f'users:(("python",pid={pid},fd=3))')
            guard = f"kill -0 {pid} 2>/dev/null && " if alive_only else ""
            script.append(f"{guard}printf '%s\\n' '{line}'")
        (self.stub_bin / "ss").write_text("\n".join(script) + "\n")

    def fake_listener(self, port, argv0, *args):
        # A process running with argv[0] replaced by argv0 and args following it,
        # like a real server started under its own name; the stub `ss` claims the
        # pid listens on port (find_servers only reads its argv, never the socket).
        sleep = "import time; time.sleep(600)"
        p = subprocess.Popen(
            ["bash", "-c", 'exec -a "$0" "$@"', argv0, sys.executable, "-c", sleep, *args]
        )
        self.procs.append(p)
        cmdline = Path(f"/proc/{p.pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv = cmdline.read_bytes().split(b"\0")
            except OSError:
                argv = []
            if argv and argv[0] == argv0.encode():
                break  # exec -a has happened: the argv is final
            if time.monotonic() > deadline:
                self.fail(f"fake listener on port {port} never renamed itself")
            time.sleep(0.05)
        self.stub_ss((port, p.pid))
        return p.pid

    def test_ports_ignores_a_pytest_run_under_a_basalt_path(self):
        # The old substring match took the "basalt" of the venv path of a pytest
        # run in the Basalt tree for a server on a random port.
        self.fake_listener(9311, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "pytest", "serve/tests", "-q")
        self.assertEqual(self.run_ports(), [])

    def test_ports_prints_the_basalt_python_server(self):
        pid = self.fake_listener(9312, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                                 "-m", "serve.server", "--engine-bin", "/x/bin/basalt")
        self.assertEqual(self.run_ports(), [f"9312 {pid}"])

    def test_ports_ignores_basalt_mock_engine_servers(self):
        # Basalt's own test suite starts `python -m serve.server --mock-engine
        # --port <random>` for a few seconds; it is not one of our servers.
        self.fake_listener(9315, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "serve.server", "--mock-engine", "--port", "9315")
        self.assertEqual(self.run_ports(), [])

    def test_ports_prints_llama_server_named_by_argv0(self):
        pid = self.fake_listener(9313, "llama-server")
        self.assertEqual(self.run_ports(), [f"9313 {pid}"])

    def test_ports_ignores_a_helper_named_after_basalt(self):
        self.fake_listener(9314, "/x/bin/basalt-helper")
        self.assertEqual(self.run_ports(), [])

    def run_stop(self, *args):
        # --stop the way run_ports runs --ports: the same env, so the same stub
        # `ss` (only the pairs stub_ss wrote) first on PATH. A stub `pgrep` that
        # exits 1 makes the global pgrep in --stop find nothing, so it can never
        # signal a real llama-server running on this machine. The timeout is
        # above the 30 s port-release wait llm-serve does after a stop: the
        # stub `ss` still reports the (now dead) listener, so that loop runs
        # to its end before --stop returns.
        pgrep = self.stub_bin / "pgrep"
        pgrep.write_text("#!/bin/sh\nexit 1\n")
        pgrep.chmod(0o755)
        env = {
            "PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "LOG_DIR": str(self.logs),
        }
        return subprocess.run(
            [str(self.bin / "llm-serve"), "--stop", *args],
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )

    def test_stop_port_leaves_a_pytest_run_under_a_basalt_path(self):
        # --stop finds this pid through `ss`: the old substring match took the
        # "basalt" of the venv path and TERMed a pytest run in the Basalt tree.
        self.fake_listener(9331, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "pytest", "serve/tests", "-q")
        out = self.run_stop("9331")
        self.assertIsNone(self.procs[-1].poll(),
                          "pytest run under a basalt path was killed")
        self.assertIn("not a server we manage", out.stdout + out.stderr)
        self.assertNotEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_stop_port_leaves_a_mock_engine_server(self):
        # Basalt's own test suite runs `python -m serve.server --mock-engine
        # --port <random>`; --stop must leave that test server alone.
        self.fake_listener(9332, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "serve.server", "--mock-engine", "--port", "9332")
        out = self.run_stop("9332")
        self.assertIsNone(self.procs[-1].poll(),
                          "mock-engine test server was killed")
        self.assertIn("not a server we manage", out.stdout + out.stderr)
        self.assertNotEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_stop_all_leaves_a_pytest_run_under_a_basalt_path(self):
        # Bare --stop sweeps every `ss` listener: the same pytest run must not
        # be swept away by the old substring match.
        self.fake_listener(9333, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "pytest", "serve/tests", "-q")
        out = self.run_stop()
        self.assertIsNone(self.procs[-1].poll(),
                          "pytest run under a basalt path was killed")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_stop_port_stops_the_basalt_python_server(self):
        # The legitimate Basalt server (argv is `python -m serve.server` under
        # a basalt path) is still a server we manage: --stop must signal it.
        self.fake_listener(9334, "/x/basalt-builds/basalt-pool/.venv/bin/python",
                           "-m", "serve.server", "--engine-bin", "/x/bin/basalt")
        p = self.procs[-1]
        # Let the stub `ss` drop the listener once the pid is gone, so the
        # port-release wait ends as soon as the server is down.
        self.stub_ss((9334, p.pid), alive_only=True)
        # Run --stop on a side thread that lets this test reap the fake
        # process while it runs: our own child stays kill -0-able as a zombie
        # until reaped, and llm-serve's TERM wait would otherwise spin its
        # full 30 s on a pid that is already dead.
        results = []

        def capture_stop():
            try:
                results.append(self.run_stop("9334"))
            except BaseException as exc:
                results.append(exc)

        stop = threading.Thread(target=capture_stop)
        stop.start()
        deadline = time.monotonic() + 40
        while p.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        stop.join(timeout=90)
        self.assertFalse(stop.is_alive(), "--stop did not finish")
        self.assertIsNotNone(p.poll(), "basalt python server survived --stop")
        self.assertEqual(len(results), 1, "--stop thread produced no result")
        result = results[0]
        streams = (result.stdout + result.stderr
                   if isinstance(result, subprocess.CompletedProcess)
                   else str(result))
        self.assertNotIsInstance(result, BaseException, streams)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Stopped.", result.stdout, result.stdout + result.stderr)


class LlmServeOpencodeSyncTest(unittest.TestCase):
    """OPENCODE_SYNC=limit updates only the context limit of that port's model."""

    def setUp(self):
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-serve-sync-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        self.stub.mkdir()
        # Stub nvidia-smi whose data file never exists: the query fails (rc 2),
        # so llm-serve starts without the GPU check (fail open).
        nvidia = self.stub / "nvidia-smi"
        nvidia.write_text(NVIDIA_STUB.replace("__DATA__", str(self.tmp / "no-nvidia.csv")))
        nvidia.chmod(0o755)
        self.logs = self.tmp / "logs"
        self.logs.mkdir()
        # Fake Basalt deepseek binary and python: they print the marker and exit,
        # so the (non-DRY_RUN) start returns on its own; nothing is left running.
        self.ds_dir = self.tmp / "basalt-ds-dir"
        (self.ds_dir / "bin").mkdir(parents=True)
        ds_basalt = self.ds_dir / "bin" / "basalt"
        ds_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        ds_basalt.chmod(0o755)
        self.ds_python = self.tmp / "basalt-ds-python"
        self.ds_python.write_text(f"#!/bin/sh\necho {MARKER}\n")
        self.ds_python.chmod(0o755)
        # Temp opencode.json (never the real ~/.config one): llamacpp serves
        # port_a, llamacpp2 serves port_b, both know deepseek-v4.1-flash;
        # "other" on port_c has "models": [], a shape jq must never index.
        self.port_a = free_port()
        self.port_b = free_port()
        self.port_c = free_port()
        self.cfg = self.tmp / "opencode.json"
        self.cfg.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": {
                "llamacpp": {
                    "options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                    "models": {
                        "qwen3.8-flash-next": {"limit": {"context": 111}},
                        "deepseek-v4.1-flash": {"limit": {"context": 111}},
                    },
                },
                "llamacpp2": {
                    "options": {"baseURL": f"http://127.0.0.1:{self.port_b}/v1"},
                    "models": {"deepseek-v4.1-flash": {"limit": {"context": 222}}},
                },
                "other": {
                    "options": {"baseURL": f"http://127.0.0.1:{self.port_c}/v1"},
                    "models": [],
                },
            },
        }, indent=2) + "\n")

    def run_deepseek(self, port, **env):
        base = {
            "PATH": f"{self.stub}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "MODELS": str(self.tmp / "models"),
            "LOG_DIR": str(self.logs),
            "PORT": str(port),
            "BASALT_DS_DIR": str(self.ds_dir),
            "BASALT_DS_PYTHON": str(self.ds_python),
            "OPENCODE_CONFIG_FILE": str(self.cfg),
        }
        base.update(env)
        return subprocess.run([str(SCRIPT), "deepseek"], capture_output=True,
                              text=True, timeout=30, env=base)

    def test_opencode_sync_limit_updates_only_that_port(self):
        out = self.run_deepseek(self.port_b, OPENCODE_SYNC="limit", PARALLEL="2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertIn("opencode: llamacpp2/deepseek-v4.1-flash context -> 716800",
                      out.stdout)
        cfg = json.loads(self.cfg.read_text())
        providers = cfg["provider"]
        self.assertEqual(providers["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(providers["llamacpp"]["models"]["qwen3.8-flash-next"]["limit"]["context"], 111)
        self.assertEqual(providers["llamacpp"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 111)
        self.assertEqual(cfg["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(cfg["small_model"], "llamacpp/qwen3.8-flash-next")

    def test_opencode_sync_limit_no_match(self):
        before = self.cfg.read_bytes()
        port = free_port()  # a third port no provider points at
        out = self.run_deepseek(port, OPENCODE_SYNC="limit", PARALLEL="2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"opencode: no provider on port {port} has "
                      "'deepseek-v4.1-flash'; context limit not updated.", out.stdout)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_opencode_sync_limit_bad_provider(self):
        # Point "other" (whose "models" is []) at the very port being started,
        # so the jq program must index it and exits 5: under set -e an
        # unguarded assignment would abort llm-serve before the server starts.
        cfg = json.loads(self.cfg.read_text())
        cfg["provider"]["other"]["options"]["baseURL"] = f"http://127.0.0.1:{self.port_b}/v1"
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = self.cfg.read_bytes()
        out = self.run_deepseek(self.port_b, OPENCODE_SYNC="limit", PARALLEL="2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertIn("cannot read", out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_opencode_sync_default_unchanged(self):
        out = self.run_deepseek(self.port_b, OPENCODE_SYNC="1", PARALLEL="2",
                                OPENCODE_PROVIDER="llamacpp2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        cfg = json.loads(self.cfg.read_text())
        self.assertEqual(cfg["model"], "llamacpp2/deepseek-v4.1-flash")
        self.assertEqual(cfg["small_model"], "llamacpp2/deepseek-v4.1-flash")
        self.assertEqual(cfg["provider"]["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 716800)


if __name__ == "__main__":
    unittest.main()
