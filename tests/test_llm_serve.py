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
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(os.environ.get("LLM_SERVE_SCRIPT") or ROOT / "bin" / "llm-serve")
# the Basalt build the router profile runs on, same default as the script's
BASALT_TREE = os.environ.get("BASALT_ROUTER_DIR") or os.path.expanduser("~/dev/basalt-builds/basalt-062")
# the Basalt build that runs Qwen4 (its engine lists --max-running); the loader test
# that needs a Qwen4-capable tree skips when this one is missing
BASALT_QWEN4_35B_TREE = os.environ.get("BASALT_QWEN4_35B_TREE") or os.path.expanduser("~/dev/basalt-builds/basalt-qwen4-router")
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
        router_dir = self.tmp / "basalt-router-dir"
        (router_dir / "bin").mkdir(parents=True)
        router_basalt = router_dir / "bin" / "basalt"
        router_basalt.write_text("#!/bin/sh\nexit 0\n")
        router_basalt.chmod(0o755)
        stub_env["BASALT_ROUTER_DIR"] = str(router_dir)
        # the router asks nvidia-smi which cards it has; this stub only answers the
        # compute-apps query, so the router is told the cards here
        stub_env["ROUTER_DS_GPUS"] = "0,1"
        stub_env["ROUTER_QWEN_GPUS"] = "0"
        for profile in ("qwen", "deepseek", "deepseek-maya", "qwen-llama",
                        "deepseek-llama", "qwen-basalt", "deepseek-basalt", "router"):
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

    def router_dir(self, marker=False, list_flags=None):
        # A BASALT_ROUTER_DIR with an executable bin/basalt: router checks for it
        # exactly like deepseek checks BASALT_DS_DIR. marker=True makes it print
        # the launch marker, so a test can see whether it was ever started.
        # list_flags: when a list, the stub answers --list-flags by printing those
        # long flags one per line (exit 0) and falls through to the marker/quiet
        # behaviour for any other call; when None (the default) every call gets the
        # marker or nothing, so --list-flags lists no --max-running (an engine the
        # router treats as old).
        router_dir = self.tmp / "basalt-router-dir"
        (router_dir / "bin").mkdir(parents=True, exist_ok=True)
        basalt = router_dir / "bin" / "basalt"
        if list_flags is None:
            basalt.write_text(f"#!/bin/sh\necho {MARKER}\n" if marker else "#!/bin/sh\nexit 0\n")
        else:
            quoted = " ".join(f"'{f}'" for f in list_flags)
            lines = ["#!/bin/sh", 'case "$1" in', "  --list-flags)",
                     f"    printf '%s\\n' {quoted}", "    ;;",
                     f"  *) echo {MARKER} ;;" if marker else "  *) exit 0 ;;",
                     "esac"]
            basalt.write_text("\n".join(lines) + "\n")
        basalt.chmod(0o755)
        return str(router_dir)

    def write_qwen4_pack(self, path=None):
        # The Qwen4 model file where the router's default QWEN4_35B_PACK looks for
        # it (under $MODELS): ROUTER_QWEN4_35B=1 refuses its absence, and auto
        # resolves to 0 without it. path names an explicit QWEN4_35B_PACK target.
        pack = (Path(path) if path is not None else
                self.models / "qwen4-35b-a3b/basalt/Qwen4-35B-A3B-UD-Q8_K_XL-mtp.basalt")
        pack.parent.mkdir(parents=True, exist_ok=True)
        pack.write_text("pack\n")
        return str(pack)

    def meminfo(self, text):
        # A MemTotal fixture for MODEL_CACHE_MIB's default (kB, like /proc/meminfo).
        # A fresh file per call: one test can hold two of them at a time.
        fd, name = tempfile.mkstemp(prefix="meminfo-", dir=str(self.tmp), text=True)
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        return name

    def router_config(self, stdout):
        # DRY_RUN prints the launch command, then "# <config path>" and the config.
        _, sep, config = stdout.partition("\n# ")
        self.assertTrue(sep, stdout)
        self.assertTrue(config.split("\n", 1)[0].endswith("/basalt-router.json"), config)
        return json.loads(config.split("\n", 1)[1])

    def router_dry_run(self, **env):
        # Returns the whole stdout, the port and the parsed config. The card lists
        # and MemTotal are pinned here so the config tests do not depend on the
        # machine; the tests for those two defaults call llm-serve themselves.
        if shutil.which("jq") is None:
            self.skipTest("jq not found on this machine")
        # Lazy: router_dir() writes to a fixed path, so evaluating it eagerly in a
        # setdefault would clobber a BASALT_ROUTER_DIR the caller already set up.
        if "BASALT_ROUTER_DIR" not in env:
            env["BASALT_ROUTER_DIR"] = self.router_dir()
        # 246 GiB of RAM: the park budget every router config test asserts on.
        env.setdefault("LLM_SERVE_MEMINFO", self.meminfo("MemTotal:       257949696 kB\n"))
        env.setdefault("ROUTER_DS_GPUS", "0,1")
        env.setdefault("ROUTER_QWEN_GPUS", "0")
        port = free_port()
        out = self.run_serve(port, profile="router", DRY_RUN="1", **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(out.stdout.splitlines()[0].endswith("/basalt-router.json"), out.stdout)
        return out, port, self.router_config(out.stdout)

    def router_dry_run_without_cards(self, nvidia_stub, **env):
        # The card variables stay unset, so the card lists come from this stub
        # nvidia-smi (which the GPU-wait tests never see: DRY_RUN stops earlier).
        self.install_nvidia_stub(nvidia_stub)
        port = free_port()
        out = self.run_serve(port, profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=self.router_dir(),
                             LLM_SERVE_MEMINFO=self.meminfo("MemTotal:  1048576 kB\n"), **env)
        return out, port

    def assert_basalt_names_unique(self, models):
        # Basalt answers for an entry under its alias *and* under the base name of
        # its model file, and refuses to serve one name twice: no two entries may
        # name the same file, and no alias may be another entry's file name.
        bases = {m["alias"]: m["model"].rsplit("/", 1)[-1] for m in models}
        self.assertEqual(len(set(bases.values())), len(bases), bases)
        for alias, base in bases.items():
            for other, other_base in bases.items():
                if other != alias:
                    self.assertNotEqual(other_base, alias,
                                        f"{other} would answer to '{alias}' too")

    def test_router_config_defaults(self):
        out, port, cfg = self.router_dry_run()
        self.assertIn(f"{self.tmp}/basalt-router-dir/bin/basalt serve --config "
                      f"{self.logs}/basalt-router.json", out.stdout)
        self.assertEqual(cfg["version"], 2)
        # three entries, the DeepSeek one first (loaded at start); there is no
        # DeepSeek -vision entry: image input costs it no speed, so one entry does
        # both jobs, and every switch between two entries of one pack was a reload
        self.assertEqual([m["alias"] for m in cfg["models"]],
                         ["deepseek-v4.1-flash", "qwen3.8-flash-next",
                          "qwen3.8-flash-next-vision"])
        self.assertNotIn("deepseek-v4.1-flash-vision", json.dumps(cfg))
        by = {m["alias"]: m for m in cfg["models"]}
        # DeepSeek reads the vision pack, and the two Qwen entries must not name
        # the same file - the vision one reads it through a symlink in its cache
        # directory's parent
        self.assertTrue(by["deepseek-v4.1-flash"]["model"]
                        .endswith("DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.vision.basalt"),
                        by["deepseek-v4.1-flash"]["model"])
        self.assertTrue(by["qwen3.8-flash-next"]["model"]
                        .endswith("Qwen3.8-FN-UD-Q4_K_XL.basalt"),
                        by["qwen3.8-flash-next"]["model"])
        qwen_vision_model = by["qwen3.8-flash-next-vision"]["model"]
        self.assertTrue(qwen_vision_model.endswith("Qwen3.8-FN-UD-Q4_K_XL.vision.basalt"),
                        qwen_vision_model)
        self.assertIn("/.cache/basalt/qwen-vision/", qwen_vision_model)
        self.assertNotEqual(qwen_vision_model.rsplit("/", 1)[-1],
                            by["qwen3.8-flash-next"]["model"].rsplit("/", 1)[-1])
        self.assert_basalt_names_unique(cfg["models"])
        # image input: DeepSeek always has it (VISION), Qwen only under -vision
        self.assertEqual(by["deepseek-v4.1-flash"]["vision"], "dynamic")
        self.assertEqual(by["qwen3.8-flash-next"]["vision"], "off")
        self.assertEqual(by["qwen3.8-flash-next-vision"]["vision"], "dynamic")
        # two entries of one pack file may not share a conversation cache
        for alias in ("deepseek-v4.1-flash", "qwen3.8-flash-next"):
            self.assertNotIn("conversation-cache-dir", by[alias], alias)
        self.assertTrue(
            by["qwen3.8-flash-next-vision"]["conversation-cache-dir"]
            .endswith("/.cache/basalt/qwen-vision/conversations"),
            by["qwen3.8-flash-next-vision"]["conversation-cache-dir"])
        # every entry keeps the keys of its own model, and none of them carries
        # slot-full-context: Basalt 0.6.0 removed it, its slots may each use the
        # whole max-context anyway
        entry = by["deepseek-v4.1-flash"]
        self.assertEqual(entry["gpu"], "0,1")
        self.assertEqual(entry["gpu-mode"], "split")
        self.assertEqual(entry["parallel"], 3)
        self.assertNotIn("slot-full-context", entry)
        self.assertEqual(entry["max-context"], 716800)
        self.assertNotIn("kv", entry)
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            entry = by[alias]
            self.assertEqual(entry["gpu"], "0", alias)
            self.assertNotIn("gpu-mode", entry, alias)
            self.assertEqual(entry["kv"], "int8", alias)
            self.assertEqual(entry["parallel"], 2, alias)
            self.assertNotIn("slot-full-context", entry, alias)
            self.assertEqual(entry["max-context"], 262144, alias)
            self.assertIs(entry["resident-experts"], True, alias)
        engine = cfg["engine"]
        self.assertEqual(engine["vram-reserve-mib"], 3072 + 700)
        self.assertEqual(engine["answer-room"], 0)
        # vision moved into every entry; max-context lives on each model too
        self.assertNotIn("vision", engine)
        self.assertNotIn("max-context", engine)
        # each entry keeps the conversation-cache budget of its own model - the
        # deepseek profile's numbers for DeepSeek, qwen's for both Qwen entries -
        # and the engine block never carries one, set or default
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            entry = by[alias]
            self.assertEqual(entry["conversation-cache-mib"], 16384, alias)
            self.assertEqual(entry["conversation-cache-slots"], 4, alias)
            self.assertEqual(entry["conversation-cache-min-tokens"], 32768, alias)
            self.assertEqual(entry["conversation-cache-disk-mib"], 65536, alias)
        deepseek = by["deepseek-v4.1-flash"]
        self.assertEqual(deepseek["conversation-cache-mib"], 2048)
        self.assertEqual(deepseek["conversation-cache-slots"], 16)
        self.assertEqual(deepseek["conversation-cache-min-tokens"], 8192)
        self.assertEqual(deepseek["conversation-cache-disk-mib"], 16384)
        for key in ("conversation-cache-mib", "conversation-cache-slots",
                    "conversation-cache-min-tokens", "conversation-cache-disk-mib"):
            self.assertNotIn(key, engine, key)
        server = cfg["server"]
        self.assertEqual(server["host"], "127.0.0.1")
        self.assertEqual(server["port"], port)
        # half of the fixture's 246 GiB of RAM, in MiB, rounded down
        self.assertEqual(server["model-cache-mib"], 125952)
        self.assertNotIn("idle-sleep", server)

    def test_router_config_overrides(self):
        # One DeepSeek slot and both contexts overridden; no entry gets a
        # slot-full-context key at any slot count (Basalt 0.6.0 removed it);
        # MODEL_CACHE_MIB=0 and IDLE_SLEEP_S=0: both server keys absent;
        # CONV_CACHE_MIB=0 drops the RAM tier keys but keeps the
        # min-tokens one while the disk tier is still on, as the qwen case does.
        _, port, cfg = self.router_dry_run(
            HOST="0.0.0.0", VRAM_RESERVE_MIB="1024", VISION="1", ROUTER_QWEN_GPUS="0,1",
            ROUTER_DS_PARALLEL="1", ROUTER_DS_CTX="131072", ROUTER_QWEN_CTX="65536",
            MODEL_CACHE_MIB="0", IDLE_SLEEP_S="0",
            CONV_CACHE_MIB="0", CONV_CACHE_SLOTS="9", CONV_CACHE_MIN_TOKENS="1024",
            CONV_CACHE_DISK_MIB="2048")
        by = {m["alias"]: m for m in cfg["models"]}
        self.assertEqual(len(cfg["models"]), 3)
        self.assert_basalt_names_unique(cfg["models"])
        self.assertNotIn("deepseek-v4.1-flash-vision", json.dumps(cfg))
        entry = by["deepseek-v4.1-flash"]
        self.assertEqual(entry["parallel"], 1)
        self.assertNotIn("slot-full-context", entry)
        self.assertEqual(entry["max-context"], 131072)
        # VISION=1 is a GPU number, and it reaches the DeepSeek entry and the Qwen
        # -vision entry; the plain Qwen entry stays without the encoder
        self.assertEqual(entry["vision"], 1)
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["gpu"], "0,1", alias)
            self.assertEqual(by[alias]["gpu-mode"], "split", alias)
            # an explicit multi-card list wins the split mode, but the slots keep
            # the older tree's default 2 unless ROUTER_QWEN_PARALLEL names otherwise
            self.assertEqual(by[alias]["parallel"], 2, alias)
            self.assertNotIn("slot-full-context", by[alias], alias)
            self.assertEqual(by[alias]["max-context"], 65536, alias)
        self.assertEqual(by["qwen3.8-flash-next"]["vision"], "off")
        self.assertEqual(by["qwen3.8-flash-next-vision"]["vision"], 1)
        self.assertNotIn("vision", cfg["engine"])
        engine = cfg["engine"]
        self.assertEqual(engine["vram-reserve-mib"], 1024 + 700)
        # nothing about the conversation cache belongs under engine: an explicit value
        # is written in every entry, and with the RAM tier off here its two keys are
        # gone while the other two carry the value that was given
        for key in ("conversation-cache-mib", "conversation-cache-slots",
                    "conversation-cache-min-tokens", "conversation-cache-disk-mib"):
            self.assertNotIn(key, engine, key)
        for entry in cfg["models"]:
            self.assertNotIn("conversation-cache-mib", entry, entry["alias"])
            self.assertNotIn("conversation-cache-slots", entry, entry["alias"])
            self.assertEqual(entry["conversation-cache-min-tokens"], 1024, entry["alias"])
            self.assertEqual(entry["conversation-cache-disk-mib"], 2048, entry["alias"])
        server = cfg["server"]
        self.assertEqual(server["host"], "0.0.0.0")
        self.assertEqual(server["port"], port)
        self.assertNotIn("model-cache-mib", server)
        self.assertNotIn("idle-sleep", server)
        # VISION=off: every entry is written with the encoder off, the Qwen
        # -vision alias included, so the alias a request asks for always exists;
        # MODEL_CACHE_MIB=1 is the smallest park and IDLE_SLEEP_S>0 writes the key.
        _, _, cfg = self.router_dry_run(VISION="off", MODEL_CACHE_MIB="1", IDLE_SLEEP_S="90",
                                        CONV_CACHE_DISK_MIB="0")
        self.assertEqual([m["vision"] for m in cfg["models"]], ["off"] * 3)
        self.assertEqual(len(cfg["models"]), 3)
        self.assertEqual(cfg["server"]["model-cache-mib"], 1)
        # idle-sleep is a model option in Basalt 0.6: under "server" it refuses the
        # whole config, so it has to sit in the engine block
        self.assertEqual(cfg["engine"]["idle-sleep"], 90)
        self.assertNotIn("idle-sleep", cfg["server"])
        # only the disk tier was set (off), so the disk key is gone everywhere and
        # the RAM tier keeps the budget of its own model in each entry
        self.assertNotIn("conversation-cache-min-tokens", cfg["engine"])
        self.assertNotIn("conversation-cache-disk-mib", cfg["engine"])
        by = {m["alias"]: m for m in cfg["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["conversation-cache-mib"], 2048)
        self.assertEqual(by["deepseek-v4.1-flash"]["conversation-cache-min-tokens"], 8192)
        self.assertEqual(by["qwen3.8-flash-next"]["conversation-cache-mib"], 16384)
        self.assertEqual(by["qwen3.8-flash-next"]["conversation-cache-min-tokens"], 32768)
        for entry in cfg["models"]:
            self.assertNotIn("conversation-cache-disk-mib", entry, entry["alias"])
        # one explicit value reaches all three entries, with the RAM budgets of the
        # two models kept: an unset CONV_CACHE_MIB used to swallow the slots and the
        # min-tokens as well, writing neither the given value nor the default
        _, _, cfg = self.router_dry_run(CONV_CACHE_SLOTS="8")
        self.assertEqual([m["conversation-cache-slots"] for m in cfg["models"]], [8, 8, 8])
        self.assertEqual([m["conversation-cache-mib"] for m in cfg["models"]],
                         [2048, 16384, 16384])
        self.assertNotIn("conversation-cache-slots", cfg["engine"])
        _, _, cfg = self.router_dry_run(CONV_CACHE_MIN_TOKENS="1234")
        self.assertEqual([m["conversation-cache-min-tokens"] for m in cfg["models"]],
                         [1234, 1234, 1234])
        self.assertEqual([m["conversation-cache-slots"] for m in cfg["models"]], [16, 4, 4])
        self.assertNotIn("conversation-cache-min-tokens", cfg["engine"])
        _, _, cfg = self.router_dry_run(CONV_CACHE_DISK_MIB="4096")
        self.assertEqual([m["conversation-cache-disk-mib"] for m in cfg["models"]],
                         [4096, 4096, 4096])
        self.assertEqual([m["conversation-cache-mib"] for m in cfg["models"]],
                         [2048, 16384, 16384])
        self.assertNotIn("conversation-cache-disk-mib", cfg["engine"])
        # both tiers off: no conversation-cache key at all, and the Qwen vision
        # entry keeps its own cache dir whatever the engine budgets
        _, _, cfg = self.router_dry_run(CONV_CACHE_MIB="0", CONV_CACHE_DISK_MIB="0")
        for key in ("conversation-cache-mib", "conversation-cache-slots",
                    "conversation-cache-min-tokens", "conversation-cache-disk-mib"):
            self.assertNotIn(key, cfg["engine"])
            for entry in cfg["models"]:
                self.assertNotIn(key, entry, f"{entry['alias']}: {key}")
        by = {m["alias"]: m for m in cfg["models"]}
        self.assertTrue(by["qwen3.8-flash-next-vision"]["conversation-cache-dir"]
                        .endswith("/.cache/basalt/qwen-vision/conversations"))

    def test_router_qwen_parallel_reaches_both_entries(self):
        # One slot knob for both Qwen entries; DeepSeek keeps its own.
        _, _, cfg = self.router_dry_run(ROUTER_QWEN_PARALLEL="6")
        by = {m["alias"]: m for m in cfg["models"]}
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["parallel"], 6, alias)
            self.assertIs(type(by[alias]["parallel"]), int, alias)
        self.assertEqual(by["deepseek-v4.1-flash"]["parallel"], 3)

    def test_router_slot_key_follows_the_engine(self):
        # The slot key follows the Basalt tree: one whose bin/basalt lists
        # --max-running takes "max-running" for the Qwen and DeepSeek entries, an
        # older tree keeps "parallel" for all of them.
        _, _, cfg = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel", "--max-running"]))
        by = {m["alias"]: m for m in cfg["models"]}
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["max-running"], 4, alias)
            self.assertIs(type(by[alias]["max-running"]), int, alias)
            self.assertNotIn("parallel", by[alias], alias)
        self.assertEqual(by["deepseek-v4.1-flash"]["max-running"], 4)
        self.assertNotIn("parallel", by["deepseek-v4.1-flash"])
        # Without --max-running the config keeps "parallel" on every entry, no entry
        # gains "max-running", the slots are the older tree's defaults, and the whole
        # config equals what the default (no --list-flags) stub produces.
        _, _, cfg_old = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel"]))
        by = {m["alias"]: m for m in cfg_old["models"]}
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["parallel"], 2, alias)
            self.assertNotIn("max-running", by[alias], alias)
        self.assertEqual(by["deepseek-v4.1-flash"]["parallel"], 3)
        _, _, cfg_default = self.router_dry_run()
        cfg_old["server"].pop("port")   # the only thing two runs differ in
        cfg_default["server"].pop("port")
        self.assertEqual(cfg_old, cfg_default)

    def test_router_slot_defaults_follow_the_engine(self):
        # The slot defaults follow the engine, because only a tree whose bin/basalt
        # lists --max-running runs the Qwen entries from a shared KV pool: 4 slots
        # each on the older Basalt 0.6.2 - which writes "parallel", every slot
        # reserving its 262144 of context on one card - was never tested there. So
        # with nothing set at all the older tree gets DeepSeek 3 and both Qwen
        # entries 2, the numbers main had before PR 38, and the newer one 4 and 4
        # under "max-running" exactly as before.
        _, _, cfg_old = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel"]))
        by = {m["alias"]: m for m in cfg_old["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["parallel"], 3)
        self.assertIs(type(by["deepseek-v4.1-flash"]["parallel"]), int)
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["parallel"], 2, alias)
            self.assertIs(type(by[alias]["parallel"]), int, alias)
            self.assertNotIn("max-running", by[alias], alias)
        _, _, cfg_new = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel", "--max-running"]))
        by = {m["alias"]: m for m in cfg_new["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["max-running"], 4)
        self.assertIs(type(by["deepseek-v4.1-flash"]["max-running"]), int)
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["max-running"], 4, alias)
            self.assertIs(type(by[alias]["max-running"]), int, alias)
            self.assertNotIn("parallel", by[alias], alias)

    def test_router_slot_default_leaves_an_explicit_value_alone(self):
        # A value the user sets is used as given on both trees; only the one that
        # is not set follows the engine. ROUTER_QWEN4_35B_PARALLEL is untouched by
        # any of this.
        _, _, cfg = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel"]),
            ROUTER_QWEN_PARALLEL="4")
        by = {m["alias"]: m for m in cfg["models"]}
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["parallel"], 4, alias)
            self.assertNotIn("max-running", by[alias], alias)
        self.assertEqual(by["deepseek-v4.1-flash"]["parallel"], 3)
        _, _, cfg = self.router_dry_run(
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel", "--max-running"]),
            ROUTER_DS_PARALLEL="2")
        by = {m["alias"]: m for m in cfg["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["max-running"], 2)
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["max-running"], 4, alias)
            self.assertNotIn("parallel", by[alias], alias)

    def test_router_qwen4_entry(self):
        # ROUTER_QWEN4_35B=1 adds a fourth entry, first in the list - the one loaded
        # at start: the Qwen4 keys and nothing else - no kv, no resident-experts,
        # no parallel - with the Qwen entry's cards and conversation cache. The
        # pack file is there: =1 is strict and refuses a missing one.
        self.write_qwen4_pack()
        _, _, cfg = self.router_dry_run(
            ROUTER_QWEN4_35B="1",
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel", "--max-running",
                            "--reasoning-effort"]))
        self.assertEqual([m["alias"] for m in cfg["models"]],
                         ["qwen4-35b-a3b", "deepseek-v4.1-flash", "qwen3.8-flash-next",
                          "qwen3.8-flash-next-vision"])
        q4 = cfg["models"][0]
        qwen = {m["alias"]: m for m in cfg["models"]}["qwen3.8-flash-next"]
        self.assertEqual(q4["alias"], "qwen4-35b-a3b")
        self.assertTrue(q4["model"].endswith(
            "qwen4-35b-a3b/basalt/Qwen4-35B-A3B-UD-Q8_K_XL-mtp.basalt"), q4["model"])
        self.assertEqual(q4["vision"], "off")
        self.assertEqual(q4["gpu"], qwen["gpu"])
        self.assertEqual(q4["max-running"], 4)
        self.assertIs(type(q4["max-running"]), int)
        self.assertEqual(q4["max-context"], 262144)
        self.assertEqual(q4["reasoning-effort"], "xhigh")
        qwen_cc = {k: v for k, v in qwen.items() if k.startswith("conversation-cache")}
        self.assertEqual({k: v for k, v in q4.items()
                          if k.startswith("conversation-cache")}, qwen_cc)
        expected = ({"alias", "model", "vision", "gpu", "max-running", "max-context",
                     "reasoning-effort"} | set(qwen_cc)
                    | ({"gpu-mode"} if "gpu-mode" in qwen else set()))
        self.assertEqual(set(q4), expected)

    def test_router_qwen4_refused_on_an_old_engine(self):
        # ROUTER_QWEN4_35B=1 needs a tree that runs Qwen4. An engine whose --list-flags
        # has no --max-running is refused before any wait, start or LOG_DIR, and the
        # stub is never launched to serve.
        router_dir = self.router_dir(marker=True,
                                     list_flags=["--gpu", "--kv", "--parallel"])
        out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=router_dir, ROUTER_QWEN4_35B="1",
                             ROUTER_DS_GPUS="0,1", ROUTER_QWEN_GPUS="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("ROUTER_QWEN4_35B=1 needs a Basalt tree that runs Qwen4-35B-A3B", out.stderr)
        self.assertIn(router_dir, out.stderr)
        self.assertNotIn("basalt-router.json", out.stdout)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_qwen4_refused_when_only_max_running_foo_listed(self):
        # --max-running is matched as a whole flag, not a substring: a tree whose
        # --list-flags has only --max-running-foo is still an old engine, so
        # ROUTER_QWEN4_35B=1 is refused before any wait or start.
        router_dir = self.router_dir(marker=True, list_flags=["--max-running-foo"])
        out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=router_dir, ROUTER_QWEN4_35B="1",
                             ROUTER_DS_GPUS="0,1", ROUTER_QWEN_GPUS="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("ROUTER_QWEN4_35B=1 needs a Basalt tree that runs Qwen4-35B-A3B", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_qwen4_star_with_max_running_still_counts_as_new(self):
        # A "*" in --list-flags is a word, not a glob: the output is split on
        # whitespace only. A tree listing "*" next to --max-running still counts
        # as new, and no worktree filename leaks into the output.
        self.write_qwen4_pack()
        out, _, cfg = self.router_dry_run(
            ROUTER_QWEN4_35B="1",
            BASALT_ROUTER_DIR=self.router_dir(list_flags=["*", "--max-running"]))
        by = {m["alias"]: m for m in cfg["models"]}
        self.assertIn("qwen4-35b-a3b", by)
        self.assertEqual(by["qwen3.8-flash-next"]["max-running"], 4)
        self.assertNotIn("parallel", by["qwen3.8-flash-next"])
        self.assertEqual(by["deepseek-v4.1-flash"]["max-running"], 4)
        for name in ("README.md", "LICENSE", "build-llama.sh", "setup-vllm.sh"):
            self.assertNotIn(name, out.stdout + out.stderr)

    def test_router_qwen4_a_bare_star_is_not_globbed(self):
        # The split must not glob: with a file named --max-running in the working
        # directory, an unquoted split would expand the stub's "*" against it and
        # count an old tree as new. The run happens from a directory of our own,
        # so that file never touches the worktree.
        (self.tmp / "--max-running").write_text("")
        out = subprocess.run(
            [str(SCRIPT), "router"], capture_output=True, text=True, timeout=30,
            cwd=str(self.tmp),
            env=self.serve_env(
                free_port(), DRY_RUN="1", ROUTER_QWEN4_35B="1",
                BASALT_ROUTER_DIR=self.router_dir(marker=True, list_flags=["*"]),
                ROUTER_DS_GPUS="0,1", ROUTER_QWEN_GPUS="0",
                LLM_SERVE_MEMINFO=self.meminfo("MemTotal:       257949696 kB\n")))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("ROUTER_QWEN4_35B=1 needs a Basalt tree that runs Qwen4-35B-A3B", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_qwen4_settings_are_checked(self):
        # The new knobs are checked with the rest, before anything starts, DRY_RUN too.
        bad = {
            "ROUTER_QWEN4_35B": ("2", "-1", "true", "1.5"),
            "ROUTER_QWEN4_35B_PARALLEL": ("0", "9", "x", "1.5"),
            "ROUTER_QWEN4_35B_CTX": ("0", "-1", "x", "262144.5"),
        }
        for name, values in bad.items():
            for value in values:
                router_dir = self.router_dir(marker=True)
                out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                                     BASALT_ROUTER_DIR=router_dir, **{name: value})
                self.assertEqual(out.returncode, 1, f"{name}={value}: {out.stdout}{out.stderr}")
                self.assertIn(f"router: {name} must be", out.stderr)
                self.assertNotIn("basalt-router.json", out.stdout)
                self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_qwen4_pack_overrides_the_path(self):
        # QWEN4_35B_PACK names the Qwen4 model file; the default is the pack under
        # $MODELS. An explicit value wins. =1 is strict about the file being
        # there, so both packs are materialised first.
        custom = self.write_qwen4_pack(self.tmp / "elsewhere" / "Qwen4-custom.basalt")
        default_pack = self.write_qwen4_pack()
        _, _, cfg = self.router_dry_run(
            ROUTER_QWEN4_35B="1", QWEN4_35B_PACK=custom,
            BASALT_ROUTER_DIR=self.router_dir(list_flags=["--gpu", "--max-running"]))
        self.assertEqual(cfg["models"][0]["model"], custom)
        _, _, cfg_default = self.router_dry_run(
            ROUTER_QWEN4_35B="1",
            BASALT_ROUTER_DIR=self.router_dir(list_flags=["--gpu", "--max-running"]))
        self.assertEqual(cfg_default["models"][0]["model"], default_pack)

    def test_router_qwen4_absent_without_the_knob(self):
        # Without ROUTER_QWEN4_35B the config is today's: three entries, no Qwen4
        # anywhere, and byte for byte what an explicit ROUTER_QWEN4_35B=0 produces.
        _, _, cfg_default = self.router_dry_run()
        _, _, cfg_zero = self.router_dry_run(ROUTER_QWEN4_35B="0")
        self.assertNotIn("qwen4", json.dumps(cfg_default).lower())
        self.assertEqual([m["alias"] for m in cfg_default["models"]],
                         ["deepseek-v4.1-flash", "qwen3.8-flash-next",
                          "qwen3.8-flash-next-vision"])
        cfg_default["server"].pop("port")
        cfg_zero["server"].pop("port")
        self.assertEqual(cfg_default, cfg_zero)

    def test_router_qwen4_auto_includes_the_entry(self):
        # ROUTER_QWEN4_35B=auto (the default) resolves to 1 when the engine lists
        # --max-running and the pack file is there: the fourth entry, first in the
        # list, and the config is byte for byte what ROUTER_QWEN4_35B=1 produces.
        self.write_qwen4_pack()
        engine = self.router_dir(
            list_flags=["--gpu", "--kv", "--parallel", "--max-running"])
        out, _, cfg_auto = self.router_dry_run(
            ROUTER_QWEN4_35B="auto", BASALT_ROUTER_DIR=engine)
        self.assertNotIn("left out", out.stderr)
        _, _, cfg_one = self.router_dry_run(
            ROUTER_QWEN4_35B="1", BASALT_ROUTER_DIR=engine)
        self.assertEqual([m["alias"] for m in cfg_auto["models"]],
                         ["qwen4-35b-a3b", "deepseek-v4.1-flash", "qwen3.8-flash-next",
                          "qwen3.8-flash-next-vision"])
        cfg_auto["server"].pop("port")
        cfg_one["server"].pop("port")
        self.assertEqual(cfg_auto, cfg_one)

    def test_router_qwen4_auto_left_out_on_an_old_engine(self):
        # auto (the default, knob unset) on an engine that lists no
        # --max-running: one line says why, the entry is left out, and the start
        # goes on exactly as without it - the config is byte for byte what
        # ROUTER_QWEN4_35B=0 produces, and =0 says nothing.
        out, _, cfg_auto = self.router_dry_run()
        self.assertIn("router: Qwen4-35B-A3B entry left out: the engine lists no --max-running",
                      out.stderr)
        self.assertNotIn("qwen4", json.dumps(cfg_auto).lower())
        out_zero, _, cfg_zero = self.router_dry_run(ROUTER_QWEN4_35B="0")
        self.assertNotIn("left out", out_zero.stderr)
        cfg_auto["server"].pop("port")
        cfg_zero["server"].pop("port")
        self.assertEqual(cfg_auto, cfg_zero)

    def test_router_qwen4_auto_left_out_without_the_pack(self):
        # auto with an engine that runs Qwen4 but no pack file: one line names
        # the path, the entry is left out, and the config is what
        # ROUTER_QWEN4_35B=0 produces on the same engine.
        engine = self.router_dir(list_flags=["--gpu", "--max-running"])
        out, _, cfg_auto = self.router_dry_run(BASALT_ROUTER_DIR=engine)
        self.assertIn(
            "router: Qwen4-35B-A3B entry left out: no pack at "
            f"{self.models}/qwen4-35b-a3b/basalt/Qwen4-35B-A3B-UD-Q8_K_XL-mtp.basalt",
            out.stderr)
        out_zero, _, cfg_zero = self.router_dry_run(ROUTER_QWEN4_35B="0",
                                                    BASALT_ROUTER_DIR=engine)
        self.assertNotIn("left out", out_zero.stderr)
        cfg_auto["server"].pop("port")
        cfg_zero["server"].pop("port")
        self.assertEqual(cfg_auto, cfg_zero)

    def test_router_refuses_each_renamed_qwen4_var(self):
        for old, new in [
            ("ROUTER_QWEN4", "ROUTER_QWEN4_35B"),
            ("ROUTER_QWEN4_PARALLEL", "ROUTER_QWEN4_35B_PARALLEL"),
            ("ROUTER_QWEN4_CTX", "ROUTER_QWEN4_35B_CTX"),
            ("QWEN4_PACK", "QWEN4_35B_PACK"),
        ]:
            with self.subTest(old=old):
                out = self.run_serve(
                    free_port(), profile="router", DRY_RUN="1",
                    BASALT_ROUTER_DIR=self.router_dir(marker=True), **{old: "1"})
                self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
                self.assertIn(f"llm-serve: router: {old} was renamed {new}", out.stderr)
                self.assertNotIn(MARKER, out.stdout)

    def test_router_accepts_the_renamed_qwen4_vars(self):
        pack = self.write_qwen4_pack()
        out, _, cfg = self.router_dry_run(
            ROUTER_QWEN4_35B="1", ROUTER_QWEN4_35B_PARALLEL="6",
            ROUTER_QWEN4_35B_CTX="131072", QWEN4_35B_PACK=pack,
            BASALT_ROUTER_DIR=self.router_dir(list_flags=["--gpu", "--max-running"]))
        self.assertNotIn("was renamed", out.stdout + out.stderr)
        q4 = cfg["models"][0]
        self.assertEqual(q4["alias"], "qwen4-35b-a3b")
        self.assertEqual(q4["model"], pack)
        self.assertEqual(q4["max-running"], 6)
        self.assertEqual(q4["max-context"], 131072)

    def test_router_qwen4_strict_refuses_a_missing_pack_before_any_gpu_wait(self):
        # ROUTER_QWEN4_35B=1 stays strict: a missing pack is also refused, before any
        # GPU wait, LOG_DIR or start - like every other router setting. The stub
        # nvidia-smi records every call: a refusal that came later would leave
        # calls behind and a started server.
        calls = self.tmp / "nvidia-calls"
        self.install_nvidia_stub(f'#!/bin/sh\necho "$@" >> "{calls}"\nprintf "0\\n"\n')
        router_dir = self.router_dir(marker=True, list_flags=["--gpu", "--max-running"])
        out = subprocess.run(
            [str(SCRIPT), "-d", "router"], capture_output=True, text=True, timeout=30,
            env=self.serve_env(free_port(), BASALT_ROUTER_DIR=router_dir,
                               MODEL_CACHE_MIB="1024", GPU_WAIT_S="3",
                               ROUTER_DS_GPUS="0", ROUTER_QWEN_GPUS="0",
                               ROUTER_QWEN4_35B="1"))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(
            "ROUTER_QWEN4_35B=1 needs the Qwen4-35B-A3B model file at "
            f"{self.models}/qwen4-35b-a3b/basalt/Qwen4-35B-A3B-UD-Q8_K_XL-mtp.basalt",
            out.stderr)
        self.assertIn("set QWEN4_35B_PACK", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(calls.exists(), "nvidia-smi was asked about the GPU")
        self.assertFalse(self.logs.exists(), "LOG_DIR was created for a refused start")

    @unittest.skipUnless(Path(BASALT_TREE, "serve", "config.py").is_file(),
                         f"no Basalt tree with serve/config.py at {BASALT_TREE}")
    def test_router_config_loads_in_basalt(self):
        # Basalt's own parser has to take the file: a key it moved or renamed is a
        # refused start (idle-sleep under "server" was one), and no assertion on our
        # own JSON would notice. DRY_RUN prints the config instead of writing it, so
        # the file here is the printed one.
        out, _, cfg = self.router_dry_run(IDLE_SLEEP_S="60")
        path = os.path.join(self.tmp, "basalt-router.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        sys.path.insert(0, BASALT_TREE)
        try:
            from serve import config as serve_config
            loaded = serve_config.load_config_file(path, serve_config.build_parser())
        finally:
            sys.path.remove(BASALT_TREE)
        self.assertEqual(len(loaded.models), 3)
        # idle-sleep reached every model through the engine block, and each entry kept
        # its own conversation-cache budget as engine words of that one entry alone
        self.assertEqual([m["alias"] for m in cfg["models"]],
                         ["deepseek-v4.1-flash", "qwen3.8-flash-next", "qwen3.8-flash-next-vision"])
        for entry, model in zip(cfg["models"], loaded.models):
            alias = entry["alias"]
            self.assertEqual(model.path, os.path.expanduser(entry["model"]), alias)
            self.assertIn("--idle-sleep 60", " ".join(model.argv), alias)
            own = " ".join(model.own_words)
            if alias.startswith("qwen"):
                self.assertIn("--conversation-cache-mib 16384", own, alias)
                self.assertIn("--conversation-cache-disk-mib 65536", own, alias)
            else:
                self.assertIn("--conversation-cache-mib 2048", own, alias)
                self.assertIn("--conversation-cache-disk-mib 16384", own, alias)
            self.assertNotIn("--conversation-cache", " ".join(model.shared_words), alias)

    @unittest.skipUnless(Path(BASALT_TREE, "serve", "config.py").is_file(),
                         f"no Basalt tree with serve/config.py at {BASALT_TREE}")
    def test_router_default_config_loads_in_basalt(self):
        # The loader test above pins the card lists, so Basalt's parser never sees
        # the defaults: DeepSeek split over every card nvidia-smi lists, Qwen on
        # the first card with 2 slots. Nothing machine-tuned here: the cards come
        # from the two-card stub, the mode and the slots are the defaults; Basalt
        # has to take that file.
        out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        cfg = self.router_config(out.stdout)
        deepseek, qwen, qwen_vision = cfg["models"]
        self.assertEqual(deepseek["gpu"], "0,1")
        self.assertEqual(deepseek["gpu-mode"], "split")
        for entry in (qwen, qwen_vision):
            self.assertEqual(entry["gpu"], "0", entry["alias"])
            self.assertNotIn("gpu-mode", entry, entry["alias"])
            self.assertEqual(entry["parallel"], 2, entry["alias"])
        path = os.path.join(self.tmp, "basalt-router.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        sys.path.insert(0, BASALT_TREE)
        try:
            from serve import config as serve_config
            loaded = serve_config.load_config_file(path, serve_config.build_parser())
        finally:
            sys.path.remove(BASALT_TREE)
        self.assertEqual(len(loaded.models), 3)
        for entry, model in zip(cfg["models"], loaded.models):
            alias = entry["alias"]
            words = " ".join(model.argv)
            self.assertIn(f'--gpu {entry["gpu"]}', words, alias)
            self.assertIn(f'--parallel {entry["parallel"]}', words, alias)
            if alias.startswith("deepseek"):
                self.assertIn("--gpu-mode split", words, alias)
            else:
                self.assertNotIn("--gpu-mode", words, alias)

    @unittest.skipUnless(Path(BASALT_TREE, "serve", "config.py").is_file(),
                         f"no Basalt tree with serve/config.py at {BASALT_TREE}")
    def test_router_explicit_split_config_loads_in_basalt(self):
        # The split path stays available on request: an explicit ROUTER_QWEN_GPUS
        # with the stub's two cards writes gpu-mode split into both Qwen entries,
        # and the slots are the older tree's defaults - 3 for DeepSeek, 2 for both
        # Qwen entries; Basalt's parser has to take that file too.
        out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB,
                                                   ROUTER_QWEN_GPUS="0,1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        cfg = self.router_config(out.stdout)
        slots = {"deepseek-v4.1-flash": 3, "qwen3.8-flash-next": 2,
                 "qwen3.8-flash-next-vision": 2}
        for entry in cfg["models"]:
            self.assertEqual(entry["gpu"], "0,1", entry["alias"])
            self.assertEqual(entry["gpu-mode"], "split", entry["alias"])
            self.assertEqual(entry["parallel"], slots[entry["alias"]], entry["alias"])
        path = os.path.join(self.tmp, "basalt-router-split.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        sys.path.insert(0, BASALT_TREE)
        try:
            from serve import config as serve_config
            loaded = serve_config.load_config_file(path, serve_config.build_parser())
        finally:
            sys.path.remove(BASALT_TREE)
        self.assertEqual(len(loaded.models), 3)
        for entry, model in zip(cfg["models"], loaded.models):
            alias = entry["alias"]
            words = " ".join(model.argv)
            self.assertIn("--gpu 0,1", words, alias)
            self.assertIn("--gpu-mode split", words, alias)
            self.assertIn(f'--parallel {entry["parallel"]}', words, alias)

    @unittest.skipUnless(Path(BASALT_QWEN4_35B_TREE, "serve", "config.py").is_file(),
                         f"no Basalt tree that runs Qwen4 with serve/config.py at {BASALT_QWEN4_35B_TREE}")
    def test_router_qwen4_config_loads_in_basalt(self):
        # The tree that runs Qwen4 takes the ROUTER_QWEN4_35B config with its own loader.
        # DRY_RUN prints the config, so the file here is the one a real start writes.
        # Each entry is read two ways: load_config_file's words (model.argv, the
        # entry's server-option words, and own_words, its engine budget) and the
        # engine-startup words parse_settings builds for it (model_settings'
        # file_words). This tree takes --max-running for every entry's slots,
        # DeepSeek included: the file's "max-running" 4 becomes the engine's
        # --max-running 4 (deepseek41 makes its slots from its KV pool, so it
        # takes no --batch).
        self.write_qwen4_pack()
        _, _, cfg = self.router_dry_run(
            ROUTER_QWEN4_35B="1",
            BASALT_ROUTER_DIR=self.router_dir(
                list_flags=["--gpu", "--kv", "--parallel", "--max-running",
                            "--reasoning-effort"]))
        path = os.path.join(self.tmp, "basalt-router-qwen4.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        # serve is imported by name and the three loader tests above (first
        # alphabetically) have cached the basalt-062 tree's serve.*, which does not
        # know --max-running: a plain import would take that cache, not this tree.
        # Evict the package, load from BASALT_QWEN4_35B_TREE, then restore the cache.
        saved = {name: mod for name, mod in sys.modules.items()
                 if name == "serve" or name.startswith("serve.")}
        for name in saved:
            del sys.modules[name]
        sys.path.insert(0, BASALT_QWEN4_35B_TREE)
        try:
            from serve import config as serve_config
            loaded = serve_config.load_config_file(path, serve_config.build_parser())
            engine = serve_config.model_settings(serve_config.build_parser(),
                                                 ["--config", path], refused=None)
        finally:
            sys.path.remove(BASALT_QWEN4_35B_TREE)
            for name in [n for n in sys.modules
                         if n == "serve" or n.startswith("serve.")]:
                del sys.modules[name]
            sys.modules.update(saved)
        self.assertEqual([m["alias"] for m in cfg["models"]],
                         ["qwen4-35b-a3b", "deepseek-v4.1-flash", "qwen3.8-flash-next",
                          "qwen3.8-flash-next-vision"])
        self.assertEqual(len(loaded.models), 4)
        self.assertEqual(len(engine), 4)
        for entry, model, engine_words in zip(cfg["models"], loaded.models, engine):
            alias = entry["alias"]
            file_words = engine_words[2]
            self.assertEqual(model.path, os.path.expanduser(entry["model"]), alias)
            argv, own = " ".join(model.argv), " ".join(model.own_words)
            if alias.startswith("qwen"):
                # a Qwen entry's slot flag is --max-running; --batch is nowhere in it
                self.assertIn("--max-running", argv, alias)
                self.assertIn("--max-running", file_words, alias)
                self.assertNotIn("--batch", argv, alias)
                self.assertNotIn("--batch", own, alias)
                self.assertNotIn("--batch", file_words, alias)
            else:
                # DeepSeek follows the engine too: on this tree its slots are the
                # engine's --max-running 4, and --batch is nowhere in them
                self.assertEqual(entry["max-running"], 4, alias)
                self.assertIn("--max-running 4", " ".join(file_words), alias)
                self.assertNotIn("--batch", " ".join(file_words), alias)
        # reasoning effort is a model server option, not an engine word: the Qwen4
        # entry's argv carries "--reasoning-effort xhigh", and parse_settings never
        # emits it, so it is asserted on argv rather than on the engine words
        q4 = loaded.models[0]
        self.assertEqual(cfg["models"][0]["reasoning-effort"], "xhigh")
        self.assertIn("--reasoning-effort xhigh", " ".join(q4.argv))
        self.assertNotIn("--reasoning-effort", " ".join(engine[0][2]))

    def test_router_park_budget_is_half_the_ram(self):
        # Half of MemTotal parks the switched-away entry; kB / 1024 / 2, rounded
        # down. The other half stays for the running model's RAM experts and its
        # conversation cache.
        _, _, cfg = self.router_dry_run(LLM_SERVE_MEMINFO=self.meminfo("MemTotal:  1048575 kB\n"))
        self.assertEqual(cfg["server"]["model-cache-mib"], 511)
        # An explicit MODEL_CACHE_MIB always wins, 0 (parking off) included.
        _, _, cfg = self.router_dry_run(MODEL_CACHE_MIB="4096",
                                        LLM_SERVE_MEMINFO=self.meminfo("MemTotal:  1048575 kB\n"))
        self.assertEqual(cfg["server"]["model-cache-mib"], 4096)
        _, _, cfg = self.router_dry_run(MODEL_CACHE_MIB="0",
                                        LLM_SERVE_MEMINFO=self.meminfo("MemTotal:  1048575 kB\n"))
        self.assertNotIn("model-cache-mib", cfg["server"])

    def test_router_park_budget_needs_memtotal(self):
        # No silent fallback number: without a readable MemTotal the start is
        # refused and the caller is told to set MODEL_CACHE_MIB.
        for label, env in (("no lines", ""), ("no MemTotal", "MemFree:        1048576 kB\n"),
                           ("no file", None)):
            port = free_port()
            if env is None:
                fixture = str(self.tmp / "meminfo-missing")
            else:
                fixture = self.meminfo(env)
            out = self.run_serve(port, profile="router", DRY_RUN="1",
                                 BASALT_ROUTER_DIR=self.router_dir(marker=True),
                                 LLM_SERVE_MEMINFO=fixture)
            self.assertEqual(out.returncode, 1, f"{label}: {out.stdout}{out.stderr}")
            self.assertIn(f"router: no MemTotal in {fixture}", out.stderr)
            self.assertIn("set MODEL_CACHE_MIB", out.stderr)
            self.assertNotIn("basalt-router.json", out.stdout)
            self.assertNotIn(MARKER, out.stdout)

    TWO_CARDS_STUB = ('#!/bin/sh\ncase "$*" in\n'
                      '  *--query-gpu=index*) printf \'0\\n1\\n\' ;;\n'
                      '  *) exit 1 ;;\nesac\n')
    THREE_CARDS_STUB = ('#!/bin/sh\ncase "$*" in\n'
                        '  *--query-gpu=index*) printf \'0\\n1\\n2\\n\' ;;\n'
                        '  *) exit 1 ;;\nesac\n')
    ONE_CARD_STUB = ('#!/bin/sh\ncase "$*" in\n'
                     '  *--query-gpu=index*) printf \'0\\n\' ;;\n'
                     '  *) exit 1 ;;\nesac\n')
    NO_CARDS_STUB = "#!/bin/sh\necho 'NVIDIA-SMI has failed because it could not connect' >&2\nexit 1\n"

    def test_router_cards_default_to_the_ones_present(self):
        # Nothing machine-tuned is hard-coded: the lists come from nvidia-smi, and
        # gpu-mode only appears when an entry really spans two or more cards. The
        # Qwen default is the first card: Basalt 0.6.2 never parks a split Qwen
        # entry and keeps no on-disk conversation cache for it.
        out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        by = {m["alias"]: m for m in self.router_config(out.stdout)["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu"], "0,1")
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu-mode"], "split")
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["gpu"], "0", alias)
            self.assertNotIn("gpu-mode", by[alias], alias)
            self.assertEqual(by[alias]["parallel"], 2, alias)
        # an explicit multi-card list beats the machine: both Qwen entries span
        # the stub's cards with the split mode, and ROUTER_QWEN_PARALLEL=4 reaches
        # them while DeepSeek keeps its own defaults
        out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB,
                                                   ROUTER_QWEN_GPUS="0,1",
                                                   ROUTER_QWEN_PARALLEL="4")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        by = {m["alias"]: m for m in self.router_config(out.stdout)["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu-mode"], "split")
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["gpu"], "0,1", alias)
            self.assertEqual(by[alias]["gpu-mode"], "split", alias)
            self.assertEqual(by[alias]["parallel"], 4, alias)
        out, _ = self.router_dry_run_without_cards(self.ONE_CARD_STUB)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        for entry in self.router_config(out.stdout)["models"]:
            self.assertEqual(entry["gpu"], "0")
            self.assertNotIn("gpu-mode", entry, "Basalt refuses a mode on one card")
        # no listing and no setting: one error, both variables named, nothing started
        out, _ = self.router_dry_run_without_cards(self.NO_CARDS_STUB)
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("router: nvidia-smi listed no cards: set ROUTER_DS_GPUS and ROUTER_QWEN_GPUS",
                      out.stderr)
        self.assertNotIn("basalt-router.json", out.stdout)
        # naming one of them leaves only the other one to ask for
        out, _ = self.router_dry_run_without_cards(self.NO_CARDS_STUB, ROUTER_DS_GPUS="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("set ROUTER_QWEN_GPUS", out.stderr)
        self.assertNotIn("ROUTER_DS_GPUS and", out.stderr)

    def test_router_three_cards_keep_qwen_on_the_first_card(self):
        # DeepSeek spans every card nvidia-smi lists and gets the split mode;
        # Qwen stays on the first card, with no mode, even when more are listed.
        out, _ = self.router_dry_run_without_cards(self.THREE_CARDS_STUB)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        by = {m["alias"]: m for m in self.router_config(out.stdout)["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu"], "0,1,2")
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu-mode"], "split")
        for alias in ("qwen3.8-flash-next", "qwen3.8-flash-next-vision"):
            self.assertEqual(by[alias]["gpu"], "0", alias)
            self.assertNotIn("gpu-mode", by[alias], alias)

    def test_router_card_settings_win_and_are_checked(self):
        # An explicit list beats the machine in both directions ...
        out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB,
                                                   ROUTER_DS_GPUS="1", ROUTER_QWEN_GPUS="all")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        by = {m["alias"]: m for m in self.router_config(out.stdout)["models"]}
        self.assertEqual(by["deepseek-v4.1-flash"]["gpu"], "1")
        self.assertNotIn("gpu-mode", by["deepseek-v4.1-flash"])
        self.assertEqual(by["qwen3.8-flash-next"]["gpu"], "all")
        for name, value in (("ROUTER_DS_GPUS", "auto"), ("ROUTER_QWEN_GPUS", ""),
                            ("ROUTER_DS_GPUS", "0;1"), ("ROUTER_QWEN_GPUS", "0 1")):
            out, _ = self.router_dry_run_without_cards(self.TWO_CARDS_STUB, **{name: value})
            self.assertEqual(out.returncode, 1, f"{name}={value}: {out.stdout}{out.stderr}")
            self.assertIn(f"router: {name} must be all or card numbers like 0 or 0,1",
                          out.stderr)
            self.assertNotIn("basalt-router.json", out.stdout)

    def test_router_card_setting_is_checked_before_any_gpu_wait(self):
        # A typo in a card list is not a busy GPU: it has to be reported on the spot.
        # Without DRY_RUN here, because the wait only happens on a real start: the
        # stub nvidia-smi records every call, so a check that moved back down the
        # script shows up as calls, a waited-out GPU_WAIT_S and a LOG_DIR.
        calls = self.tmp / "nvidia-calls"
        self.install_nvidia_stub(f'#!/bin/sh\necho "$@" >> "{calls}"\nprintf "0\\n"\n')
        for name, value in (("ROUTER_DS_GPUS", "0;1"), ("ROUTER_QWEN_GPUS", "auto")):
            cards = {"ROUTER_DS_GPUS": "0", "ROUTER_QWEN_GPUS": "0"}
            cards[name] = value
            out = subprocess.run(
                [str(SCRIPT), "-d", "router"], capture_output=True, text=True, timeout=30,
                env=self.serve_env(free_port(), BASALT_ROUTER_DIR=self.router_dir(marker=True),
                                   MODEL_CACHE_MIB="1024", GPU_WAIT_S="3", **cards))
            self.assertEqual(out.returncode, 1, f"{name}={value}: {out.stdout}{out.stderr}")
            self.assertIn(f"router: {name} must be all or card numbers like 0 or 0,1", out.stderr)
            self.assertNotIn(MARKER, out.stdout, f"{name}={value}: basalt was started")
        self.assertFalse(calls.exists(), "nvidia-smi was asked about the GPU")
        self.assertFalse(self.logs.exists(), "LOG_DIR was created for a value that was never valid")

    def test_router_qwen_parallel_is_checked_before_any_gpu_wait(self):
        # A bad Qwen slot count is a typo, not a busy GPU: it has to be reported
        # on the spot, before the GPU wait and before anything is started.
        calls = self.tmp / "nvidia-calls"
        self.install_nvidia_stub(f'#!/bin/sh\necho "$@" >> "{calls}"\nprintf "0\\n"\n')
        for value in ("9", "x"):
            out = subprocess.run(
                [str(SCRIPT), "-d", "router"], capture_output=True, text=True, timeout=30,
                env=self.serve_env(free_port(), BASALT_ROUTER_DIR=self.router_dir(marker=True),
                                   MODEL_CACHE_MIB="1024", GPU_WAIT_S="3",
                                   ROUTER_DS_GPUS="0", ROUTER_QWEN_GPUS="0",
                                   ROUTER_QWEN_PARALLEL=value))
            self.assertEqual(out.returncode, 1,
                             f"ROUTER_QWEN_PARALLEL={value}: {out.stdout}{out.stderr}")
            self.assertIn("router: ROUTER_QWEN_PARALLEL must be a number from 1 to 8 "
                          f"(got: {value})", out.stderr)
            self.assertNotIn(MARKER, out.stdout, f"ROUTER_QWEN_PARALLEL={value}: basalt was started")
        self.assertFalse(calls.exists(), "nvidia-smi was asked about the GPU")
        self.assertFalse(self.logs.exists(), "LOG_DIR was created for a value that was never valid")

    def test_router_vision_card_must_be_one_of_the_entrys_cards(self):
        # VISION=<card> says which card decodes the pictures, and two entries carry
        # VISION, so the card has to be in both lists.
        stub = self.TWO_CARDS_STUB
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="1", VISION="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("VISION=0 must name a card of the DeepSeek entry (ROUTER_DS_GPUS=1)",
                      out.stderr)
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="0,1",
                                                   ROUTER_QWEN_GPUS="1", VISION="0")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("VISION=0 must name a card of the Qwen -vision entry (ROUTER_QWEN_GPUS=1)",
                      out.stderr)
        # a card both entries have is fine, and lands in both entries
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="0,1", VISION="0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        models = self.router_config(out.stdout)["models"]
        self.assertEqual(models[0]["vision"], 0)
        self.assertEqual(models[2]["vision"], 0)
        # all cannot be checked, so it is taken on trust
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="all",
                                                   ROUTER_QWEN_GPUS="all", VISION="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_router_vision_card_outside_the_qwen_default_card(self):
        # With both card lists left to the machine, Qwen gets only the first card
        # the stub lists, so VISION=1 names a card the Qwen -vision entry does
        # not have: refused with that entry named, and nothing started.
        self.install_nvidia_stub(self.TWO_CARDS_STUB)
        port = free_port()
        out = self.run_serve(port, profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=self.router_dir(marker=True),
                             LLM_SERVE_MEMINFO=self.meminfo("MemTotal:  1048576 kB\n"),
                             VISION="1")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("VISION=1 must name a card of the Qwen -vision entry (ROUTER_QWEN_GPUS=0)",
                      out.stderr)
        self.assertNotIn("basalt-router.json", out.stdout)
        self.assertNotIn(MARKER, out.stdout, "basalt was started")

    def test_router_vision_card_number_leading_zero(self):
        # 01 is the card 1: the card check compares numbers, so the entry list needs
        # no zeros, and the config gets the number too (base 10: 08 is 8, not an
        # octal error and not the card 0).
        stub = self.TWO_CARDS_STUB
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="0,1",
                                                   ROUTER_QWEN_GPUS="1", VISION="01")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        models = self.router_config(out.stdout)["models"]
        self.assertEqual(models[0]["vision"], 1)
        self.assertEqual(models[2]["vision"], 1)
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="0,8",
                                                   ROUTER_QWEN_GPUS="0,8", VISION="08")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(self.router_config(out.stdout)["models"][0]["vision"], 8)
        # still refused when that card is not one of the entry's cards
        out, _ = self.router_dry_run_without_cards(stub, ROUTER_DS_GPUS="0", VISION="01")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("VISION=1 must name a card of the DeepSeek entry (ROUTER_DS_GPUS=0)",
                      out.stderr)

    def test_router_bad_values_refused(self):
        # Each router setting is checked before anything starts, also DRY_RUN.
        bad = {
            "ROUTER_DS_PARALLEL": ("0", "9", "x", "1.5"),
            "ROUTER_QWEN_PARALLEL": ("0", "9", "x", "1.5"),
            "ROUTER_DS_CTX": ("0", "-1", "x", "716800.5"),
            "ROUTER_QWEN_CTX": ("0", "-1", "x"),
            "MODEL_CACHE_MIB": ("-1", "x", "1.5"),
            "IDLE_SLEEP_S": ("-5", "x", "0.5"),
        }
        for name, values in bad.items():
            for value in values:
                router_dir = self.router_dir(marker=True)
                out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                                     BASALT_ROUTER_DIR=router_dir, **{name: value})
                self.assertEqual(out.returncode, 1, f"{name}={value}: {out.stdout}{out.stderr}")
                self.assertIn(f"router: {name} must be", out.stderr)
                self.assertNotIn("basalt-router.json", out.stdout)
                self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_needs_daemon(self):
        # One router server holds both models and swaps them in the background,
        # so a foreground start is refused before anything is written or launched.
        out = self.run_serve(free_port(), profile="router",
                             BASALT_ROUTER_DIR=self.router_dir(marker=True))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("llm-serve: router runs one background server for both models: "
                      "use llm-serve -d router", out.stderr)
        self.assertNotIn(MARKER, out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_missing_basalt_refused(self):
        missing = self.tmp / "no-such-basalt"
        out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=str(missing))
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(f"router: not found: {missing}/bin/basalt (set BASALT_ROUTER_DIR)",
                      out.stderr)
        self.assertNotIn("basalt-router.json", out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_missing_basalt_with_qwen4_gives_not_found(self):
        # A missing bin/basalt is reported by the not-found message, not by the
        # "needs a Basalt tree" refusal, even with ROUTER_QWEN4_35B=1 - and it fires
        # before any GPU wait or start.
        missing = self.tmp / "no-such-basalt-qwen4"
        out = self.run_serve(free_port(), profile="router", DRY_RUN="1",
                             BASALT_ROUTER_DIR=str(missing), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn(f"router: not found: {missing}/bin/basalt (set BASALT_ROUTER_DIR)",
                      out.stderr)
        self.assertNotIn("needs a Basalt tree", out.stderr)
        self.assertNotIn("basalt-router.json", out.stdout)
        self.assertFalse(self.logs.exists())

    def test_router_invalid_vision_refuses_before_starting(self):
        # qwen's regex and message, prefixed with the profile name.
        router_dir = self.router_dir(marker=True)
        self.write_holders()
        for bad in ("gpu", "-1", "1.5", "GPU0", "on"):
            for dry in ("0", "1"):
                # without -d the background-server refusal answers first (tested in
                # test_router_needs_daemon), so the live run must pass -d to reach
                # this check at all.
                args = ["-d", "router"] if dry == "0" else ["router"]
                out = subprocess.run([str(SCRIPT), *args], capture_output=True, text=True,
                                     timeout=30,
                                     env=self.serve_env(free_port(), VISION=bad, DRY_RUN=dry,
                                                        BASALT_ROUTER_DIR=router_dir))
                self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
                self.assertIn("router: VISION must be off, dynamic, cpu or a GPU number",
                              out.stderr)
                self.assertNotIn(MARKER, out.stdout)
                self.assertNotIn("basalt-router.json", out.stdout)
        self.assertFalse(self.logs.exists())

    def test_help_and_list_document_router_and_load(self):
        # Both listings must name the new profile and the new subcommand, and say
        # what makes the profile different: one entry loaded, the others parked,
        # and image input picked by the alias the request names.
        env = self.serve_env(free_port())
        for args in (["--help"], ["--list"]):
            out = subprocess.run([str(SCRIPT), *args], capture_output=True, text=True,
                                 timeout=30, env=env)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn("router", out.stdout)
            self.assertIn("parked in RAM", out.stdout)
            self.assertIn("-vision", out.stdout)
            self.assertIn("load", out.stdout)
            self.assertIn("needs -d", out.stdout)
            self.assertIn("duo", out.stdout)   # duo stays available
        help_text = subprocess.run([str(SCRIPT), "--help"], capture_output=True,
                                   text=True, timeout=30, env=env).stdout
        for knob in ("ROUTER_DS_PARALLEL", "ROUTER_DS_CTX", "ROUTER_QWEN_CTX",
                     "MODEL_CACHE_MIB", "IDLE_SLEEP_S", "BASALT_ROUTER_DIR",
                     "basalt-062", "llm-serve load <model>"):
            self.assertIn(knob, help_text)


class LlmServeStatsTest(unittest.TestCase):
    """--stats passes every --port it is given, in order, on to llm-stats -
    plus any Basalt server the probe finds on the known localhost ports."""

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
        # Stub nvidia-smi too: the real machine has live GPUs and --status maps
        # engine pids to real cards through it; the empty stub reports no
        # compute app, and the tests that need cards rewrite it.
        smi = self.stub_bin / "nvidia-smi"
        smi.write_text("#!/bin/sh\nexit 0\n")
        smi.chmod(0o755)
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

    def stub_ss_filtered(self, *specs):
        # Like stub_ss, but it honours the "sport = :N" filter the probe passes,
        # the way the real ss does: a filtered query prints only that port's
        # line, an unfiltered one every line.
        script = ["#!/bin/sh", 'want=""', 'for a in "$@"; do',
                  '  case "$a" in "sport = :"*) want="${a#"sport = :"}" ;;',
                  '  esac', 'done']
        for port, pid in specs:
            line = (f'LISTEN 0 256 127.0.0.1:{port} 0.0.0.0:* '
                    f'users:(("python",pid={pid},fd=3))')
            script.append(f'if [ -z "$want" ] || [ "$want" = "{port}" ]; then')
            script.append(f"  printf '%s\\n' '{line}'")
            script.append("fi")
        ss = self.stub_bin / "ss"
        ss.write_text("\n".join(script) + "\n")
        ss.chmod(0o755)

    def stub_ss_multi(self, port, *pids):
        # One LISTEN line naming several pids, like a forked listener that kept
        # the same socket open in each child: the users:(...) block carries one
        # pid= entry per pid. Honours the "sport = :N" filter like
        # stub_ss_filtered, and chmods the stub so it never rides on a previous
        # file's mode.
        users = ",".join(f'("python",pid={pid},fd={3 + i})'
                         for i, pid in enumerate(pids))
        line = (f'LISTEN 0 256 127.0.0.1:{port} 0.0.0.0:* '
                f'users:({users})')
        script = ["#!/bin/sh", 'want=""', 'for a in "$@"; do',
                  '  case "$a" in "sport = :"*) want="${a#"sport = :"}" ;;',
                  '  esac', 'done',
                  f'if [ -z "$want" ] || [ "$want" = "{port}" ]; then',
                  f"  printf '%s\\n' '{line}'",
                  "fi"]
        ss = self.stub_bin / "ss"
        ss.write_text("\n".join(script) + "\n")
        ss.chmod(0o755)

    def stub_curl(self, *basalt_ports):
        # Rewrite the stub `curl` so it answers a Basalt /v1/status only on
        # these ports and fails everywhere else: the probe's GETs never reach
        # the real machine, whose 8000/8020 may hold live basalt servers.
        script = ["#!/bin/sh", 'case "$*" in']
        for port in basalt_ports:
            script.append(f"  *127.0.0.1:{port}/v1/status*)")
            script.append("    printf '%s' '{\"service\": \"basalt\", \"model\": \"qwen4-35b-a3b\"}' ;;")
        script.append("  *) exit 1 ;;")
        script.append("esac")
        curl = self.stub_bin / "curl"
        curl.write_text("\n".join(script) + "\n")
        curl.chmod(0o755)

    def stub_flowtilla_curl(self, port):
        # The stub `curl` answers the four endpoints a live Flowtilla answers
        # on this port - /v1/status as basalt, /v1/models with four ids, /props
        # naming the loaded one, /v1/cards with its two residents - and fails
        # everywhere else: no GET of the probe or of --status ever reaches the
        # real machine, whose :8000 may hold a live server.
        models = json.dumps({"object": "list", "data": [
            {"id": "qwen4-35b-a3b", "status": {"value": "loaded"}},
            {"id": "deepseek-v4.1-flash", "status": {"value": "loaded"}},
            {"id": "qwen3.8-flash-next", "status": {"value": "unloaded"}},
            {"id": "qwen3.8-flash-next-vision", "status": {"value": "unloaded"}}]})
        cards = json.dumps({"cards": [
            {"card": 0, "residents": ["qwen4-35b-a3b"], "reserved_by": None},
            {"card": 1, "residents": ["deepseek-v4.1-flash"], "reserved_by": None}]})
        script = ["#!/bin/sh", 'case "$*" in']
        script.append(f"  *127.0.0.1:{port}/v1/status*)")
        script.append("    printf '%s' '{\"service\": \"basalt\", \"model\": \"qwen4-35b-a3b\"}' ;;")
        script.append(f"  *127.0.0.1:{port}/v1/models*)")
        script.append(f"    printf '%s' '{models}' ;;")
        script.append(f"  *127.0.0.1:{port}/props*)")
        script.append("    printf '%s' '{\"model_alias\": \"qwen4-35b-a3b\"}' ;;")
        script.append(f"  *127.0.0.1:{port}/v1/cards*)")
        script.append(f"    printf '%s' '{cards}' ;;")
        script.append("  *) exit 1 ;;")
        script.append("esac")
        curl = self.stub_bin / "curl"
        curl.write_text("\n".join(script) + "\n")
        curl.chmod(0o755)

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

    def fake_engine_server(self, port, config, packs):
        # A basalt-named server process (argv like a real one: serve --config)
        # that spawns one engine child per pack - basalt-named, --serve --model
        # <pack>, no --alias, the way a router starts its engines - and sleeps.
        # The engine pids go to a file so the test can map them to cards through
        # the nvidia-smi stub. The stub `ss` is left to the test: a run with two
        # such servers stubs both ports in one stub_ss call.
        pidfile = self.tmp / f"engine-pids-{port}"
        code = (
            "import os, subprocess, sys, time\n"
            "args = sys.argv[1:]\n"
            "pidfile, packs = args[3], args[4:]\n"
            "srv = '--serv' + 'e'\n"
            "py = os.environ['ENGINE_PYTHON']\n"
            "kids = [subprocess.Popen(['bash', '-c', 'exec -a \"$0\" \"$@\"',\n"
            "                          '/x/bin/basalt', py, '-c',\n"
            "                          'import time; time.sleep(600)',\n"
            "                          srv, '--model', p]) for p in packs]\n"
            "with open(pidfile, 'w') as f:\n"
            "    f.write(' '.join(str(k.pid) for k in kids) + '\\n')\n"
            "time.sleep(600)\n"
        )
        p = subprocess.Popen(["bash", "-c", 'exec -a "$0" "$@"', "/x/bin/basalt",
                              sys.executable, "-c", code, "serve", "--config",
                              str(config), str(pidfile), *packs],
                             env={**os.environ, "ENGINE_PYTHON": sys.executable})
        self.procs.append(p)
        cmdline = Path(f"/proc/{p.pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv0 = cmdline.read_bytes().split(b"\0", 1)[0]
            except OSError:
                argv0 = b""
            if argv0 == b"/x/bin/basalt":
                break  # exec -a has happened: the name is final
            if time.monotonic() > deadline:
                self.fail(f"fake engine server on port {port} never renamed itself")
            time.sleep(0.05)
        epids = []
        deadline = time.monotonic() + 10
        while True:
            if pidfile.exists():
                epids = pidfile.read_text().split()
                if len(epids) == len(packs):
                    break
            if time.monotonic() > deadline:
                self.fail(f"the engines of the fake server on port {port} never appeared")
            time.sleep(0.05)

        def kill_engines():
            for ep in epids:
                try:
                    os.kill(int(ep), signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass

        self.addCleanup(kill_engines)
        return p.pid, epids

    def stub_engine_cards(self, pid_card):
        # nvidia-smi stub: each pid sits on the card its (pid, card) pair
        # names; every card is listed with its index and a uuid named after it.
        fmt = "".join(f"%s, GPU-{card}\\n" for card in pid_card.values())
        gfmt = "".join(f"{card}, GPU-{card}\\n"
                       for card in sorted({c for c in pid_card.values()}, key=int))
        smi = self.stub_bin / "nvidia-smi"
        smi.write_text(
            "#!/bin/sh\n"
            "case \"$*\" in\n"
            f"  *--query-compute-apps*) printf '{fmt}' {' '.join(pid_card)} ;;\n"
            f"  *--query-gpu*) printf '{gfmt}' ;;\n"
            "esac\n"
            "exit 0\n")
        smi.chmod(0o755)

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

    def test_ports_ignores_a_server_started_by_a_cargo_test_binary(self):
        # A cargo test binary (argv[0] under target/<profile>/deps/) started
        # the basalt child: the server is a test's child, not one of ours, so
        # --ports must not list it.
        code = (
            "import subprocess, sys, time\n"
            "py = sys.argv[1]\n"
            "kid = subprocess.Popen(['bash', '-c', 'exec -a \"$0\" \"$@\"',\n"
            "                        'basalt', py, '-c',\n"
            "                        'import time; time.sleep(600)',\n"
            "                        '--config', 'c.json', '--port', '9316'])\n"
            "print(kid.pid, flush=True)\n"
            "time.sleep(600)\n"
        )
        # Inside a process renamed by exec -a, sys.executable is the fake
        # argv[0] (what a cargo test binary looks like from inside), so the
        # real interpreter rides along as an extra argv.
        parent = subprocess.Popen(
            ["bash", "-c", 'exec -a "$0" "$@"',
             "/x/flowtilla/target/debug/deps/tg1d_identity-0123456789abcdef",
             sys.executable, "-c", code, sys.executable],
            stdout=subprocess.PIPE, text=True)
        self.procs.append(parent)
        pipe = parent.stdout
        if pipe is None:
            self.fail("stdout pipe missing")
        line = pipe.readline().strip()
        self.assertNotEqual(line, "", "the fake cargo test binary never named its child")
        kid_pid = int(line)
        pipe.close()

        def kill_kid():
            try:
                os.kill(kid_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(kill_kid)
        self.stub_ss((9316, kid_pid))
        cmdline = Path(f"/proc/{kid_pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv = cmdline.read_bytes().split(b"\0")
            except OSError:
                argv = []
            if argv and argv[0] == b"basalt":
                break  # the child renamed itself: its argv is final
            if time.monotonic() > deadline:
                self.fail("the child of the fake cargo test binary never renamed itself")
            time.sleep(0.05)
        self.assertEqual(self.run_ports(), [])

    def test_ports_ignores_a_server_two_levels_below_a_cargo_test_binary(self):
        # Same shape as the test above, but a plain bash process sits between
        # the test binary and the basalt child: the ancestor walk must not
        # stop at the first step.
        middle = self.tmp / "middle.sh"
        middle.write_text(
            "#!/bin/bash\n"
            "pidfile=$1\n"
            "py=$2\n"
            "bash -c 'exec -a \"$0\" \"$@\"' basalt \"$py\" -c "
            "'import time; time.sleep(600)' --config c.json --port 9316 &\n"
            "kid=$!\n"
            "printf '%s\\n' \"$kid\" > \"$pidfile\"\n"
            "wait\n"
        )
        middle.chmod(0o755)
        code = (
            "import subprocess, sys, time\n"
            "py, pidfile, middle = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "mid = subprocess.Popen(['bash', middle, pidfile, py])\n"
            "deadline = time.monotonic() + 10\n"
            "while True:\n"
            "    try:\n"
            "        kid = int(open(pidfile).read().split()[0])\n"
            "        break\n"
            "    except (FileNotFoundError, ValueError, IndexError):\n"
            "        pass\n"
            "    if time.monotonic() > deadline:\n"
            "        sys.exit('the middle bash never named its child')\n"
            "    time.sleep(0.05)\n"
            "print(kid, mid.pid, flush=True)\n"
            "mid.wait()\n"
        )
        # Same as the test above: the renamed parent's sys.executable is the
        # fake argv[0], so the real interpreter rides along as an extra argv.
        parent = subprocess.Popen(
            ["bash", "-c", 'exec -a "$0" "$@"',
             "/x/flowtilla/target/debug/deps/tg1d_identity-0123456789abcdef",
             sys.executable, "-c", code, sys.executable,
             str(self.tmp / "kid-pid"), str(middle)],
            stdout=subprocess.PIPE, text=True)
        self.procs.append(parent)
        pipe = parent.stdout
        if pipe is None:
            self.fail("stdout pipe missing")
        line = pipe.readline().strip()
        self.assertNotEqual(line, "", "the fake cargo test binary never named its child")
        kid_pid, mid_pid = (int(part) for part in line.split())
        pipe.close()

        def kill_chain():
            for pid in (kid_pid, mid_pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        self.addCleanup(kill_chain)
        self.stub_ss((9316, kid_pid))
        cmdline = Path(f"/proc/{kid_pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv = cmdline.read_bytes().split(b"\0")
            except OSError:
                argv = []
            if argv and argv[0] == b"basalt":
                break  # the child renamed itself: its argv is final
            if time.monotonic() > deadline:
                self.fail("the child two levels below the fake test binary never renamed itself")
            time.sleep(0.05)
        self.assertEqual(self.run_ports(), [])

    def test_ports_keeps_a_server_whose_parent_is_not_a_test_binary(self):
        # The parent is a normal built binary, not one under target/*/deps/:
        # the basalt child it started is a real server and stays listed.
        code = (
            "import subprocess, sys, time\n"
            "py = sys.argv[1]\n"
            "kid = subprocess.Popen(['bash', '-c', 'exec -a \"$0\" \"$@\"',\n"
            "                        'basalt', py, '-c',\n"
            "                        'import time; time.sleep(600)',\n"
            "                        '--config', 'c.json', '--port', '9317'])\n"
            "print(kid.pid, flush=True)\n"
            "time.sleep(600)\n"
        )
        # Same as the cargo-test tests: the renamed parent's sys.executable is
        # the fake argv[0], so the real interpreter rides along as an argv.
        parent = subprocess.Popen(
            ["bash", "-c", 'exec -a "$0" "$@"',
             "/x/flowtilla/target/debug/flowtilla",
             sys.executable, "-c", code, sys.executable],
            stdout=subprocess.PIPE, text=True)
        self.procs.append(parent)
        pipe = parent.stdout
        if pipe is None:
            self.fail("stdout pipe missing")
        line = pipe.readline().strip()
        self.assertNotEqual(line, "", "the fake flowtilla binary never named its child")
        kid_pid = int(line)
        pipe.close()

        def kill_kid():
            try:
                os.kill(kid_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(kill_kid)
        self.stub_ss((9317, kid_pid))
        cmdline = Path(f"/proc/{kid_pid}/cmdline")
        deadline = time.monotonic() + 10
        while True:
            try:
                argv = cmdline.read_bytes().split(b"\0")
            except OSError:
                argv = []
            if argv and argv[0] == b"basalt":
                break  # the child renamed itself: its argv is final
            if time.monotonic() > deadline:
                self.fail("the child of the fake flowtilla binary never renamed itself")
            time.sleep(0.05)
        self.assertEqual(self.run_ports(), [f"9317 {kid_pid}"])

    def test_ports_adds_a_basalt_server_outside_llm_serve(self):
        # The Flowtilla canary: basalt under systemd on :8020, so no pid file,
        # and its listener is named `flowtilla`, not one of the server binaries
        # find_servers knows. The probe adds it from its /v1/status answer,
        # with the pid its listener reports.
        pid = self.fake_listener(8020, "flowtilla", "--config", "canary.json", "--port", "8020")
        self.stub_curl(8020)
        self.assertEqual(self.run_ports(), [f"8020 {pid}"])

    def test_stats_adds_the_canary_after_the_router(self):
        # The real shape: the router has a pid file, the canary does not and
        # answers as basalt on :8020. --stats passes both ports on, the router
        # first, and still asks for the rediscover.
        self.fake_server(8000)
        pid = self.fake_listener(8020, "flowtilla", "--port", "8020")
        self.stub_curl(8020)
        self.assertEqual(self.run_stats("--once"),
                         ["--port", "8000", "--port", "8020",
                          "--rediscover", str(self.bin / "llm-serve"), "--once"])

    def test_probe_keeps_the_router_port_before_the_canary(self):
        # Both Basalt servers outside llm-serve: the probe walks its known
        # ports ascending, so :8000 stays ahead of the canary's :8020.
        pid8 = self.fake_listener(8000, "flowtilla-router")
        pid2 = self.fake_listener(8020, "flowtilla")
        self.stub_ss_filtered((8000, pid8), (8020, pid2))
        self.stub_curl(8000, 8020)
        self.assertEqual(self.run_ports(), [f"8000 {pid8}", f"8020 {pid2}"])

    def test_probe_ignores_a_port_that_does_not_answer_basalt(self):
        # A known port whose /v1/status is not a basalt answer is not a Basalt
        # server and is not added.
        self.fake_listener(8020, "flowtilla")
        curl = self.stub_bin / "curl"
        curl.write_text("#!/bin/sh\nprintf '%s' '{\"object\": \"list\", \"data\": []}'\n")
        curl.chmod(0o755)
        self.assertEqual(self.run_ports(), [])

    def test_probe_reports_zero_when_the_listener_pid_cannot_be_read(self):
        # ss names no pid for a listener it cannot inspect (another user's
        # process): the port still answers as basalt, so it is listed with 0.
        line = 'LISTEN 0 128 127.0.0.1:8020 0.0.0.0:* users:(("flowtilla",fd=18))'
        (self.stub_bin / "ss").write_text(f"#!/bin/sh\nprintf '%s\\n' '{line}'\n")
        self.stub_curl(8020)
        self.assertEqual(self.run_ports(), ["8020 0"])

    def test_stats_port_flag_never_probes_the_canary(self):
        # --port N is filtered mode: no discovery of any kind runs, so a canary
        # answering on its known port is not added beside the one port asked for.
        self.fake_listener(8020, "flowtilla", "--port", "8020")
        self.stub_curl(8020)
        self.assertEqual(self.run_stats("--port", "9000"), ["--port", "9000"])

    def test_probe_does_not_repeat_a_port_find_servers_lists(self):
        # The router found by its listening socket is listed once: the probe
        # skips a port it already has, even when that port answers as basalt.
        pid = self.fake_listener(8000, "llama-server")
        self.stub_curl(8000, 8020)
        self.assertEqual(self.run_ports(), [f"8000 {pid}"])

    def test_probe_keeps_a_high_port_server_find_servers_lists(self):
        # A stray server on a high port - where this suite's own fake listeners
        # live - stays find_servers' to list: the probe neither hides it nor
        # mistakes it for the canary; the probed canary joins after it.
        pid_hi = self.fake_listener(9316, "llama-server")
        pid_can = self.fake_listener(8020, "flowtilla")
        self.stub_ss_filtered((9316, pid_hi), (8020, pid_can))
        self.stub_curl(8020)
        self.assertEqual(self.run_ports(), [f"9316 {pid_hi}", f"8020 {pid_can}"])

    def test_status_names_the_router_profile(self):
        # A router holds both models, so its config name is what tells the profiles
        # apart: the one model id a server answers /v1/models with must not turn it
        # into qwen or deepseek (here it answers nothing at all: the fake server
        # has no HTTP behind it, so the model column falls back to "-").
        port = free_port()
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-router.json"))
        self.stub_ss((port, pid))
        out = subprocess.run(
            [str(self.bin / "llm-serve"), "--status", "--port", str(port)],
            capture_output=True, text=True, timeout=30,
            env={"PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
                 "HOME": str(self.tmp / "home"),
                 "LOG_DIR": str(self.logs)})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"== port {port} | engine Basalt | profile router | model -", out.stdout)
        self.assertNotIn("profile qwen", out.stdout)

    def test_status_names_the_routers_active_model(self):
        # A router lists all three of its models with DeepSeek first and names the
        # loaded one only through /props model_alias: the "== port" line must take
        # the model from /props, not from data[0].
        class RouterHttpHandler(BaseHTTPRequestHandler):
            ROUTER_MODELS = {"data": [
                {"id": "deepseek-v4.1-flash", "status": {"value": "unloaded"}, "meta": {"n_ctx": 716800}},
                {"id": "qwen3.8-flash-next", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}},
                {"id": "qwen3.8-flash-next-vision", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}},
            ]}
            ROUTER_PROPS = {"model_alias": "qwen3.8-flash-next"}

            def do_GET(self):
                body = {"/v1/models": self.ROUTER_MODELS, "/props": self.ROUTER_PROPS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), RouterHttpHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-router.json"))
        self.stub_ss((port, pid))
        out = subprocess.run(
            [str(self.bin / "llm-serve"), "--status", "--port", str(port)],
            capture_output=True, text=True, timeout=30,
            env={"PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
                 "HOME": str(self.tmp / "home"),
                 "LOG_DIR": str(self.logs)})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"== port {port} | engine Basalt | profile router | model qwen3.8-flash-next",
                      out.stdout)
        self.assertNotIn("model deepseek", out.stdout)

    def run_status(self, port):
        return subprocess.run(
            [str(self.bin / "llm-serve"), "--status", "--port", str(port)],
            capture_output=True, text=True, timeout=30,
            env={"PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
                 "HOME": str(self.tmp / "home"),
                 "LOG_DIR": str(self.logs)})

    def run_status_all(self):
        # --status with no port: the unfiltered run, probe included.
        return subprocess.run(
            [str(self.bin / "llm-serve"), "--status"],
            capture_output=True, text=True, timeout=30,
            env={"PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
                 "HOME": str(self.tmp / "home"),
                 "LOG_DIR": str(self.logs)})

    def assert_flowtilla_status(self, out, port=8000):
        # The Done-when line: the Flowtilla server on :port is listed as a
        # Basalt router with the residents /v1/cards names, and the llm-stats
        # call it makes asks for the basalt engine.
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"== port {port} | engine Basalt | profile router | "
                      "model qwen4-35b-a3b + deepseek-v4.1-flash", out.stdout)
        tokens = out.stdout.split()
        self.assertIn("--engine", tokens)
        self.assertEqual(tokens[tokens.index("--engine") + 1], "basalt")

    def test_status_names_a_flowtilla_server_by_its_status_answer(self):
        # The blocker's shape: a Flowtilla server launched directly on :8000
        # (`flowtilla --config ... --port 8000`, argv[0] `flowtilla`, not
        # basalt), no pid file, and its listener is not one of the server
        # binaries find_servers knows. The probe on the filtered port finds it
        # through its /v1/status answer, and the engine check behind it names
        # it Basalt.
        self.fake_listener(8000, "flowtilla", "--port", "8000")
        self.stub_flowtilla_curl(8000)
        self.assert_flowtilla_status(self.run_status("8000"))

    def test_status_with_no_port_finds_the_flowtilla_server_on_8000(self):
        # Same server, found with no --port at all: the probe walks the known
        # localhost Basalt ports and :8000 answers as basalt.
        self.fake_listener(8000, "flowtilla", "--port", "8000")
        self.stub_flowtilla_curl(8000)
        self.assert_flowtilla_status(self.run_status_all())

    def test_status_lists_every_resident_of_a_cards_router(self):
        # A Basalt router answers /v1/cards: the header's model is every loaded
        # model - the residents of all cards, first-seen order, "hold:" names
        # parked rather than loaded, joined with " + " - not the single id a
        # /v1/models or /props answer would give.
        class CardsRouterHandler(BaseHTTPRequestHandler):
            ROUTER_CARDS = {"cards": [
                {"card": 0, "residents": ["qwen4-35b-a3b"], "reserved_by": None},
                {"card": 1, "residents": ["deepseek-v4.1-flash", "hold:qwen3.8-flash-next"],
                 "reserved_by": None},
            ]}
            ROUTER_MODELS = {"data": [
                {"id": "qwen4-35b-a3b", "status": {"value": "loaded"}},
                {"id": "deepseek-v4.1-flash", "status": {"value": "loaded"}},
            ]}

            def do_GET(self):
                body = {"/v1/cards": self.ROUTER_CARDS,
                        "/v1/models": self.ROUTER_MODELS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), CardsRouterHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-router.json"))
        self.stub_ss((port, pid))
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(
            f"== port {port} | engine Basalt | profile router | model qwen4-35b-a3b + deepseek-v4.1-flash",
            out.stdout)
        self.assertNotIn("hold:", out.stdout)

    def test_status_header_unchanged_when_v1_cards_is_missing(self):
        # A server without /v1/cards (404 here) keeps today's header byte for
        # byte: the model still comes from /v1/models refined by /props.
        class NoCardsRouterHandler(BaseHTTPRequestHandler):
            ROUTER_MODELS = {"data": [
                {"id": "deepseek-v4.1-flash", "status": {"value": "unloaded"}},
                {"id": "qwen3.8-flash-next", "status": {"value": "loaded"}},
                {"id": "qwen3.8-flash-next-vision", "status": {"value": "loaded"}},
            ]}
            ROUTER_PROPS = {"model_alias": "qwen3.8-flash-next"}

            def do_GET(self):
                body = {"/v1/models": self.ROUTER_MODELS, "/props": self.ROUTER_PROPS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), NoCardsRouterHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-router.json"))
        self.stub_ss((port, pid))
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"== port {port} | engine Basalt | profile router | model qwen3.8-flash-next",
                      out.stdout)

    def test_status_single_model_basalt_server_is_not_a_router(self):
        # A single-model Basalt server answers /v1/cards too: it wraps its one
        # model in a router internally. Without basalt-router.json on the
        # command line and with a single id from /v1/models it is not a router:
        # the header keeps the profile and model the other answers give it.
        class SingleModelBasaltHandler(BaseHTTPRequestHandler):
            MODELS = {"data": [{"id": "qwen4-35b-a3b", "status": {"value": "loaded"}}]}
            CARDS = {"cards": [{"card": 0, "residents": ["qwen4-35b-a3b"],
                                "reserved_by": None}]}

            def do_GET(self):
                body = {"/v1/models": self.MODELS, "/v1/cards": self.CARDS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), SingleModelBasaltHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-qwen.json"))
        self.stub_ss((port, pid))
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"== port {port} | engine Basalt | profile qwen | model qwen4-35b-a3b",
                      out.stdout)
        self.assertNotIn("profile router", out.stdout)

    def test_status_two_model_server_without_router_config_is_a_router(self):
        # No basalt-router.json on the command line, but /v1/models lists two
        # ids: the server is a router, and /v1/cards names its loaded models.
        class TwoModelBasaltHandler(BaseHTTPRequestHandler):
            MODELS = {"data": [{"id": "qwen4-35b-a3b", "status": {"value": "loaded"}},
                               {"id": "deepseek-v4.1-flash", "status": {"value": "loaded"}}]}
            CARDS = {"cards": [{"card": 0, "residents": ["qwen4-35b-a3b"], "reserved_by": None},
                               {"card": 1, "residents": ["deepseek-v4.1-flash"], "reserved_by": None}]}

            def do_GET(self):
                body = {"/v1/models": self.MODELS, "/v1/cards": self.CARDS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), TwoModelBasaltHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        pid = self.fake_listener(port, "basalt", "serve", "--config",
                                 str(self.logs / "basalt-qwen.json"))
        self.stub_ss((port, pid))
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(
            f"== port {port} | engine Basalt | profile router | model qwen4-35b-a3b + deepseek-v4.1-flash",
            out.stdout)

    def test_status_engine_line_shows_its_alias_and_cards(self):
        # An engine line (bin/basalt --serve ...) gets its alias, the real
        # cards and the gpu-mode appended after the ps columns; the command is
        # cut to keep the line within 150 columns, the label is not. The cards
        # are nvidia-smi's (the pid sits on GPU-aaa and GPU-bbb, cards 0 and
        # 1), not the cmdline's --gpu: Basalt runs the engine with
        # CUDA_VISIBLE_DEVICES set, so --gpu 1,0 there would be the visible
        # cards in the wrong order.
        port = free_port()
        pid = self.fake_listener(port, "/x/bin/basalt",
                                 "--serve", "--model", "/x/models/Qwen4-35B.basalt",
                                 "--alias", "qwen4-35b-a3b",
                                 "--gpu", "1,0", "--gpu-mode", "pool")
        self.stub_ss((port, pid))
        smi = self.stub_bin / "nvidia-smi"
        smi.write_text(
            "#!/bin/sh\n"
            "case \"$*\" in\n"
            f"  *--query-compute-apps*) printf '%s, GPU-aaa\\n%s, GPU-bbb\\n' {pid} {pid} ;;\n"
            "  *--query-gpu*) printf '0, GPU-aaa\\n1, GPU-bbb\\n' ;;\n"
            "esac\n"
            "exit 0\n")
        smi.chmod(0o755)
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if str(pid) in l and "--serve" in l]
        self.assertEqual(len(lines), 1, out.stdout)
        self.assertTrue(lines[0].endswith(" [qwen4-35b-a3b cards 0,1 mode pool]"), lines[0])
        self.assertLessEqual(len(lines[0]), 150)

    def test_status_engine_line_cards_come_from_nvidia_smi(self):
        # The engine's --gpu 0 is an index among the cards visible to it
        # (CUDA_VISIBLE_DEVICES), not a real card: nvidia-smi puts the pid on
        # card 1, and that is what the label must say.
        port = free_port()
        pid = self.fake_listener(port, "/x/bin/basalt",
                                 "--serve", "--model", "/x/models/Qwen4-35B.basalt",
                                 "--alias", "qwen4-35b-a3b",
                                 "--gpu", "0", "--gpu-mode", "pool")
        self.stub_ss((port, pid))
        smi = self.stub_bin / "nvidia-smi"
        smi.write_text(
            "#!/bin/sh\n"
            "case \"$*\" in\n"
            f"  *--query-compute-apps*) printf '%s, GPU-bbb\\n' {pid} ;;\n"
            "  *--query-gpu*) printf '0, GPU-aaa\\n1, GPU-bbb\\n' ;;\n"
            "esac\n"
            "exit 0\n")
        smi.chmod(0o755)
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if str(pid) in l and "--serve" in l]
        self.assertEqual(len(lines), 1, out.stdout)
        self.assertTrue(lines[0].endswith(" [qwen4-35b-a3b cards 1 mode pool]"), lines[0])
        self.assertLessEqual(len(lines[0]), 150)
        self.assertNotIn("cards 0", out.stdout)

    def test_status_engine_line_falls_back_to_the_model_file_name(self):
        # No --alias on the engine line: the --model file name stands in, and
        # with no --gpu or --gpu-mode there is no cards or mode part.
        port = free_port()
        pid = self.fake_listener(port, "/x/bin/basalt",
                                 "--serve", "--model", "/x/models/DeepSeek-V4.1-Flash.basalt")
        self.stub_ss((port, pid))
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if str(pid) in l and "--serve" in l]
        self.assertEqual(len(lines), 1, out.stdout)
        self.assertTrue(lines[0].endswith(" [DeepSeek-V4.1-Flash.basalt]"), lines[0])
        self.assertLessEqual(len(lines[0]), 150)

    def test_status_engine_line_prefers_the_router_resident_over_the_pack_name(self):
        # A router starts its engines without --alias, so the label would be the
        # pack file name from --model. The router answers /v1/cards: the engine
        # sits on card 0 / card 1, and the single resident of that card (the
        # loaded model, not the parked hold: ones) names the engine line.
        class ResidentRouterHandler(BaseHTTPRequestHandler):
            ROUTER_MODELS = {"data": [
                {"id": "qwen3.8-flash-next-vision", "status": {"value": "loaded"}},
                {"id": "qwen4-35b-a3b", "status": {"value": "loaded"}},
            ]}
            ROUTER_CARDS = {"cards": [
                {"card": 0, "residents": ["qwen3.8-flash-next-vision"], "reserved_by": None},
                {"card": 1, "residents": ["qwen4-35b-a3b"], "reserved_by": None},
            ]}

            def do_GET(self):
                body = {"/v1/cards": self.ROUTER_CARDS,
                        "/v1/models": self.ROUTER_MODELS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), ResidentRouterHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        ppid, epids = self.fake_engine_server(
            port, self.logs / "basalt-router.json",
            ["/x/models/Qwen3.8-FN-UD-Q4_K_XL.vision.basalt",
             "/x/models/Qwen4-35B-A3B-UD-Q8_K_XL-mtp-vision-dflash2.basalt"])
        self.stub_ss((port, ppid))
        self.stub_engine_cards({epids[0]: "0", epids[1]: "1"})
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if "--serve" in l]
        self.assertEqual(len(lines), 2, out.stdout)
        by_pid = {l.split(None, 1)[0]: l for l in lines}
        self.assertTrue(
            by_pid[epids[0]].endswith(" [qwen3.8-flash-next-vision cards 0]"), by_pid[epids[0]])
        self.assertTrue(
            by_pid[epids[1]].endswith(" [qwen4-35b-a3b cards 1]"), by_pid[epids[1]])

    def test_status_engine_line_keeps_the_pack_name_for_two_residents_or_a_hold(self):
        # One card holds two models and another only a parked hold: name -
        # neither card has a single resident to stand in for the pack file, so
        # both engines keep the --model file name.
        class AmbiguousRouterHandler(BaseHTTPRequestHandler):
            ROUTER_MODELS = {"data": [
                {"id": "qwen3.8-flash-next-vision", "status": {"value": "loaded"}},
                {"id": "qwen4-35b-a3b", "status": {"value": "loaded"}},
            ]}
            ROUTER_CARDS = {"cards": [
                {"card": 0, "residents": ["qwen3.8-flash-next-vision", "qwen4-35b-a3b"],
                 "reserved_by": None},
                {"card": 1, "residents": ["hold:deepseek-v4.1-flash"], "reserved_by": None},
            ]}

            def do_GET(self):
                body = {"/v1/cards": self.ROUTER_CARDS,
                        "/v1/models": self.ROUTER_MODELS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), AmbiguousRouterHandler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        ppid, epids = self.fake_engine_server(
            port, self.logs / "basalt-router.json",
            ["/x/models/AlphaPack.basalt", "/x/models/GammaPack.basalt"])
        self.stub_ss((port, ppid))
        self.stub_engine_cards({epids[0]: "0", epids[1]: "1"})
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if "--serve" in l]
        self.assertEqual(len(lines), 2, out.stdout)
        by_pid = {l.split(None, 1)[0]: l for l in lines}
        self.assertTrue(by_pid[epids[0]].endswith(" [AlphaPack.basalt cards 0]"),
                        by_pid[epids[0]])
        self.assertTrue(by_pid[epids[1]].endswith(" [GammaPack.basalt cards 1]"),
                        by_pid[epids[1]])

    def test_status_non_router_engine_after_a_router_keeps_the_pack_name(self):
        # Two ports in one run: a router first, then a single-model Basalt
        # server that answers /v1/cards too but is not a router (no
        # basalt-router.json, one id from /v1/models). The second port must not
        # see the router's cards answer: its engine keeps the pack file name.
        class RouterHandler(BaseHTTPRequestHandler):
            ROUTER_MODELS = {"data": [
                {"id": "alpha-model", "status": {"value": "loaded"}},
                {"id": "beta-model", "status": {"value": "loaded"}},
            ]}
            ROUTER_CARDS = {"cards": [
                {"card": 0, "residents": ["alpha-router"], "reserved_by": None},
                {"card": 1, "residents": ["beta-router"], "reserved_by": None},
            ]}

            def do_GET(self):
                body = {"/v1/cards": self.ROUTER_CARDS,
                        "/v1/models": self.ROUTER_MODELS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        class SoloHandler(BaseHTTPRequestHandler):
            SOLO_MODELS = {"data": [{"id": "solo-model", "status": {"value": "loaded"}}]}
            SOLO_CARDS = {"cards": [{"card": 0, "residents": ["solo-resident"],
                                     "reserved_by": None}]}

            def do_GET(self):
                body = {"/v1/cards": self.SOLO_CARDS,
                        "/v1/models": self.SOLO_MODELS}.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        # find_servers sorts the ports: bind both at once so the router gets
        # the lower one and is answered first in the run.
        s1, s2 = socket.socket(), socket.socket()
        try:
            s1.bind(("127.0.0.1", 0))
            p_router = s1.getsockname()[1]
            s2.bind(("127.0.0.1", 0))
            p_solo = s2.getsockname()[1]
        finally:
            s1.close()
            s2.close()
        if p_solo < p_router:
            p_router, p_solo = p_solo, p_router
        router_server = HTTPServer(("127.0.0.1", p_router), RouterHandler)
        solo_server = HTTPServer(("127.0.0.1", p_solo), SoloHandler)
        for srv in (router_server, solo_server):
            threading.Thread(target=srv.serve_forever,
                             kwargs={"poll_interval": 0.01}, daemon=True).start()
            self.addCleanup(srv.shutdown)
            self.addCleanup(srv.server_close)
        rpid, repids = self.fake_engine_server(
            p_router, self.logs / "basalt-router.json", ["/x/models/RouterPack.basalt"])
        spid, sepids = self.fake_engine_server(
            p_solo, self.logs / "basalt-qwen.json", ["/x/models/SoloPack.basalt"])
        self.stub_ss((p_router, rpid), (p_solo, spid))
        self.stub_engine_cards({repids[0]: "0", sepids[0]: "1"})
        out = subprocess.run(
            [str(self.bin / "llm-serve"), "--status"],
            capture_output=True, text=True, timeout=30,
            env={"PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
                 "HOME": str(self.tmp / "home"),
                 "LOG_DIR": str(self.logs)})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        lines = [l for l in out.stdout.splitlines() if "--serve" in l]
        self.assertEqual(len(lines), 2, out.stdout)
        by_pid = {l.split(None, 1)[0]: l for l in lines}
        self.assertTrue(by_pid[repids[0]].endswith(" [alpha-router cards 0]"),
                        by_pid[repids[0]])
        self.assertTrue(by_pid[sepids[0]].endswith(" [SoloPack.basalt cards 1]"),
                        by_pid[sepids[0]])

    def test_status_engine_line_with_a_long_label_cuts_at_a_fixed_width(self):
        # A 200-char label used to make the cut offset 150 - len(label)
        # negative: the command part now keeps one fixed width - the first 110
        # characters of the line - and the label itself is never cut.
        alias = "L" * 200
        port = free_port()
        pid = self.fake_listener(port, "/x/bin/basalt",
                                 "--serve", "--model", "/x/models/LongPack.basalt",
                                 "--alias", alias)
        out = self.run_status(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("bash:", out.stderr)
        lines = [l for l in out.stdout.splitlines() if "--serve" in l]
        self.assertEqual(len(lines), 1, out.stdout)
        self.assertEqual(lines[0][110:], f" [{alias}]")

    def test_proc_cmdline_is_silent_and_keeps_the_status(self):
        # A process that exits between listing and reading its cmdline: the
        # /proc read must not print the shell's redirect error, the live read
        # must keep succeeding, and the dead read must stay a failure.
        helpers = subprocess.run(
            ["sed", "-n", "/^main()/q;p", str(SCRIPT)],
            capture_output=True, text=True, check=True).stdout
        proc = subprocess.run(
            ["bash", "-c", helpers
             + '\nproc_cmdline "$$" && live=0 || live=1'
             + '\nproc_cmdline 999999999 && dead=0 || dead=1'
             + '\nprintf "live=%s dead=%s\\n" "$live" "$dead" >&2\n'],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.stderr, "live=0 dead=1\n")
        self.assertTrue(proc.stdout.startswith("bash -c"), proc.stdout[:40])

    def run_stop(self, *args, extra_env=None):
        # --stop the way run_ports runs --ports: the same env, so the same stub
        # `ss` (only the pairs stub_ss wrote) first on PATH. A stub `pgrep` that
        # exits 1 makes the global pgrep in --stop find nothing, so it can never
        # signal a real llama-server running on this machine. The timeout is
        # above the 30 s port-release wait llm-serve does after a stop: the
        # stub `ss` still reports the (now dead) listener, so that loop runs
        # to its end before --stop returns. extra_env adds to the env (e.g.
        # DRY_RUN for the dry --stop path).
        pgrep = self.stub_bin / "pgrep"
        pgrep.write_text("#!/bin/sh\nexit 1\n")
        pgrep.chmod(0o755)
        env = {
            "PATH": f"{self.stub_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "LOG_DIR": str(self.logs),
        }
        if extra_env:
            env.update(extra_env)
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

    def test_stop_dry_run_names_a_flowtilla_listener_without_stopping_it(self):
        # The live check: DRY_RUN=1 --stop 8000 names the target it would stop
        # and signals nothing - the Flowtilla server on :8000 stays up. The
        # port answers as basalt, so the listener is ours to stop, even though
        # its argv names none of our servers.
        pid = self.fake_listener(8000, "flowtilla", "--port", "8000")
        self.stub_flowtilla_curl(8000)
        out = self.run_stop("8000", extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid} on port 8000", out.stdout)
        self.assertIsNone(self.procs[-1].poll(),
                          "DRY_RUN --stop killed the flowtilla listener")

    def test_stop_all_dry_run_names_a_flowtilla_listener(self):
        # Bare DRY_RUN=1 --stop: the sweep claims the Basalt-answering
        # listener too, and names it without stopping it.
        pid = self.fake_listener(8020, "flowtilla", "--port", "8020")
        self.stub_flowtilla_curl(8020)
        out = self.run_stop(extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid} on port 8020", out.stdout)
        self.assertIsNone(self.procs[-1].poll(),
                          "DRY_RUN --stop killed the flowtilla listener")

    def test_stop_dry_run_names_a_pidfile_server_without_stopping_it(self):
        # The pidfile path too: DRY_RUN names the group it would stop and
        # signals nothing - the server stays up, the pid file stays.
        self.fake_server(9340)
        p = self.procs[-1]
        out = self.run_stop("9340", extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {p.pid} (pid file {self.logs / 'serve-9340.pid'})",
                      out.stdout)
        self.assertIsNone(p.poll(), "DRY_RUN --stop killed the pidfile server")
        self.assertTrue((self.logs / "serve-9340.pid").exists(),
                        "DRY_RUN --stop removed the pid file")

    def test_stop_port_refuses_an_ordinary_http_server_that_is_not_basalt(self):
        # An ordinary HTTP server on the port: its /v1/status answer is an
        # HTML 404, not a Basalt one, so --stop still refuses it - the
        # Basalt probe widens what --stop claims, it does not empty it.
        class PlainHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_error(404)

            def log_message(self, *args):
                pass

        port = free_port()
        server = HTTPServer(("127.0.0.1", port), PlainHandler)
        threading.Thread(target=server.serve_forever,
                         kwargs={"poll_interval": 0.01}, daemon=True).start()
        # server_close runs after shutdown: addCleanup is LIFO, so the last
        # added (shutdown) is the first run.
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.fake_listener(port, "plain-httpd", "--port", str(port))
        out = self.run_stop(str(port))
        self.assertIsNone(self.procs[-1].poll(), "ordinary HTTP server was killed")
        self.assertIn("not a server we manage", out.stdout + out.stderr)
        self.assertNotEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_stop_port_refuses_a_listener_whose_port_does_not_answer_basalt(self):
        # A Flowtilla-named listener on :8000 whose port answers something
        # that is not a Basalt status (a plain HTTP API here): --stop refuses
        # it as before, and DRY_RUN changes no refusal.
        self.fake_listener(8000, "flowtilla", "--port", "8000")
        curl = self.stub_bin / "curl"
        curl.write_text('#!/bin/sh\nprintf \'%s\' \'{"object": "list", "data": []}\'\n')
        curl.chmod(0o755)
        out = self.run_stop("8000")
        self.assertIsNone(self.procs[-1].poll(), "non-Basalt listener was killed")
        self.assertIn("not a server we manage", out.stdout + out.stderr)
        self.assertNotEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_stop_all_dry_run_names_every_pid_of_a_multi_pid_listener(self):
        # A forked listener keeps one socket but lists two pids on its ss line:
        # the bare sweep must parse every pid= and name both known-server pids,
        # one line each - not just the first pid the line carries.
        pid1 = self.fake_listener(9401, "llama-server")
        pid2 = self.fake_listener(9401, "llama-server")
        self.stub_ss_multi(9401, pid1, pid2)
        out = self.run_stop(extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid1} on port 9401", out.stdout)
        self.assertIn(f"Would stop pid {pid2} on port 9401", out.stdout)
        self.assertEqual(out.stdout.count(f"Would stop pid {pid1} "), 1)
        self.assertEqual(out.stdout.count(f"Would stop pid {pid2} "), 1)

    def test_stop_port_with_two_pids_refuses_the_unknown_pid(self):
        # Two pids share the port and the port would answer Basalt, but the
        # answer must not vouch for the pid whose argv is not a known server:
        # the known one is named, the unknown one is refused and left running.
        pid_known = self.fake_listener(9402, "llama-server")
        pid_unknown = self.fake_listener(9402, "flowtilla")
        self.stub_ss_multi(9402, pid_known, pid_unknown)
        self.stub_flowtilla_curl(9402)   # the port answers Basalt
        out = self.run_stop("9402", extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid_known} on port 9402", out.stdout)
        self.assertNotIn(f"Would stop pid {pid_unknown}", out.stdout)
        self.assertIn("not a server we manage", out.stdout)
        self.assertIsNone(self.procs[-1].poll(), "unknown pid was killed")

    def test_stop_all_with_two_pids_leaves_the_unknown_pid_alone(self):
        # The bare sweep's Basalt answer vouches only for a single-listener
        # port: with two pids on the port, the known-server one is named and
        # the unknown one is left running, not swept in by the port's answer.
        pid_known = self.fake_listener(9403, "llama-server")
        pid_unknown = self.fake_listener(9403, "flowtilla")
        self.stub_ss_multi(9403, pid_known, pid_unknown)
        self.stub_flowtilla_curl(9403)
        out = self.run_stop(extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid_known} on port 9403", out.stdout)
        self.assertNotIn(f"Would stop pid {pid_unknown}", out.stdout)
        self.assertIsNone(self.procs[-1].poll(), "unknown pid was killed")

    def test_stop_all_dry_run_names_a_pid_on_two_ports_once(self):
        # A pid that listens on two ports is processed once per port but named
        # at most once: the bare DRY_RUN sweep must not print the same pid on
        # two "Would stop" lines.
        pid = self.fake_listener(9404, "llama-server")
        self.stub_ss((9404, pid), (9405, pid))
        out = self.run_stop(extra_env={"DRY_RUN": "1"})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"Would stop pid {pid}", out.stdout)
        self.assertEqual(out.stdout.count(f"Would stop pid {pid} "), 1)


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
        # Same for the router build (router checks BASALT_ROUTER_DIR/bin/basalt).
        self.router_dir = self.tmp / "basalt-router-dir"
        (self.router_dir / "bin").mkdir(parents=True)
        router_basalt = self.router_dir / "bin" / "basalt"
        router_basalt.write_text(f"#!/bin/sh\necho {MARKER}\n")
        router_basalt.chmod(0o755)
        # Temp opencode.json (never the real ~/.config one): llamacpp serves
        # port_a and knows the three router aliases, plus the
        # deepseek-v4.1-flash-vision entry an earlier router left behind - the
        # sync must leave that one alone. llamacpp2 serves port_b with
        # deepseek-v4.1-flash only; "other" on port_c has "models": [], a shape jq
        # must never index.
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
                        "qwen3.8-flash-next-vision": {"limit": {"context": 111}},
                        "deepseek-v4.1-flash": {"limit": {"context": 111}},
                        "deepseek-v4.1-flash-vision": {"limit": {"context": 111}},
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

    def run_router(self, port, **env):
        # router needs -d, so the stub's MARKER goes to its log file rather than
        # to stdout; what stdout carries is the opencode sync report.
        base = {
            "PATH": f"{self.stub}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "MODELS": str(self.tmp / "models"),
            "LOG_DIR": str(self.logs),
            "PORT": str(port),
            "BASALT_ROUTER_DIR": str(self.router_dir),
            # the router's card default needs nvidia-smi, and this stub only
            # answers enough for the GPU check to fail open: name the cards
            "ROUTER_DS_GPUS": "0,1",
            "ROUTER_QWEN_GPUS": "0",
            "OPENCODE_CONFIG_FILE": str(self.cfg),
        }
        base.update(env)
        return subprocess.run([str(SCRIPT), "-d", "router"], capture_output=True,
                              text=True, timeout=30, env=base)

    def write_qwen4_pack(self):
        # The Qwen4 model file where the router's default QWEN4_35B_PACK looks for
        # it (run_router points MODELS at tmp/models): ROUTER_QWEN4_35B=1 is strict
        # and refuses a missing pack before any start.
        pack = self.tmp / "models/qwen4-35b-a3b/basalt/Qwen4-35B-A3B-UD-Q8_K_XL-mtp.basalt"
        pack.parent.mkdir(parents=True, exist_ok=True)
        pack.write_text("pack\n")
        return str(pack)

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
        # Point "other" (whose "models" is []) at the very port being started. It
        # holds no alias and is never written to, so the sync goes on with the
        # provider that does hold it. It used to make jq exit 5 and stop the sync
        # with "cannot read", and under set -e an unguarded assignment would have
        # aborted llm-serve before the server started.
        cfg = json.loads(self.cfg.read_text())
        cfg["provider"]["other"]["options"]["baseURL"] = f"http://127.0.0.1:{self.port_b}/v1"
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        out = self.run_deepseek(self.port_b, OPENCODE_SYNC="limit", PARALLEL="2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        self.assertNotIn("cannot read", out.stderr)
        self.assertIn("opencode: llamacpp2/deepseek-v4.1-flash context -> 716800", out.stdout)
        result = json.loads(self.cfg.read_text())
        providers = result["provider"]
        self.assertEqual(providers["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # the provider whose "models" is an array is left exactly as it was, and so
        # is the one on the other port
        self.assertEqual(providers["other"], before["provider"]["other"])
        self.assertEqual(providers["llamacpp"], before["provider"]["llamacpp"])

    def test_opencode_sync_default_unchanged(self):
        out = self.run_deepseek(self.port_b, OPENCODE_SYNC="1", PARALLEL="2",
                                OPENCODE_PROVIDER="llamacpp2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(MARKER, out.stdout)
        cfg = json.loads(self.cfg.read_text())
        self.assertEqual(cfg["model"], "llamacpp2/deepseek-v4.1-flash")
        self.assertEqual(cfg["small_model"], "llamacpp2/deepseek-v4.1-flash")
        self.assertEqual(cfg["provider"]["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 716800)

    # The router serves three aliases from one server (DeepSeek with its image
    # encoder, Qwen with and without it): the default sync must give opencode
    # text-only Qwen as the default model and one context limit per alias.

    def test_router_sync_sets_every_limit(self):
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Profile: router", out.stdout)
        self.assertIn("opencode: default model -> llamacpp/qwen3.8-flash-next (ctx 262144)",
                      out.stdout)
        self.assertIn("opencode: llamacpp/deepseek-v4.1-flash context -> 716800", out.stdout)
        self.assertIn("opencode: llamacpp/qwen3.8-flash-next-vision context -> 262144",
                      out.stdout)
        self.assertNotIn("deepseek-v4.1-flash-vision", out.stdout)
        cfg = json.loads(self.cfg.read_text())
        models = cfg["provider"]["llamacpp"]["models"]
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # the entry an earlier router config had: no longer served, so not touched
        self.assertEqual(models["deepseek-v4.1-flash-vision"]["limit"]["context"], 111)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(cfg["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(cfg["small_model"], "llamacpp/qwen3.8-flash-next")
        # the other providers, on other ports, are left alone
        self.assertEqual(cfg["provider"]["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 222)
        self.assertEqual(cfg["provider"]["other"]["models"], [])

    def test_router_sync_moves_a_deepseek_default_to_qwen(self):
        # A config left by the old router default: a router start must move
        # model and small_model to the text-only Qwen opencode runs on, so the
        # title requests (small_model) do not swap the router's model.
        cfg = json.loads(self.cfg.read_text())
        cfg["model"] = "llamacpp/deepseek-v4.1-flash"
        cfg["small_model"] = "llamacpp/deepseek-v4.1-flash"
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: default model -> llamacpp/qwen3.8-flash-next (ctx 262144)",
                      out.stdout)
        cfg = json.loads(self.cfg.read_text())
        self.assertEqual(cfg["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(cfg["small_model"], "llamacpp/qwen3.8-flash-next")

    def test_router_sync_uses_the_ctx_overrides(self):
        # The limits come from the same knobs the config is written from, and the
        # two Qwen variants budget the same context.
        out = self.run_router(self.port_a, ROUTER_DS_CTX="400000", ROUTER_QWEN_CTX="131072")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: default model -> llamacpp/qwen3.8-flash-next (ctx 131072)",
                      out.stdout)
        self.assertIn("opencode: llamacpp/deepseek-v4.1-flash context -> 400000",
                      out.stdout)
        models = json.loads(self.cfg.read_text())["provider"]["llamacpp"]["models"]
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 400000)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 131072)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 131072)

    def test_router_sync_adds_the_qwen4_alias_with_its_context(self):
        # With ROUTER_QWEN4_35B=1 the Qwen4 entry is opencode's default alias, and
        # opencode may not know it yet: the full sync creates the missing
        # qwen4-35b-a3b from the provider's qwen3.8-flash-next entry (the
        # template), gives it its own context and an output limit of 65536, and
        # makes it opencode's default.
        cfg = json.loads(self.cfg.read_text())
        default = cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        default["id"] = "qwen3.8-flash-next"
        default["name"] = "Qwen3.8 Flash Next"
        default["options"] = {"top_k": 40}   # a field the created entry must copy
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: default model -> llamacpp/qwen4-35b-a3b (ctx 262144)",
                      out.stdout)
        self.assertIn("opencode: added llamacpp/qwen4-35b-a3b "
                      "(copy of llamacpp/qwen3.8-flash-next: limit.output 65536 set - "
                      "it thinks long at xhigh)", out.stdout)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(result["small_model"], "llamacpp/qwen4-35b-a3b")
        models = result["provider"]["llamacpp"]["models"]
        q4 = models["qwen4-35b-a3b"]
        self.assertEqual(q4["id"], "qwen4-35b-a3b")
        self.assertEqual(q4["name"], "qwen4-35b-a3b")
        self.assertEqual(q4["options"], {"top_k": 40})   # copied from the template
        self.assertEqual(q4["limit"]["context"], 262144)
        self.assertEqual(q4["limit"]["output"], 65536)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        # the stale entry of an earlier router: not served, so not touched
        self.assertEqual(models["deepseek-v4.1-flash-vision"]["limit"]["context"], 111)
        # the provider on the other port: not on this port, so untouched
        self.assertEqual(result["provider"]["llamacpp2"], before["provider"]["llamacpp2"])

    def test_router_sync_full_default_becomes_qwen4(self):
        # With ROUTER_QWEN4_35B=1 and the entry already in llamacpp, the full sync
        # makes qwen4-35b-a3b opencode's default: .model and .small_model follow
        # it, it carries ROUTER_QWEN4_35B_CTX, and qwen3.8-flash-next joins the
        # extras with ROUTER_QWEN_CTX instead of being the default.
        cfg = json.loads(self.cfg.read_text())
        cfg["provider"]["llamacpp"]["models"]["qwen4-35b-a3b"] = {"limit": {"context": 111}}
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-default"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: default model -> llamacpp/qwen4-35b-a3b (ctx 262144)",
                      out.stdout)
        self.assertIn("opencode: llamacpp/deepseek-v4.1-flash context -> 716800", out.stdout)
        self.assertIn("opencode: llamacpp/qwen3.8-flash-next context -> 262144", out.stdout)
        self.assertIn("opencode: llamacpp/qwen3.8-flash-next-vision context -> 262144",
                      out.stdout)
        self.assertNotIn("opencode: added", out.stdout)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(result["small_model"], "llamacpp/qwen4-35b-a3b")
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen4-35b-a3b"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        # the stale entry of an earlier router: not served, so not touched
        self.assertEqual(models["deepseek-v4.1-flash-vision"]["limit"]["context"], 111)
        # the providers on the other ports are untouched
        self.assertEqual(result["provider"]["llamacpp2"], before["provider"]["llamacpp2"])
        self.assertEqual(result["provider"]["other"], before["provider"]["other"])

    def test_router_sync_limit_creates_the_missing_qwen4_alias(self):
        # With ROUTER_QWEN4_35B=1 the Qwen4 entry is the default alias of the limit
        # sync too, and opencode may not know it yet: the sync creates the
        # missing qwen4-35b-a3b from the provider's qwen3.8-flash-next entry
        # (the template), restates every limit, and says nothing about the
        # default model.
        cfg = json.loads(self.cfg.read_text())
        default = cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        default["id"] = "qwen3.8-flash-next"
        default["name"] = "Qwen3.8 Flash Next"
        default["options"] = {"top_k": 40}
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        q4_dir = self.tmp / "basalt-router-qwen4-limit"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: added llamacpp/qwen4-35b-a3b "
                      "(copy of llamacpp/qwen3.8-flash-next: limit.output 65536 set - "
                      "it thinks long at xhigh)", out.stdout)
        self.assertIn("opencode: llamacpp/qwen4-35b-a3b context -> 262144", out.stdout)
        result = json.loads(self.cfg.read_text())
        models = result["provider"]["llamacpp"]["models"]
        q4 = models["qwen4-35b-a3b"]
        self.assertEqual(q4["id"], "qwen4-35b-a3b")
        self.assertEqual(q4["options"], {"top_k": 40})   # copied from the template
        self.assertEqual(q4["limit"]["context"], 262144)
        self.assertEqual(q4["limit"]["output"], 65536)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        # a limit-only sync says nothing about the default model ...
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(result["small_model"], "llamacpp/qwen3.8-flash-next")
        # ... and nothing about the provider on the other port
        self.assertEqual(result["provider"]["llamacpp2"], before["provider"]["llamacpp2"])

    def test_router_sync_limit_updates_every_alias(self):
        # OPENCODE_SYNC=limit is how a restarted router re-states its limits without
        # touching opencode's default model: the two Qwen aliases have to move with
        # the DeepSeek one, each to the context of its own model.
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              ROUTER_DS_CTX="400000", ROUTER_QWEN_CTX="131072")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: llamacpp/deepseek-v4.1-flash context -> 400000", out.stdout)
        self.assertIn("opencode: llamacpp/qwen3.8-flash-next context -> 131072", out.stdout)
        self.assertIn("opencode: llamacpp/qwen3.8-flash-next-vision context -> 131072",
                      out.stdout)
        cfg = json.loads(self.cfg.read_text())
        models = cfg["provider"]["llamacpp"]["models"]
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 400000)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 131072)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 131072)
        # the stale entry of an earlier router: not served, so not touched
        self.assertEqual(models["deepseek-v4.1-flash-vision"]["limit"]["context"], 111)
        # a limit-only sync says nothing about the default model ...
        self.assertEqual(cfg["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(cfg["small_model"], "llamacpp/qwen3.8-flash-next")
        # ... and nothing about the providers on the other ports
        self.assertEqual(cfg["provider"]["llamacpp2"]["models"]["deepseek-v4.1-flash"]["limit"]["context"], 222)
        self.assertEqual(cfg["provider"]["other"]["models"], [])

    def test_router_sync_limit_creates_a_missing_extra_alias(self):
        # A missing extra no longer stops a limit-only sync: with
        # qwen3.8-flash-next-vision dropped, the sync creates it from the default
        # alias's entry and still moves every other alias to its own context,
        # without touching the default model.
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next-vision"]
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: added llamacpp/qwen3.8-flash-next-vision", out.stdout)
        result = json.loads(self.cfg.read_text())
        models = result["provider"]["llamacpp"]["models"]
        vision = models["qwen3.8-flash-next-vision"]
        self.assertEqual(vision["id"], "qwen3.8-flash-next-vision")
        self.assertEqual(vision["name"], "qwen3.8-flash-next-vision")
        self.assertEqual(vision["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        # a limit-only sync says nothing about the default model ...
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(result["small_model"], "llamacpp/qwen3.8-flash-next")

    def test_router_sync_limit_two_providers_on_one_port(self):
        # The real opencode.json has two providers on the same port (llamacpp and
        # llamacpp2 both serve :8000) and both hold the default alias, plus a
        # qwen4 provider on another port. A limit sync must create the missing
        # extras in BOTH providers on the port - not in a junk provider literally
        # named "llamacpp\nllamacpp2" - restate every alias's limit in both, and
        # leave the other-port provider untouched.
        port = self.port_a
        default_entry = {"id": "qwen3.8-flash-next", "name": "Qwen3.8 Flash Next",
                         "options": {"top_k": 40}, "limit": {"context": 111}}
        self.cfg.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": {
                "llamacpp": {"options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                             "models": {"qwen3.8-flash-next": default_entry}},
                "llamacpp2": {"options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                              "models": {"qwen3.8-flash-next": default_entry}},
                "qwen4": {"options": {"baseURL": f"http://127.0.0.1:{self.port_c}/v1"},
                          "models": {"qwen4-35b-a3b": {"id": "qwen4-35b-a3b",
                                                       "name": "Qwen4-35B-A3B",
                                                       "limit": {"context": 262144}}}},
            },
        }, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        out = self.run_router(port, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        providers = result["provider"]
        # no junk provider literally named "llamacpp\nllamacpp2": exactly the three
        self.assertEqual(set(providers), {"llamacpp", "llamacpp2", "qwen4"})
        for p in ("llamacpp", "llamacpp2"):
            models = providers[p]["models"]
            self.assertEqual(set(models), {"qwen3.8-flash-next", "deepseek-v4.1-flash",
                                           "qwen3.8-flash-next-vision"}, p)
            self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144, p)
            self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800, p)
            self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144, p)
            deep = models["deepseek-v4.1-flash"]
            self.assertEqual(deep["id"], "deepseek-v4.1-flash", p)
            self.assertEqual(deep["name"], "deepseek-v4.1-flash", p)
            self.assertEqual(deep["options"], {"top_k": 40}, p)   # copied from the default
            self.assertIn(f"opencode: added {p}/deepseek-v4.1-flash", out.stdout)
            self.assertIn(f"opencode: added {p}/qwen3.8-flash-next-vision", out.stdout)
        # the provider on the other port is untouched
        self.assertEqual(providers["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_limit_only_the_provider_with_the_default_gets_extras(self):
        # When only one of the two providers on the port holds the default alias,
        # the missing extras are created in that one alone; the other - on the same
        # port but without the default - is left exactly as it was.
        port = self.port_a
        self.cfg.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": {
                "llamacpp": {"options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                             "models": {"qwen3.8-flash-next": {
                                 "id": "qwen3.8-flash-next", "name": "Qwen3.8 Flash Next",
                                 "options": {"top_k": 40}, "limit": {"context": 111}}}},
                "llamacpp2": {"options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                              "models": {"some-unrelated-model": {"limit": {"context": 222}}}},
                "qwen4": {"options": {"baseURL": f"http://127.0.0.1:{self.port_c}/v1"},
                          "models": {"qwen4-35b-a3b": {"limit": {"context": 262144}}}},
            },
        }, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        out = self.run_router(port, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        providers = result["provider"]
        # llamacpp holds the default, so it got both extras
        self.assertEqual(set(providers["llamacpp"]["models"]),
                         {"qwen3.8-flash-next", "deepseek-v4.1-flash",
                          "qwen3.8-flash-next-vision"})
        self.assertIn("opencode: added llamacpp/deepseek-v4.1-flash", out.stdout)
        self.assertIn("opencode: added llamacpp/qwen3.8-flash-next-vision", out.stdout)
        # llamacpp2 does not hold the default: nothing created in it, no "added" line
        self.assertEqual(providers["llamacpp2"], before["provider"]["llamacpp2"])
        self.assertNotIn("opencode: added llamacpp2/", out.stdout)
        # the other-port provider is untouched too
        self.assertEqual(providers["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_limit_reports_the_inherited_output_limit(self):
        # The created entry copies the default's limit.output (32768 for Qwen3.8),
        # which the extra may not want, so the message must say what it inherited.
        cfg = json.loads(self.cfg.read_text())
        default = cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        default["limit"]["output"] = 32768
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next-vision"]
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(
            "opencode: added llamacpp/qwen3.8-flash-next-vision "
            "(copy of llamacpp/qwen3.8-flash-next: limit.output 32768 inherited; "
            "edit it if qwen3.8-flash-next-vision needs another)",
            out.stdout)
        models = json.loads(self.cfg.read_text())["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["output"], 32768)

    def write_real_shape(self):
        # The real ~/.config/opencode/opencode.json shape: llamacpp and llamacpp2
        # both serve port_a, llamacpp2 deliberately carries no vision alias, and
        # a qwen4 provider on port_c holds qwen4-35b-a3b.
        self.cfg.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": {
                "llamacpp": {"options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                             "models": {
                                 "qwen3.8-flash-next": {"limit": {"context": 111}},
                                 "qwen3.8-flash-next-vision": {"limit": {"context": 111}},
                                 "deepseek-v4.1-flash": {"limit": {"context": 111}}}},
                "llamacpp2": {"options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                              "models": {
                                  "qwen3.8-flash-next": {"limit": {"context": 111}},
                                  "deepseek-v4.1-flash": {"limit": {"context": 222}}}},
                "qwen4": {"options": {"baseURL": f"http://127.0.0.1:{self.port_c}/v1"},
                          "models": {"qwen4-35b-a3b": {"limit": {"context": 262144}}}},
            },
        }, indent=2) + "\n")

    def test_router_sync_limit_real_shape_invents_no_aliases(self):
        # The real config: llamacpp2 deliberately has no qwen3.8-flash-next-vision.
        # A limit sync creates an extra only when no provider on the port has it,
        # so it must not invent that alias in llamacpp2 - it only restates the
        # limits of the aliases that exist, in every provider that has them.
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(set(result["provider"]), set(before["provider"]))
        for p, prov in before["provider"].items():
            self.assertEqual(set(result["provider"][p]["models"]), set(prov["models"]), p)
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        models2 = result["provider"]["llamacpp2"]["models"]
        self.assertEqual(models2["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models2["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertNotIn("qwen3.8-flash-next-vision", models2)
        self.assertNotIn("llamacpp2/qwen3.8-flash-next-vision", out.stdout)
        # the qwen4 provider on the other port is untouched
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_limit_real_shape_with_qwen4(self):
        # ROUTER_QWEN4_35B=1: qwen4-35b-a3b is the limit sync's default alias, and
        # no provider on the port knows it yet (the qwen4 provider sits on
        # another port): the sync creates it in both providers on the port that
        # hold the template - llamacpp and llamacpp2 - copied from each one's
        # qwen3.8-flash-next entry, with an output limit of 65536 (it thinks
        # long at xhigh), restates every limit, and touches no default model.
        # The qwen4 provider on the other port stays byte-identical.
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-real"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        for p in ("llamacpp", "llamacpp2"):
            self.assertIn(f"opencode: added {p}/qwen4-35b-a3b "
                          f"(copy of {p}/qwen3.8-flash-next: limit.output 65536 set - "
                          f"it thinks long at xhigh)", out.stdout)
        result = json.loads(self.cfg.read_text())
        for p in ("llamacpp", "llamacpp2"):
            q4 = result["provider"][p]["models"]["qwen4-35b-a3b"]
            self.assertEqual(q4["id"], "qwen4-35b-a3b", p)
            self.assertEqual(q4["limit"]["context"], 262144, p)
            self.assertEqual(q4["limit"]["output"], 65536, p)
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        models2 = result["provider"]["llamacpp2"]["models"]
        self.assertEqual(models2["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models2["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # llamacpp2 deliberately carries no vision alias: no provider on the
        # port is missing it, so none is created
        self.assertNotIn("qwen3.8-flash-next-vision", models2)
        # a limit-only sync says nothing about the default model ...
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(result["small_model"], "llamacpp/qwen3.8-flash-next")
        # ... and nothing about the provider on the other port
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_full_real_shape_adds_nothing(self):
        # The router's own full sync on the real shape: llamacpp already holds
        # every alias the router serves, so nothing is created anywhere and only
        # the limits and the default model move.
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(set(result["provider"]), set(before["provider"]))
        for p, prov in before["provider"].items():
            self.assertEqual(set(result["provider"][p]["models"]), set(prov["models"]), p)
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # the other providers are untouched
        self.assertEqual(result["provider"]["llamacpp2"], before["provider"]["llamacpp2"])
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_full_does_not_create_an_alias_another_provider_has(self):
        # The full sync works on one provider, with the same rule: an extra is
        # created there only when no provider on the port has it. Syncing
        # llamacpp2 - which deliberately has no vision alias - must not invent one
        # just because llamacpp on the same port has it.
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        out = self.run_router(self.port_a, OPENCODE_PROVIDER="llamacpp2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(set(result["provider"]), set(before["provider"]))
        for p, prov in before["provider"].items():
            self.assertEqual(set(result["provider"][p]["models"]), set(prov["models"]), p)
        self.assertNotIn("opencode: added", out.stdout)
        self.assertNotIn("llamacpp2/qwen3.8-flash-next-vision", out.stdout)
        self.assertEqual(result["model"], "llamacpp2/qwen3.8-flash-next")
        models2 = result["provider"]["llamacpp2"]["models"]
        self.assertEqual(models2["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models2["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # llamacpp is not the sync target: untouched
        self.assertEqual(result["provider"]["llamacpp"], before["provider"]["llamacpp"])

    def test_router_sync_full_real_shape_with_qwen4(self):
        # ROUTER_QWEN4_35B=1 full sync on the real shape: the Qwen4 entry is
        # opencode's default alias, and no provider on the port knows it yet
        # (the qwen4 provider sits on another port): the sync creates
        # qwen4-35b-a3b in both providers on the port that hold the template,
        # gives the new entry an output limit of 65536 (it thinks long at
        # xhigh), and makes it opencode's default. llamacpp2 still carries no
        # vision alias; the qwen4 provider on the other port stays
        # byte-identical.
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-full"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: default model -> llamacpp/qwen4-35b-a3b (ctx 262144)",
                      out.stdout)
        for p in ("llamacpp", "llamacpp2"):
            self.assertIn(f"opencode: added {p}/qwen4-35b-a3b "
                          f"(copy of {p}/qwen3.8-flash-next: limit.output 65536 set - "
                          f"it thinks long at xhigh)", out.stdout)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(result["small_model"], "llamacpp/qwen4-35b-a3b")
        for p in ("llamacpp", "llamacpp2"):
            q4 = result["provider"][p]["models"]["qwen4-35b-a3b"]
            self.assertEqual(q4["id"], "qwen4-35b-a3b", p)
            self.assertEqual(q4["limit"]["context"], 262144, p)
            self.assertEqual(q4["limit"]["output"], 65536, p)
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # llamacpp2 gets the new default only: the full sync restates limits
        # in the provider it syncs alone
        models2 = result["provider"]["llamacpp2"]["models"]
        self.assertEqual(models2["qwen3.8-flash-next"]["limit"]["context"], 111)
        self.assertEqual(models2["deepseek-v4.1-flash"]["limit"]["context"], 222)
        self.assertNotIn("qwen3.8-flash-next-vision", models2)
        # the provider on the other port is untouched
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_full_real_shape_qwen4_present_creates_nothing(self):
        # An alias one provider on the port already has is never created
        # anywhere else: llamacpp2 gets no copy just because llamacpp has
        # qwen4-35b-a3b. Both syncs only restate limits, and the full sync
        # points the default model at the entry that exists.
        self.write_real_shape()
        cfg = json.loads(self.cfg.read_text())
        cfg["provider"]["llamacpp"]["models"]["qwen4-35b-a3b"] = {"limit": {"context": 111}}
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-present"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("opencode: added", out.stdout)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(result["small_model"], "llamacpp/qwen4-35b-a3b")
        models = result["provider"]["llamacpp"]["models"]
        # the entry that exists only moves its context: no output limit is set
        self.assertEqual(models["qwen4-35b-a3b"]["limit"]["context"], 262144)
        self.assertNotIn("output", models["qwen4-35b-a3b"]["limit"])
        # llamacpp2 gets no copy: one provider on the port already has it
        self.assertNotIn("qwen4-35b-a3b", result["provider"]["llamacpp2"]["models"])
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("opencode: added", out.stdout)
        result = json.loads(self.cfg.read_text())
        self.assertNotIn("qwen4-35b-a3b", result["provider"]["llamacpp2"]["models"])
        # the provider on the other port is untouched
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_real_shape_qwen4_off_syncs_as_today(self):
        # ROUTER_QWEN4_35B=0 is off even on an engine that runs Qwen4: the sync is
        # exactly what it was before the Qwen4 entry - qwen3.8-flash-next stays
        # the default, nothing is created, and there is no "left out" line
        # either (=0 is silent, unlike auto).
        self.write_real_shape()
        before = json.loads(self.cfg.read_text())
        # An engine that runs Qwen4 (--max-running) and the pack file: =0 still
        # refuses to add the entry, silently.
        q4_dir = self.tmp / "basalt-router-qwen4-off"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("opencode: added", out.stdout)
        self.assertNotIn("left out", out.stdout + out.stderr)
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(result["small_model"], "llamacpp/qwen3.8-flash-next")
        models = result["provider"]["llamacpp"]["models"]
        self.assertNotIn("qwen4-35b-a3b", models)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        # the other providers are untouched
        self.assertEqual(result["provider"]["llamacpp2"], before["provider"]["llamacpp2"])
        self.assertEqual(result["provider"]["qwen4"], before["provider"]["qwen4"])

    def test_router_sync_limit_qwen4_without_template_writes_nothing(self):
        # The template is missing from every provider on the port: a real
        # error. The limit sync names it and writes nothing.
        self.write_real_shape()
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        del cfg["provider"]["llamacpp2"]["models"]["qwen3.8-flash-next"]
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = self.cfg.read_bytes()
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-notpl-limit"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"opencode: no provider on port {self.port_a} has the template "
                      f"'qwen3.8-flash-next'; context limit not updated.", out.stdout)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_full_qwen4_without_template_writes_nothing(self):
        # The same shape, full sync: the default cannot be created without a
        # template on the port - a real error on stderr, nothing written.
        self.write_real_shape()
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        del cfg["provider"]["llamacpp2"]["models"]["qwen3.8-flash-next"]
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = self.cfg.read_bytes()
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-notpl-full"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"opencode: no provider on port {self.port_a} has the template "
                      f"'qwen3.8-flash-next'; default model not updated.", out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_full_qwen4_target_without_template_writes_nothing(self):
        # The sync target lacks the template while a sibling provider on the
        # port has it: the default cannot be created in the target, so the sync
        # writes nothing and says what is missing there.
        self.write_real_shape()
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next"]
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n")
        before = self.cfg.read_bytes()
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-notpl-target"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: no 'qwen3.8-flash-next' entry in llamacpp to copy "
                      "from; default model not updated.", out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_full_then_limit_equals_limit_alone(self):
        # The two syncs must not disagree about which providers get a new alias:
        # a full sync followed by the limit sync every restart uses has to end at
        # the same entries as the limit sync alone. Only opencode's default model
        # may differ - the full sync points it at the Qwen4 entry, the limit sync
        # never touches the default model.
        self.write_real_shape()
        q4_dir = self.tmp / "basalt-router-qwen4-both"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        after_both = json.loads(self.cfg.read_text())
        self.write_real_shape()
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit",
                              BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        limit_alone = json.loads(self.cfg.read_text())
        self.assertEqual(set(after_both["provider"]), set(limit_alone["provider"]))
        for p, prov in limit_alone["provider"].items():
            self.assertEqual(set(after_both["provider"][p]["models"]),
                             set(prov["models"]), p)
            self.assertEqual(after_both["provider"][p], prov, p)
        self.assertEqual(after_both["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(after_both["small_model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(limit_alone["model"], "llamacpp/qwen3.8-flash-next")
        self.assertEqual(limit_alone["small_model"], "llamacpp/qwen3.8-flash-next")

    def test_router_sync_off_skips(self):
        before = self.cfg.read_bytes()
        out = self.run_router(self.port_a, OPENCODE_SYNC="0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Profile: router", out.stdout)
        self.assertNotIn("opencode:", out.stdout + out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_other_port_untouched(self):
        # A router on a port no provider points at: the same guard as every other
        # profile, and nothing written.
        before = self.cfg.read_bytes()
        port = free_port()
        out = self.run_router(port)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"points at http://127.0.0.1:{self.port_a}/v1, not port {port}",
                      out.stdout)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_missing_alias_untouched(self):
        # Every alias must have an entry before anything is written. llamacpp2
        # (port_b) knows only deepseek-v4.1-flash, so now the default alias
        # itself has no entry; OPENCODE_PROVIDER names the provider being synced.
        before = self.cfg.read_bytes()
        out = self.run_router(self.port_b, OPENCODE_PROVIDER="llamacpp2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Profile: router", out.stdout)
        self.assertIn("opencode: no 'llamacpp2/qwen3.8-flash-next' entry in", out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_creates_a_missing_last_extra_alias(self):
        # An extra the provider lacks is no longer a reason to skip the sync: with
        # qwen3.8-flash-next-vision dropped, the full sync creates it from the
        # default alias's entry (its own id, name and context) and syncs the rest.
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next-vision"]
        self.cfg.write_text(json.dumps(cfg))
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: added llamacpp/qwen3.8-flash-next-vision", out.stdout)
        result = json.loads(self.cfg.read_text())
        models = result["provider"]["llamacpp"]["models"]
        vision = models["qwen3.8-flash-next-vision"]
        self.assertEqual(vision["id"], "qwen3.8-flash-next-vision")
        self.assertEqual(vision["name"], "qwen3.8-flash-next-vision")
        self.assertEqual(vision["limit"]["context"], 262144)
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")

    def test_router_sync_creates_a_missing_first_extra_alias(self):
        # Same for the first extra: dropping deepseek-v4.1-flash makes the full
        # sync create it from the default alias's entry, not skip the sync.
        cfg = json.loads(self.cfg.read_text())
        del cfg["provider"]["llamacpp"]["models"]["deepseek-v4.1-flash"]
        self.cfg.write_text(json.dumps(cfg))
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: added llamacpp/deepseek-v4.1-flash", out.stdout)
        result = json.loads(self.cfg.read_text())
        models = result["provider"]["llamacpp"]["models"]
        ds = models["deepseek-v4.1-flash"]
        self.assertEqual(ds["id"], "deepseek-v4.1-flash")
        self.assertEqual(ds["name"], "deepseek-v4.1-flash")
        self.assertEqual(ds["limit"]["context"], 716800)
        self.assertEqual(models["qwen3.8-flash-next-vision"]["limit"]["context"], 262144)
        self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144)
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")

    def write_one_port_shape(self, broken=None, path=None):
        # The real opencode.json shape with every provider on ONE port: the real
        # config has llamacpp, llamacpp2 and qwen4 all serving :8000. broken=None
        # writes those three; "same" adds a fourth provider on that port whose
        # "models" is an array - a shape jq cannot index with a string - and
        # "other" puts that fourth provider on self.port_c instead. Returns the
        # path written to, so a test can sync two of them and compare.
        provider = {
            "llamacpp": {"options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                         "models": {
                             "qwen3.8-flash-next": {"limit": {"context": 111}},
                             "qwen3.8-flash-next-vision": {"limit": {"context": 111}},
                             "deepseek-v4.1-flash": {"limit": {"context": 111}}}},
            "llamacpp2": {"options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                          "models": {
                              "qwen3.8-flash-next": {"limit": {"context": 111}},
                              "deepseek-v4.1-flash": {"limit": {"context": 222}}}},
            "qwen4": {"options": {"baseURL": f"http://127.0.0.1:{self.port_a}/v1"},
                      "models": {"qwen4-35b-a3b": {"limit": {"context": 262144}}}},
        }
        if broken is not None:
            port = self.port_a if broken == "same" else self.port_c
            provider["broken"] = {"options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                                  "models": []}
        target = self.cfg if path is None else path
        target.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": provider,
        }, indent=2) + "\n")
        return target

    def run_sync_plain(self, port, path, **env):
        # The same run against the config with no "broken" provider in it: what the
        # sync reports and writes must not depend on that provider being there.
        out = self.run_router(port, OPENCODE_CONFIG_FILE=str(path), **env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return out

    def without_broken(self, result):
        # A parsed config with the "broken" provider taken out, to compare a sync
        # that saw it against one that did not.
        out = json.loads(json.dumps(result))
        del out["provider"]["broken"]
        return out

    def sync_report(self, out):
        # The sync's own report, in order. The rest of stdout is the daemon banner,
        # which names the process group it started and so differs between two runs
        # of one test; the report is what the two runs have to agree on.
        return [line for line in out.stdout.splitlines() if line.startswith("opencode:")]

    def test_router_sync_full_skips_a_provider_whose_models_is_not_an_object(self):
        # A fourth provider on the port whose "models" is an array. jq cannot index
        # an array with a string, so the sync's own lookups died on it: the ones
        # inside `if ! x="$(jq ...)"` stopped the whole sync with "cannot read", and
        # the write failed. The sync must write exactly what it writes without that
        # provider - same file, same report - and leave it as it was.
        self.write_one_port_shape("same")
        plain = self.write_one_port_shape(None, path=self.tmp / "opencode-plain.json")
        before = json.loads(self.cfg.read_text())
        out_plain = self.run_sync_plain(self.port_a, plain)
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(self.sync_report(out), out.stdout)
        self.assertEqual(self.sync_report(out), self.sync_report(out_plain))
        result = json.loads(self.cfg.read_text())
        self.assertEqual(self.without_broken(result), json.loads(plain.read_text()))
        self.assertEqual(result["provider"]["broken"], before["provider"]["broken"])
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")
        models = result["provider"]["llamacpp"]["models"]
        self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800)

    def test_router_sync_limit_skips_a_provider_whose_models_is_not_an_object(self):
        # The same, for the limit sync every restart uses. Its write walks every
        # provider on the port - not only the ones a lookup returned - so the broken
        # one is indexed there even when no lookup ever names it.
        self.write_one_port_shape("same")
        plain = self.write_one_port_shape(None, path=self.tmp / "opencode-plain.json")
        before = json.loads(self.cfg.read_text())
        out_plain = self.run_sync_plain(self.port_a, plain, OPENCODE_SYNC="limit")
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(self.sync_report(out), out.stdout)
        self.assertEqual(self.sync_report(out), self.sync_report(out_plain))
        result = json.loads(self.cfg.read_text())
        self.assertEqual(self.without_broken(result), json.loads(plain.read_text()))
        self.assertEqual(result["provider"]["broken"], before["provider"]["broken"])
        for p in ("llamacpp", "llamacpp2"):
            models = result["provider"][p]["models"]
            self.assertEqual(models["qwen3.8-flash-next"]["limit"]["context"], 262144, p)
            self.assertEqual(models["deepseek-v4.1-flash"]["limit"]["context"], 716800, p)
        self.assertEqual(result["model"], "llamacpp/qwen3.8-flash-next")

    def test_router_sync_limit_creates_an_alias_only_the_broken_provider_could_hold(self):
        # qwen3.8-flash-next-vision is on no provider of the port any more, and
        # "broken" - whose "models" is an array - is the only other provider on it,
        # so it is the only one that could "hold" it. The lookup of "which providers
        # on the port have this alias" used to die on broken and the sync stopped
        # with "cannot read" instead of creating the alias in the two providers that
        # hold the default.
        plain = self.tmp / "opencode-plain.json"
        for path, broken in ((self.cfg, "same"), (plain, None)):
            self.write_one_port_shape(broken, path=path)
            cfg = json.loads(path.read_text())
            # llamacpp carried the vision alias and llamacpp2 never did (the real
            # llamacpp2 deliberately has none): after this no provider on the port
            # holds it, and "broken" is the only one left to ask about.
            del cfg["provider"]["llamacpp"]["models"]["qwen3.8-flash-next-vision"]
            path.write_text(json.dumps(cfg, indent=2) + "\n")
        before = json.loads(self.cfg.read_text())
        out_plain = self.run_sync_plain(self.port_a, plain, OPENCODE_SYNC="limit")
        out = self.run_router(self.port_a, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("opencode: added llamacpp/qwen3.8-flash-next-vision", out.stdout)
        self.assertIn("opencode: added llamacpp2/qwen3.8-flash-next-vision", out.stdout)
        self.assertEqual(self.sync_report(out), self.sync_report(out_plain))
        result = json.loads(self.cfg.read_text())
        self.assertEqual(self.without_broken(result), json.loads(plain.read_text()))
        self.assertEqual(result["provider"]["broken"], before["provider"]["broken"])
        for p in ("llamacpp", "llamacpp2"):
            vision = result["provider"][p]["models"]["qwen3.8-flash-next-vision"]
            self.assertEqual(vision["id"], "qwen3.8-flash-next-vision", p)
            self.assertEqual(vision["limit"]["context"], 262144, p)

    def test_router_sync_other_port_provider_with_an_array_models_changes_nothing(self):
        # "broken" on a port the sync does not serve: the port-filtered lookups never
        # reach it, so it changes nothing - not the sync of port_a, and not the
        # provider itself. And a sync that DOES serve that port must not call a
        # readable file unreadable because of it: with no well-formed provider left
        # on the port the honest answer is "no provider on port N has ...".
        self.write_one_port_shape("other")
        plain = self.write_one_port_shape(None, path=self.tmp / "opencode-plain.json")
        before = json.loads(self.cfg.read_text())
        out_plain = self.run_sync_plain(self.port_a, plain)
        out = self.run_router(self.port_a)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(self.sync_report(out), self.sync_report(out_plain))
        result = json.loads(self.cfg.read_text())
        self.assertEqual(result["provider"]["broken"], before["provider"]["broken"])
        self.assertEqual(self.without_broken(result), json.loads(plain.read_text()))
        self.cfg.write_text(json.dumps({
            "model": "llamacpp/qwen3.8-flash-next",
            "small_model": "llamacpp/qwen3.8-flash-next",
            "provider": {"broken": {"options": {
                "baseURL": f"http://127.0.0.1:{self.port_c}/v1"}, "models": []}},
        }, indent=2) + "\n")
        before = self.cfg.read_bytes()
        out = self.run_router(self.port_c, OPENCODE_SYNC="limit")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"opencode: no provider on port {self.port_c} has "
                      f"'qwen3.8-flash-next'; context limit not updated.", out.stdout)
        self.assertNotIn("cannot read", out.stdout + out.stderr)
        self.assertEqual(self.cfg.read_bytes(), before)

    def test_router_sync_full_creates_the_qwen4_default_with_a_broken_provider(self):
        # The Qwen4 default sync on the same shape: qwen4-35b-a3b is the default
        # alias and no provider on the port has it, so the full sync creates it in
        # every provider that holds the template, copied from that provider's own
        # qwen3.8-flash-next entry with output 65536. "broken" - whose "models" is
        # an array - sits on the port and must not stop it: the template lookup has
        # to walk the whole port and used to die on it, reporting "cannot read" and
        # writing nothing. Same report and same file as the run without it.
        plain = self.tmp / "opencode-plain.json"
        for path, broken in ((self.cfg, "same"), (plain, None)):
            self.write_one_port_shape(broken, path=path)
            cfg = json.loads(path.read_text())
            # no provider on the port knows qwen4-35b-a3b yet
            del cfg["provider"]["qwen4"]["models"]["qwen4-35b-a3b"]
            path.write_text(json.dumps(cfg, indent=2) + "\n")
        # An engine that runs Qwen4 (--max-running), so ROUTER_QWEN4_35B=1 is not
        # refused, and the pack file =1 insists on.
        q4_dir = self.tmp / "basalt-router-qwen4-broken"
        (q4_dir / "bin").mkdir(parents=True)
        basalt = q4_dir / "bin" / "basalt"
        basalt.write_text('#!/bin/sh\ncase "$1" in\n'
                          '  --list-flags) printf "%s\\n" --gpu --parallel --max-running ;;\n'
                          f"  *) echo {MARKER} ;;\nesac\n")
        basalt.chmod(0o755)
        self.write_qwen4_pack()
        before = json.loads(self.cfg.read_text())
        out_plain = self.run_sync_plain(self.port_a, plain, BASALT_ROUTER_DIR=str(q4_dir),
                                        ROUTER_QWEN4_35B="1")
        out = self.run_router(self.port_a, BASALT_ROUTER_DIR=str(q4_dir), ROUTER_QWEN4_35B="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(self.sync_report(out), out.stdout + out.stderr)
        self.assertEqual(self.sync_report(out), self.sync_report(out_plain))
        result = json.loads(self.cfg.read_text())
        self.assertEqual(self.without_broken(result), json.loads(plain.read_text()))
        self.assertEqual(result["provider"]["broken"], before["provider"]["broken"])
        self.assertEqual(result["model"], "llamacpp/qwen4-35b-a3b")
        self.assertEqual(result["small_model"], "llamacpp/qwen4-35b-a3b")
        for p in ("llamacpp", "llamacpp2"):
            self.assertIn(f"opencode: added {p}/qwen4-35b-a3b "
                          f"(copy of {p}/qwen3.8-flash-next: limit.output 65536 set - "
                          f"it thinks long at xhigh)", out.stdout)
            q4 = result["provider"][p]["models"]["qwen4-35b-a3b"]
            self.assertEqual(q4["id"], "qwen4-35b-a3b", p)
            self.assertEqual(q4["limit"]["context"], 262144, p)
            self.assertEqual(q4["limit"]["output"], 65536, p)

    def test_router_qwen_vision_pack_link(self):
        # Basalt refuses one pack file under two entries, so the Qwen vision entry
        # reads it through a symlink next to its conversation cache. It is created
        # on a real start, never under DRY_RUN, and never past a missing pack.
        pack = (self.tmp / "models/qwen3.8-unsloth-v3.1/basalt/Qwen3.8-FN-UD-Q4_K_XL.basalt")
        link = (self.tmp / "home/.cache/basalt/qwen-vision/Qwen3.8-FN-UD-Q4_K_XL.vision.basalt")
        cache_root = link.parent
        # no pack yet: nothing is linked, and the start is not blamed for it
        out = self.run_router(free_port(), OPENCODE_SYNC="0", DRY_RUN="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(str(link), out.stdout)
        self.assertFalse(cache_root.exists())
        out = self.run_router(free_port(), OPENCODE_SYNC="0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertFalse(cache_root.exists(), "a dangling link would only hide Basalt's error")
        pack.parent.mkdir(parents=True)
        pack.write_text("pack\n")
        out = self.run_router(free_port(), OPENCODE_SYNC="0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(link.is_symlink(), f"{link} is not a symlink")
        self.assertEqual(Path(os.readlink(link)), pack)


class LlmServeLoadTest(unittest.TestCase):
    """`llm-serve load <model>` posts that model to the router's /v1/load."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-serve-load-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = self.tmp / "stub"
        self.stub.mkdir()
        self.logs = self.tmp / "logs"
        self.curl_args = self.tmp / "curl-args"

    def env(self, port, **extra):
        base = {
            "PATH": f"{self.stub}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
            "LOG_DIR": str(self.logs),
            "PORT": str(port),
        }
        base.update(extra)
        return base

    def run_load(self, port, *args, **env):
        return subprocess.run([str(SCRIPT), "load", *args], capture_output=True,
                              text=True, timeout=30, env=self.env(port, **env))

    def test_load_without_model_prints_usage(self):
        # Also proves "load" is a subcommand, not a profile name.
        out = self.run_load(free_port())
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertEqual(out.stdout, "")
        self.assertIn("Usage: llm-serve load <model>", out.stderr)
        self.assertNotIn("Unknown profile", out.stderr)
        self.assertFalse(self.logs.exists())

    def test_load_dry_run_prints_the_request(self):
        port = free_port()
        out = self.run_load(port, "qwen3.8-flash-next", DRY_RUN="1")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(f"curl -sS --fail-with-body -m 10 -X POST http://127.0.0.1:{port}/v1/load",
                      out.stdout)
        self.assertTrue(out.stdout.endswith("\n"))
        self.assertFalse(self.logs.exists())

    def test_load_dry_run_line_can_be_pasted_back(self):
        # The printed line is shell-quoted, so pasting it into a shell hands curl
        # the JSON body as one argument instead of four.
        curl = self.stub / "curl"
        curl.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CURL_ARGS"\n')
        curl.chmod(0o755)
        port = free_port()
        out = self.run_load(port, "qwen3.8-flash-next", DRY_RUN="1", CURL_ARGS=str(self.curl_args))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertFalse(self.curl_args.exists(), "DRY_RUN must only print")
        pasted = subprocess.run(["bash", "-c", out.stdout], capture_output=True, text=True,
                                timeout=30, env=self.env(port, CURL_ARGS=str(self.curl_args)))
        self.assertEqual(pasted.returncode, 0, pasted.stdout + pasted.stderr)
        self.assertIn('{"model": "qwen3.8-flash-next"}', self.curl_args.read_text().splitlines())

    def test_load_refuses_a_port_that_is_not_one(self):
        # PORT goes into the URL, so it is checked before the command is built.
        curl = self.stub / "curl"
        curl.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CURL_ARGS"\n')
        curl.chmod(0o755)
        for bad, why in (("x", "PORT must be a number"), ("99999", "PORT must be between 1 and 65535")):
            out = self.run_load(bad, "qwen3.8-flash-next", DRY_RUN="1", CURL_ARGS=str(self.curl_args))
            self.assertEqual(out.returncode, 1, f"PORT={bad}: {out.stdout}{out.stderr}")
            self.assertIn(f"load: {why}", out.stderr)
            self.assertEqual(out.stdout, "")
            self.assertFalse(self.curl_args.exists())

    def test_load_posts_to_the_router_and_prints_the_reply(self):
        # A stub curl records the argv and answers, so nothing is contacted.
        curl = self.stub / "curl"
        curl.write_text(
            '#!/bin/sh\n'
            'printf \'%s\\n\' "$@" > "$CURL_ARGS"\n'
            'echo \'{"model":"qwen3.8-flash-next","loaded":true}\'\n'
        )
        curl.chmod(0o755)
        port = free_port()
        out = self.run_load(port, "qwen3.8-flash-next", CURL_ARGS=str(self.curl_args))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn('"loaded":true', out.stdout)
        argv = self.curl_args.read_text().splitlines()
        self.assertIn("-X", argv)
        self.assertIn("POST", argv)
        self.assertIn("--fail-with-body", argv)   # an HTTP error must not exit 0
        self.assertIn(f"http://127.0.0.1:{port}/v1/load", argv)
        self.assertIn('{"model": "qwen3.8-flash-next"}', argv)
        self.assertEqual(argv[argv.index("-m") + 1], "10")   # a hung router cannot block us

    def test_load_exits_with_the_failed_request(self):
        # A router that is not running must not look like a swap that happened:
        # curl's failure is llm-serve's exit status, and its error still shows.
        curl = self.stub / "curl"
        curl.write_text('#!/bin/sh\n'
                        'echo "curl: (7) Failed to connect to 127.0.0.1 port 8000" >&2\n'
                        'exit 7\n')
        curl.chmod(0o755)
        out = self.run_load(free_port(), "qwen3.8-flash-next")
        self.assertNotEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Failed to connect", out.stderr)
        self.assertEqual(out.stdout, "")

    def test_load_http_error_exits_non_zero_and_shows_the_body(self):
        # --fail-with-body: a 404 (unknown model) or 503 (not ready) is curl exit 22
        # with the server's body on stdout. Without the flag curl exits 0 here and
        # llm-serve would report a swap that never happened.
        curl = self.stub / "curl"
        curl.write_text('#!/bin/sh\n'
                        'echo \'{"error":"model not found"}\'\n'
                        'exit 22\n')
        curl.chmod(0o755)
        out = self.run_load(free_port(), "qwen3.8-flash-next")
        self.assertEqual(out.returncode, 22, out.stdout + out.stderr)
        self.assertIn('"model not found"', out.stdout)

    def test_load_refuses_a_name_that_is_not_an_alias(self):
        # The model goes into a JSON body: a quote or a space would break it.
        for bad in ('qwen"', "two words", "-m", ".."):
            out = self.run_load(free_port(), bad, DRY_RUN="1")
            self.assertEqual(out.returncode, 1, f"{bad!r}: {out.stdout}{out.stderr}")
            self.assertIn("must be a model alias", out.stderr)
            self.assertNotIn("curl", out.stdout)
        self.assertFalse(self.logs.exists())


if __name__ == "__main__":
    unittest.main()
