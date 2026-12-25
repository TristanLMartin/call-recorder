"""The command-line scripts, with fake pactl/ffmpeg/ffprobe on PATH (no audio hardware needed)."""
import json
import os
import shutil
import signal
import subprocess
import time
import unittest
from pathlib import Path

from helpers import MACOS, ROOT, THEM_DEVICE, IsolatedTest, command_line, make_fake_tools, process_state


class CliTest(IsolatedTest):
    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin"
        make_fake_tools(bindir)
        os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
        os.environ["NO_COLOR"] = "1"
        self.rundir = self.tmp / "run" / "call-recorder"
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.communicate()
        ffpid = self.rundir / "ffmpeg.pid"
        if ffpid.exists():  # only our own test's fake ffmpeg (checked by its command line)
            try:
                pid = int(ffpid.read_text().split()[0])
                cmd = command_line(pid)
                if b"record-call (mic)" in cmd and str(self.tmp).encode() in cmd:
                    os.kill(pid, signal.SIGKILL)
            except (OSError, ValueError):
                pass
        super().tearDown()

    def run_tool(self, *args, check=True, timeout=30, cwd=None):
        r = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, cwd=cwd)
        if check:
            self.assertEqual(r.returncode, 0, f"{args}\n{r.stdout}\n{r.stderr}")
        return r

    def start(self, *args, cwd=None):
        p = subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, stdin=subprocess.DEVNULL, cwd=cwd)
        self.procs.append(p)
        return p

    def wait_for(self, cond, timeout=10):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.1)
        return False

    def recording_started(self):
        # ffmpeg.pid is written once ffmpeg runs; give it a moment to be confirmed.
        if (self.rundir / "recorder.folder").exists() and (self.rundir / "ffmpeg.pid").exists():
            time.sleep(1.0)
            return True
        return False

    def test_help(self):
        out = self.run_tool(ROOT / "call").stdout
        self.assertIn("call record NAME", out)
        self.assertIn("call record", self.run_tool(ROOT / "call", "record", "--help").stdout)

    def test_view_and_list(self):
        self.make_recording("acme", with_="Alex Example")
        out = self.run_tool(ROOT / "call", "view", "--plain", "acme").stdout
        self.assertIn("Alex Example", out)
        self.assertIn("2000-01-01 12:00", out)
        self.assertIn("When do the widgets ship?", out)
        out = self.run_tool(ROOT / "call", "list").stdout
        self.assertIn("acme/2000-01-01_1200", out)

    def test_view_strips_terminal_escapes(self):
        self.make_recording("acme", with_="Evil\x1b]52;c;aGk=\x07")
        for args in (("view", "--plain", "acme"), ("list",)):
            self.assertNotIn("\x1b", self.run_tool(ROOT / "call", *args).stdout)

    def test_view_rejects_outside_path(self):
        r = self.run_tool(ROOT / "call", "view", "--plain", "../../etc", check=False)
        self.assertNotEqual(r.returncode, 0)

    def test_check(self):
        out = self.run_tool(ROOT / "record-call", "--check").stdout
        self.assertIn("mic   peak   -20.0 dB   OK", out)
        self.assertIn(THEM_DEVICE, out)

    def test_unknown_source(self):
        r = self.run_tool(ROOT / "record-call", "--check", "--mic", "nope", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not found", r.stderr)

    def test_no_python_modules_from_the_current_folder(self):
        evil = self.tmp / "evil"
        evil.mkdir()
        for mod in ("json", "datetime", "re"):
            (evil / f"{mod}.py").write_text(f"open({str(self.tmp / 'pwned')!r}, 'w').write('x')\n")
        self.make_recording("acme")
        self.run_tool(ROOT / "call", cwd=evil)
        self.run_tool(ROOT / "call", "list", cwd=evil)
        rec = self.start(ROOT / "call", "record", "--no-transcribe", "acme", cwd=evil)
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        self.run_tool(ROOT / "call", "stop", cwd=evil)
        rec.communicate(timeout=30)
        self.assertFalse((self.tmp / "pwned").exists())

    def test_record_and_stop(self):
        os.environ["CALL_RECORDER_NOTIFY"] = "1"
        rec = self.start(ROOT / "record-call", "--with", "Alex Example", "--", "--Acme Corp")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        self.assertIn("acme-corp/", self.run_tool(ROOT / "call").stdout)
        out = self.run_tool(ROOT / "call", "stop").stdout
        self.assertIn("Stopped.", out)
        stdout, stderr = rec.communicate(timeout=30)
        self.assertEqual(rec.returncode, 0, stdout + stderr)
        self.assertIn("agreed to be recorded", stdout)
        (folder,) = self.calls.glob("*/*")
        self.assertEqual(folder.parent.name, "acme-corp")  # cleaned label, not an option
        for f in ("mic.flac", "them.flac", "mix.m4a", "meta.json"):
            self.assertTrue((folder / f).exists(), f)
            self.assertEqual((folder / f).stat().st_mode & 0o077, 0, f"{f} is readable by others")
        meta = json.loads((folder / "meta.json").read_text())
        self.assertEqual(meta["with"], "Alex Example")
        self.assertEqual(meta["mic_source"], "test_mic")
        self.assertFalse((self.rundir / "recorder.pid").exists())
        self.assertIn("Recording started", (self.tmp / "notify.log").read_text())

    def test_with_name_is_not_on_the_command_line(self):
        rec = self.start(ROOT / "call", "record", "--no-transcribe", "--with", "Alex Example", "acme")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        pid = int((self.rundir / "recorder.pid").read_text().split()[0])
        self.assertNotIn(b"Alex", command_line(pid))
        self.run_tool(ROOT / "call", "stop")
        rec.communicate(timeout=30)
        meta = json.loads(next(self.calls.glob("acme/*/meta.json")).read_text())
        self.assertEqual(meta["with"], "Alex Example")

    def test_with_name_never_reaches_a_command_line(self):
        # Log the arguments of every python3 the scripts start, then run the real python3.
        real = shutil.which("python3")
        logger = self.tmp / "bin" / "python3"
        logger.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{self.tmp}/python-argv.log"\nexec "{real}" "$@"\n')
        logger.chmod(0o755)
        os.environ["CALL_RECORDER_WITH_NAME"] = "Alex Example"
        rec = self.start(ROOT / "record-call", "--", "acme")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        self.run_tool(ROOT / "call", "stop")
        rec.communicate(timeout=30)
        self.assertNotIn("Alex", (self.tmp / "python-argv.log").read_text())
        meta = json.loads(next(self.calls.glob("acme/*/meta.json")).read_text())
        self.assertEqual(meta["with"], "Alex Example")

    def test_symlinked_label_is_refused(self):
        self.calls.mkdir(mode=0o700)
        (self.tmp / "elsewhere").mkdir()
        (self.calls / "acme").symlink_to(self.tmp / "elsewhere")
        r = self.run_tool(ROOT / "record-call", "--", "acme", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("symlink", r.stderr)
        self.assertEqual(list((self.tmp / "elsewhere").iterdir()), [])

    def test_planted_symlinks_are_replaced_not_written_through(self):
        rec = self.start(ROOT / "record-call", "--", "acme")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        folder = next(self.calls.glob("acme/*"))
        victims = {}
        for name in ("mix.m4a", "verify-mic.log", "ffmpeg.log.tmp"):
            victim = self.tmp / f"victim-{name}"
            victim.write_text("keep me")
            (folder / name).symlink_to(victim)
            victims[name] = victim
        self.run_tool(ROOT / "call", "stop")
        rec.communicate(timeout=30)
        for name, victim in victims.items():
            self.assertEqual(victim.read_text(), "keep me", name)
        self.assertFalse((folder / "mix.m4a").is_symlink())

    def test_ctrl_z_does_not_stop_the_recorder(self):
        rec = self.start(ROOT / "record-call", "--", "acme")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        rec.send_signal(signal.SIGTSTP)  # what Ctrl+Z sends
        time.sleep(0.5)
        self.assertNotEqual(process_state(rec.pid), "T", "the recorder was suspended")
        self.assertIn("Stopped.", self.run_tool(ROOT / "call", "stop").stdout)
        rec.communicate(timeout=30)
        self.assertEqual(rec.returncode, 0)

    def test_label_stop_is_a_recording(self):
        rec = self.start(ROOT / "call", "record", "--no-transcribe", "stop")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        self.run_tool(ROOT / "call", "stop")
        rec.communicate(timeout=30)
        self.assertEqual([p.parent.name for p in self.calls.glob("*/*")], ["stop"])

    def test_only_one_recording_at_a_time(self):
        self.start(ROOT / "record-call", "--", "first")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        r = self.run_tool(ROOT / "record-call", "--", "second", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already running", r.stderr)
        self.run_tool(ROOT / "call", "stop")

    def test_two_starts_in_the_same_minute_get_their_own_folders(self):
        for _ in range(2):
            rec = self.start(ROOT / "record-call", "--", "same")
            self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
            self.run_tool(ROOT / "call", "stop")
            rec.communicate(timeout=30)
        self.assertEqual(len(list(self.calls.glob("same/*"))), 2)

    def test_time_limit(self):
        os.environ["CALL_RECORDER_MAX_HOURS"] = "0.05"  # 180 s, which the fake ffmpeg runs in 1.8 s
        rec = self.start(ROOT / "record-call", "--", "short")
        stdout, stderr = rec.communicate(timeout=30)
        self.assertEqual(rec.returncode, 0, stdout + stderr)
        self.assertIn("stopped on its own", stderr)
        self.assertTrue(list(self.calls.glob("short/*/mic.flac")))

    def test_stop_reaches_ffmpeg_when_the_recorder_was_killed(self):
        rec = self.start(ROOT / "record-call", "--", "orphan")
        self.assertTrue(self.wait_for(self.recording_started), "recording did not start")
        ffpid = int((self.rundir / "ffmpeg.pid").read_text().split()[0])
        rec.send_signal(signal.SIGKILL)
        rec.wait()
        self.run_tool(ROOT / "call", "stop", check=False)

        def gone():
            try:
                os.kill(ffpid, 0)
            except ProcessLookupError:
                return True
            return process_state(ffpid) in ("Z", "")
        self.assertTrue(self.wait_for(gone), "ffmpeg kept recording after its recorder died")

    @unittest.skipUnless(MACOS, "macOS only")
    def test_missing_permission_is_an_error_and_leaves_nothing(self):
        os.environ["CALL_RECORDER_TEST_CAPTURE"] = "denied"
        for args in (("--", "acme"), ("--check",)):
            r = self.run_tool(ROOT / "record-call", *args, check=False)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("has not given permission", r.stderr)
            self.assertNotIn("RECORDING", r.stdout)
        self.assertEqual(list(self.calls.glob("*")), [])
        self.assertFalse((self.rundir / "recorder.pid").exists())

    @unittest.skipUnless(MACOS, "macOS only")
    def test_not_reported_as_recording_before_audio_arrives(self):
        os.environ["CALL_RECORDER_TEST_CAPTURE"] = "never-ready"
        rec = self.start(ROOT / "record-call", "--", "acme")
        self.assertTrue(self.wait_for(self.recording_started), "ffmpeg did not start")
        self.assertFalse((self.rundir / "recorder.started").exists())
        self.run_tool(ROOT / "call", "stop")
        stdout, stderr = rec.communicate(timeout=30)
        self.assertNotEqual(rec.returncode, 0)
        self.assertNotIn("RECORDING", stdout)
        self.assertIn("nothing recorded", stderr)
        self.assertEqual(list(self.calls.glob("*")), [])

    @unittest.skipUnless(MACOS, "macOS only")
    def test_them_source_is_refused_on_macos(self):
        r = self.run_tool(ROOT / "record-call", "--check", "--them", "x", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("can't be used on macOS", r.stderr)

    @unittest.skipUnless(MACOS, "macOS only")
    def test_scripts_run_with_the_bash_and_path_of_macos(self):
        env = {**os.environ, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}
        for args in ((), ("list",), ("record", "--help")):
            r = subprocess.run(["/bin/bash", str(ROOT / "call"), *args], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual((r.returncode, r.stderr), (0, ""), args)

    def test_stop_does_not_kill_other_processes(self):
        victims = [subprocess.Popen(["sleep", "30"]),
                   subprocess.Popen(["python3", "-c", "import time; time.sleep(30)", "/x/record-call"])]
        try:
            self.rundir.mkdir(mode=0o700, exist_ok=True)
            for v in victims:
                (self.rundir / "recorder.pid").write_text(f"{v.pid}\n")
                (self.rundir / "ffmpeg.pid").write_text(f"{v.pid}\n")
                r = self.run_tool(ROOT / "call", "stop", check=False)
                self.assertNotEqual(r.returncode, 0)
                time.sleep(0.3)
                self.assertIsNone(v.poll(), "stop killed a process that is not a recorder")
        finally:
            for v in victims:
                v.kill()
                v.wait()


if __name__ == "__main__":
    unittest.main()
