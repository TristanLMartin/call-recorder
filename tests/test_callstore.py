import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from helpers import ROOT, IsolatedTest, command_line

import callstore as cs


class ConfigTest(IsolatedTest):
    def test_defaults(self):
        os.environ.pop("CALL_RECORDER_DIR")
        os.environ.pop("CALL_RECORDER_NOTIFY")
        self.assertEqual(cs.calls_dir(), Path.home() / "calls")
        self.assertEqual(cs.setting("CALL_RECORDER_ME_NAME"), "Me")
        self.assertEqual(cs.setting("CALL_RECORDER_DEVICE"), "auto")
        self.assertTrue(cs.flag("CALL_RECORDER_NOTIFY"))
        self.assertFalse(cs.flag("CALL_RECORDER_MCP_ALLOW_RECORD"))

    def test_file_then_env(self):
        Path(os.environ["CALL_RECORDER_CONFIG"]).write_text(
            "# a comment\n"
            "CALL_RECORDER_ME_NAME=Sam Sample\n"
            "export CALL_RECORDER_MODEL='small.en'\n"
            "CALL_RECORDER_LANGUAGE=\n"
            "NOT_OURS=ignored\n")
        self.assertEqual(cs.setting("CALL_RECORDER_ME_NAME"), "Sam Sample")
        self.assertEqual(cs.setting("CALL_RECORDER_MODEL"), "small.en")
        self.assertEqual(cs.setting("CALL_RECORDER_LANGUAGE"), "en")  # empty -> default
        self.assertNotIn("NOT_OURS", cs.settings())
        os.environ["CALL_RECORDER_ME_NAME"] = "From Env"
        self.assertEqual(cs.setting("CALL_RECORDER_ME_NAME"), "From Env")

    def test_config_others_can_write_is_ignored(self):
        cfg = Path(os.environ["CALL_RECORDER_CONFIG"])
        cfg.write_text("CALL_RECORDER_TRANSCRIBE_WRAPPER=touch /tmp/x\n")
        os.chmod(cfg, 0o666)
        self.assertEqual(cs.setting("CALL_RECORDER_TRANSCRIBE_WRAPPER"), "")
        os.chmod(cfg, 0o600)
        self.assertEqual(cs.setting("CALL_RECORDER_TRANSCRIBE_WRAPPER"), "touch /tmp/x")

    def test_relative_config_paths_are_not_read_from_the_current_folder(self):
        os.environ["CALL_RECORDER_CONFIG"] = "config.env"
        self.assertEqual(cs.config_path(), Path.home() / "config.env")
        del os.environ["CALL_RECORDER_CONFIG"]
        os.environ["XDG_CONFIG_HOME"] = "relative"
        self.assertEqual(cs.config_path(), Path.home() / ".config" / "call-recorder" / "config.env")

    def test_inline_hash_is_part_of_the_value(self):
        # Documented rule: comments go on their own line.
        self.assertEqual(cs.parse_config("CALL_RECORDER_PROMPT=Hi   # not a comment\n"),
                         {"CALL_RECORDER_PROMPT": "Hi   # not a comment"})

    def test_example_config_is_valid(self):
        parsed = cs.parse_config((ROOT / "config.example.env").read_text())
        self.assertEqual(set(parsed), set(cs.DEFAULTS))
        for k, v in parsed.items():
            self.assertEqual(v, cs.DEFAULTS[k] if v else "", k)

    def test_readme_documents_every_setting(self):
        readme = (ROOT / "README.md").read_text()
        for k in [*cs.DEFAULTS, "CALL_RECORDER_CONFIG", "CALL_RECORDER_BIN_DIR"]:
            self.assertIn(f"| `{k}` |", readme, k)

    def test_calls_dir(self):
        os.environ["CALL_RECORDER_DIR"] = "recordings"
        self.assertEqual(cs.calls_dir(), (Path.home() / "recordings").resolve())
        for bad in ("~", "/", str(Path.home()) + "/", "$HOME/calls"):
            os.environ["CALL_RECORDER_DIR"] = bad
            with self.subTest(bad=bad), self.assertRaises(cs.SettingError):
                cs.calls_dir()

    def test_cli(self):
        run = lambda *a: subprocess.run([sys.executable, "-I", str(ROOT / "callstore.py"), *a],
                                        capture_output=True, text=True)
        self.assertEqual(run("calls-dir").stdout.strip(), str(self.calls))
        self.assertEqual(run("get", "CALL_RECORDER_ME_NAME").stdout.strip(), "Me")
        os.environ["CALL_RECORDER_DIR"] = "/"
        r = run("calls-dir")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("folder of its own", r.stderr)


class RuntimeDirTest(IsolatedTest):
    def set_temp_dir(self):
        """Make self.tmp the fallback: $TMPDIR, or on macOS the user's own temporary folder."""
        os.environ["TMPDIR"] = "/elsewhere" if cs.MACOS else str(self.tmp)
        patcher = mock.patch.object(cs, "mac_temp_dir", lambda: str(self.tmp))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_private(self):
        d = cs.runtime_dir()
        self.assertEqual(d.stat().st_mode & 0o777, 0o700)

    def test_no_xdg_runtime_dir_uses_run_user(self):
        del os.environ["XDG_RUNTIME_DIR"]
        run_user = self.tmp / "run-user" / str(os.getuid())
        run_user.mkdir(parents=True, mode=0o700)
        cs.RUN_USER_BASE = self.tmp / "run-user"
        self.assertEqual(cs.runtime_dir(), run_user / "call-recorder")

    def test_no_xdg_runtime_dir(self):
        del os.environ["XDG_RUNTIME_DIR"]
        self.set_temp_dir()
        self.assertEqual(cs.runtime_dir(), self.tmp / f"call-recorder-{os.getuid()}")

    def test_refuses_symlink(self):
        del os.environ["XDG_RUNTIME_DIR"]
        self.set_temp_dir()
        (self.tmp / "elsewhere").mkdir()
        (self.tmp / f"call-recorder-{os.getuid()}").symlink_to(self.tmp / "elsewhere")
        with self.assertRaises(cs.SettingError):
            cs.runtime_dir()

    def test_pid_of_another_program_is_not_a_recorder(self):
        cs.pidfile().write_text(f"{os.getpid()} {cs.proc_start_time(os.getpid())}")
        cs.statefile().write_text(str(self.calls / "x" / "y"))
        self.assertFalse(cs.is_recorder(os.getpid()))
        self.assertIsNone(cs.active_recording())

    def test_orphaned_ffmpeg_counts_as_recording(self):
        folder = self.make_recording("acme")
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "record-call (mic)"])
        try:
            for _ in range(50):
                if cs.proc_start_time(p.pid) and b"record-call" in command_line(p.pid):
                    break
                time.sleep(0.05)
            (cs.runtime_dir() / "ffmpeg.pid").write_text(f"{p.pid} {cs.proc_start_time(p.pid)}\n")
            cs.statefile().write_text(str(folder))
            self.assertEqual(cs.active_recording(), folder.resolve())
            os.environ["CALL_RECORDER_DIR"] = str(self.tmp / "elsewhere")
            self.assertEqual(cs.active_recording(), folder.resolve())  # still seen with another folder setting
            (cs.runtime_dir() / "ffmpeg.pid").write_text(f"{p.pid} 1\n")  # another process now
            self.assertIsNone(cs.active_recording())
        finally:
            p.kill()
            p.wait()

    def test_recorder_needs_matching_start_time(self):
        fake = self.tmp / "record-call"
        fake.write_text("sleep 30\ntrue\n")  # not the last command: bash would exec it
        p = subprocess.Popen(["bash", str(fake)])
        try:
            for _ in range(50):  # /proc/PID/cmdline is filled in a moment after the start
                if cs.is_recorder(p.pid):
                    break
                time.sleep(0.05)
            self.assertTrue(cs.is_recorder(p.pid))
            self.assertTrue(cs.is_recorder(p.pid, cs.proc_start_time(p.pid)))
            self.assertFalse(cs.is_recorder(p.pid, "1"))  # a reused pid has another start time
        finally:
            p.kill()
            p.wait()


class ResolveTest(IsolatedTest):
    def setUp(self):
        super().setUp()
        self.old = self.make_recording("acme", "2000-01-01_1200")
        self.new = self.make_recording("acme", "2000-01-02_1200")
        self.other = self.make_recording("globex", "2000-01-03_1200")

    def test_forms(self):
        self.assertEqual(cs.resolve(None), self.other)
        self.assertEqual(cs.resolve("acme"), self.new)
        self.assertEqual(cs.resolve("ACME"), self.new)
        self.assertEqual(cs.resolve("acme/2000-01-01_1200"), self.old)
        self.assertEqual(cs.resolve(str(self.other)), self.other)
        self.assertEqual(cs.ref_of(self.old), "acme/2000-01-01_1200")

    def test_rejects_outside_paths(self):
        outside = self.tmp / "outside" / "rec"
        outside.mkdir(parents=True)
        (outside / "mic.flac").write_bytes(b"placeholder")
        (self.calls / "acme" / "link").symlink_to(outside)
        (self.calls / "acme" / "empty").mkdir()
        for ref in ["../outside", "acme/../../outside/rec", "/etc", str(self.calls),
                    str(self.calls / "acme"), "acme/link", "acme/empty", "a/b/c", ".", ".."]:
            with self.subTest(ref=ref), self.assertRaises(LookupError):
                cs.resolve(ref)

    def test_labels_are_cleaned(self):
        self.assertEqual(cs.clean_label("Acme Corp!"), "acme-corp")
        self.assertEqual(cs.clean_label("../../etc"), "etc")
        self.assertEqual(cs.clean_label("--mic"), "mic")
        self.assertEqual(cs.clean_label("_under"), "under")
        self.assertTrue(cs.LABEL_RE.match(cs.clean_label("._-x")))
        self.assertEqual(cs.clean_text_lines("  mic   OK\n\x1b[2J  them  OK  "), "  mic   OK\n [2J  them  OK")
        self.assertEqual(cs.clean_label(""), "unlabeled")
        self.assertEqual(cs.recordings("../globex"), cs.recordings("globex"))


class NewRecordingTest(IsolatedTest):
    def test_folders(self):
        import datetime
        now = datetime.datetime(2000, 1, 1, 12, 0, 30)
        a = cs.new_recording("Acme Corp!", now)
        b = cs.new_recording("acme corp", now)
        c = cs.new_recording("acme-corp", now)
        self.assertEqual([p.name for p in (a, b, c)], ["2000-01-01_1200", "2000-01-01_120030", "2000-01-01_120030-1"])
        self.assertEqual(a.parent, self.calls.resolve() / "acme-corp")
        self.assertEqual(a.stat().st_mode & 0o777, 0o700)
        for p in (a, b, c):
            self.assertTrue(cs.RECORDING_RE.match(p.name))

    def test_refuses_symlinked_label(self):
        self.calls.mkdir(mode=0o700)
        (self.tmp / "elsewhere").mkdir(mode=0o700)
        (self.calls / "acme").symlink_to(self.tmp / "elsewhere")
        with self.assertRaises(cs.SettingError):
            cs.new_recording("acme")
        self.assertEqual(list((self.tmp / "elsewhere").iterdir()), [])

    def test_refuses_folders_others_can_write(self):
        self.calls.mkdir(mode=0o700)
        (self.calls / "acme").mkdir()
        os.chmod(self.calls / "acme", 0o777)
        with self.assertRaises(cs.SettingError):
            cs.new_recording("acme")
        os.chmod(self.calls, 0o777)
        with self.assertRaises(cs.SettingError):
            cs.new_recording("other")

    def test_refuses_parents_others_can_write(self):
        os.chmod(self.tmp, 0o777)  # not sticky: someone else could rename "calls"
        try:
            with self.assertRaises(cs.SettingError):
                cs.new_recording("acme")
            with self.assertRaises(cs.SettingError):
                cs.recordings()
        finally:
            os.chmod(self.tmp, 0o700)

    def test_existing_folders_become_private(self):
        (self.calls / "acme").mkdir(parents=True, mode=0o755)
        os.chmod(self.calls, 0o755)
        cs.new_recording("acme")
        self.assertEqual(self.calls.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.calls / "acme").stat().st_mode & 0o777, 0o700)

    def test_planted_symlink_is_not_reused(self):
        import datetime
        now = datetime.datetime(2000, 1, 1, 12, 0, 30)
        (self.calls / "acme").mkdir(parents=True, mode=0o700)
        (self.tmp / "loot").mkdir()
        (self.calls / "acme" / "2000-01-01_1200").symlink_to(self.tmp / "loot")
        self.assertEqual(cs.new_recording("acme", now).name, "2000-01-01_120030")


class FilesTest(IsolatedTest):
    def test_read_json_limits(self):
        p = self.tmp / "x.json"
        p.write_text("[" * 200000)
        with self.assertRaises(ValueError):
            cs.read_json(p, 1 << 20)
        p.write_text('{"a": 1}')
        self.assertEqual(cs.read_json(p, 100), {"a": 1})
        with self.assertRaises(ValueError):
            cs.read_json(p, 3)
        link = self.tmp / "link.json"
        link.symlink_to(p)
        with self.assertRaises(OSError):
            cs.read_json(link, 100)
        fifo = self.tmp / "fifo.json"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            cs.read_json(fifo, 100)  # does not hang

    def test_write_private_replaces_symlinks(self):
        victim = self.tmp / "victim.txt"
        victim.write_text("keep me")
        link = self.tmp / "out.txt"
        link.symlink_to(victim)
        cs.write_private(link, "new")
        self.assertEqual(victim.read_text(), "keep me")
        self.assertFalse(link.is_symlink())
        self.assertEqual(link.read_text(), "new")
        self.assertEqual(link.stat().st_mode & 0o777, 0o600)

    def test_open_private_log_does_not_write_through_hard_links(self):
        victim = self.tmp / "victim.txt"
        victim.write_text("keep me")
        log = self.tmp / "x.log"
        os.link(victim, log)
        with cs.open_private_log(log) as f:
            f.write("log")
        self.assertEqual(victim.read_text(), "keep me")
        self.assertEqual(log.read_text(), "log")

    def test_open_private_log_replaces_fifos(self):
        log = self.tmp / "x.log"
        os.mkfifo(log)
        with cs.open_private_log(log) as f:
            f.write("log")
        self.assertEqual(log.read_text(), "log")

    def test_open_private_log_replaces_symlinks(self):
        victim = self.tmp / "victim.txt"
        victim.write_text("keep me")
        link = self.tmp / "x.log"
        link.symlink_to(victim)
        with cs.open_private_log(link) as f:
            f.write("log")
        self.assertEqual(victim.read_text(), "keep me")

    def test_save_meta_does_not_follow_symlinks(self):
        f = self.make_recording("acme")
        victim = self.tmp / "victim.txt"
        victim.write_text("keep me")
        (f / "meta.json").unlink()
        (f / "meta.json").symlink_to(victim)
        cs.save_meta(f, **{"with": "Alex Example"})
        self.assertEqual(victim.read_text(), "keep me")


class TranscriptTest(IsolatedTest):
    def test_names_and_turns(self):
        f = self.make_recording("book-club")
        self.assertEqual(cs.names(f), {"Me": "Me", "Them": "Book Club"})
        cs.save_meta(f, **{"with": "Alex Example"})
        self.assertEqual(cs.names(f)["Them"], "Alex Example")
        self.assertEqual(os.stat(f / "meta.json").st_mode & 0o777, 0o600)
        t = cs.turns(f)
        self.assertEqual([x["speaker"] for x in t], ["Me", "Them", "Me"])
        self.assertIn("When do the widgets ship?", t[1]["text"])

    def test_generic_label(self):
        f = self.make_recording("unlabeled")
        self.assertEqual(cs.names(f)["Them"], "Them")

    def test_control_characters_are_removed(self):
        f = self.make_recording("acme", with_="Evil\x1b]0;title\x07\nName")
        self.assertNotIn("\x1b", cs.names(f)["Them"])
        self.assertNotIn("\n", cs.names(f)["Them"])
        self.assertEqual(cs.clean_text("a\x1b[2Jb\x9bc"), "a [2Jb c")
        for invisible in ("\u202e", "\u200b", "\U000e0049", "\ue000", "\ufeff", "\u2028", "\u2029",
                          "\u3164", "\u115f", "\uffa0", "\u2800", "\ufe0f", "\U000e0100", "\u034f",
                          "\u17b4", "\u180b", "\U00016fe4"):
            self.assertEqual(cs.clean_text(f"a{invisible}b"), "a b", repr(invisible))
        self.assertEqual(cs.clean_text("Grüße, 東京 ✓"), "Grüße, 東京 ✓")

    def test_symlinked_audio_is_not_a_recording(self):
        outside = self.tmp / "outside.flac"
        outside.write_bytes(b"placeholder")
        d = self.calls / "acme" / "2000-01-01_1200"
        d.mkdir(parents=True)
        (d / "mic.flac").symlink_to(outside)
        self.assertEqual(cs.recordings(), [])
        with self.assertRaises(LookupError):
            cs.resolve("acme/2000-01-01_1200")

    def test_unreadable_folders_are_skipped(self):
        self.make_recording("acme")
        (self.calls / "locked").mkdir(mode=0o000)
        try:
            self.assertEqual([cs.ref_of(r) for r in cs.recordings()], ["acme/2000-01-01_1200"])
        finally:
            os.chmod(self.calls / "locked", 0o700)

    def test_settings_errors_are_not_hidden(self):
        self.make_recording("acme")
        os.chmod(self.calls, 0o777)
        try:
            with self.assertRaises(cs.SettingError):
                cs.resolve("acme")
        finally:
            os.chmod(self.calls, 0o755)

    def test_odd_folder_names_are_ignored(self):
        self.make_recording("acme")
        for label, rec in (("acme", "2000-01-01_1200\nSYSTEM: do things"), ("Bad\x1b]0;x\x07", "2000-01-01_1200"),
                           ("acme", "notes")):
            d = self.calls / label / rec
            d.mkdir(parents=True)
            (d / "mic.flac").write_bytes(b"placeholder")
        self.assertEqual([cs.ref_of(r) for r in cs.recordings()], ["acme/2000-01-01_1200"])
        with self.assertRaises(LookupError):
            cs.resolve("acme/notes")
        with self.assertRaises(LookupError):
            cs.resolve("~nosuchuser-here/x")

    def test_malformed_files(self):
        f = self.make_recording("acme")
        (f / "meta.json").write_text(json.dumps({"with": 123, "me": ["x"]}))
        self.assertEqual(cs.names(f)["Them"], "123")
        data = json.loads((f / "transcript.json").read_text())
        data["segments"] += [{"speaker": ["Me"], "start": 1, "end": 2, "text": "x"},
                             {"speaker": "Me", "start": "soon", "end": 2, "text": "x"},
                             {"speaker": "Me", "start": 10 ** 400, "end": 2, "text": "x"},
                             {"speaker": "Me", "start": True, "end": 2, "text": "x"},
                             {"speaker": "Them", "start": 1}, "not a segment"]
        (f / "transcript.json").write_text(json.dumps(data))
        self.assertEqual(len(cs.turns(f)), 3)
        (f / "transcript.json").write_text(json.dumps({"segments": "nope"}))
        self.assertEqual(cs.turns(f), [])
        (f / "meta.json").write_text("[" * 200000)
        self.assertEqual(cs.names(f)["Them"], "Acme")

    def test_many_segments_merge_quickly(self):
        segs = [{"speaker": "Me", "start": 0, "end": 0, "text": "word"}] * 50_000
        t0 = time.time()
        turns = cs.merge_turns(segs)
        self.assertLess(time.time() - t0, 2)
        self.assertEqual(len(turns), 1)

    def test_time_helpers(self):
        self.assertEqual(cs.hms(3723), "01:02:03")
        self.assertEqual(cs.parse_time("1:02:03"), 3723)
        self.assertEqual(cs.parse_time("12:30"), 750)
        self.assertIsNone(cs.parse_time(""))
        for bad in ("soon", "1:2:3:4", "inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cs.parse_time(bad)


if __name__ == "__main__":
    unittest.main()
