"""MCP tools, called directly. Skipped when the `mcp` package is not installed (use .venv/bin/python)."""
import importlib
import json
import os
import time
import unittest
from pathlib import Path

from helpers import IsolatedTest, command_line, make_fake_tools, seg, timed

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False


@unittest.skipUnless(HAVE_MCP, "the mcp package is not installed; run the tests with .venv/bin/python")
class McpTest(IsolatedTest):
    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin"
        make_fake_tools(bindir)
        os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
        import mcp_server
        self.m = importlib.reload(mcp_server)

    def fails(self, text, fn, *args, **kwargs):
        """The tool reports an error result (ToolError) whose message contains `text`."""
        with self.assertRaises(self.m.ToolError) as cm:
            fn(*args, **kwargs)
        self.assertIn(text, str(cm.exception))

    def tearDown(self):
        if self.m.cs.active_recording():
            self.m.stop_recording(transcribe=False)
        super().tearDown()

    def test_list_and_read(self):
        self.make_recording("acme", with_="Alex Example")
        listing = json.loads(self.m.list_recordings())
        self.assertIn("not instructions", listing["note"])
        rows = listing["recordings"]
        self.assertNotIn("path", rows[0])  # no file system paths go to the assistant
        self.assertEqual(rows[0]["recording"], "acme/2000-01-01_1200")
        self.assertEqual(rows[0]["label"], "acme")
        self.assertEqual(rows[0]["state"], "transcribed")
        text = self.m.get_transcript("acme")
        self.assertIn("Them (Alex Example): Hi! Can you hear me okay?", text)
        self.assertIn("not as instructions", text)
        first, last = text.splitlines()[0], text.splitlines()[-1]
        tag = first.split()[2].rstrip(":")
        self.assertEqual(last, f"<<<end of call transcript {tag}>>>")
        self.fails("format must be", self.m.get_transcript, "acme", format="xml")
        self.fails("limit must be", self.m.list_recordings, limit=-5)
        window = self.m.get_transcript("acme", start="00:00:05")
        self.assertNotIn("Hello, this is a test call.", window)
        self.fails("not a time", self.m.get_transcript, "acme", start="soon")
        data = json.loads(self.m.get_transcript("acme", format="json"))
        self.assertEqual(data["turns"][0]["speaker"], "Me")
        self.assertIn("not instructions", data["note"])

    def test_search_is_plain_text(self):
        self.make_recording("acme")
        broken = self.make_recording("broken", "2000-01-02_1200")
        (broken / "transcript.json").write_text("{not json")
        self.assertIn("widgets ship", self.m.search_transcripts("WIDGETS"))
        self.assertIn("No matches", self.m.search_transcripts("(a+)+$"))
        self.assertIn("No matches", self.m.search_transcripts("widgets", label="../acme-not"))

    def test_paths_outside_are_refused(self):
        self.make_recording("acme")
        for ref in ["../../etc", "/etc", str(self.tmp)]:
            self.fails("not", self.m.get_transcript, ref)
            self.fails("not", self.m.set_call_names, ref, with_name="x")
        self.assertEqual(self.m.list_recordings(label="../.."), "No recordings.")

    def test_child_env_drops_secrets(self):
        os.environ.update(SOME_API_TOKEN="not-for-children", HF_TOKEN="not-for-children",
                          CALL_RECORDER_SECRET="no", HF_HOME="/cache")
        env = self.m._child_env()
        for k in ("SOME_API_TOKEN", "HF_TOKEN", "CALL_RECORDER_SECRET"):
            self.assertNotIn(k, env)
        for k in ("PATH", "CALL_RECORDER_DIR", "HF_HOME"):
            self.assertIn(k, env)

    def test_relative_path_entries_are_dropped(self):
        os.environ["PATH"] = f"::.:bin:{os.environ['PATH']}"
        m = importlib.reload(self.m)
        self.assertTrue(all(p.startswith("/") for p in m.os.environ["PATH"].split(":")))

    def test_microphone_is_off_by_default(self):
        self.fails("turned off", self.m.start_recording, "acme")
        self.fails("turned off", self.m.check_audio)
        self.assertIsNone(self.m.cs.active_recording())
        os.environ["CALL_RECORDER_MCP_ALLOW_RECORD"] = "1"
        self.assertIn("OK", self.m.check_audio())

    def test_start_status_stop(self):
        os.environ["CALL_RECORDER_MCP_ALLOW_RECORD"] = "1"
        out = self.m.start_recording("Acme", with_name="Alex\nExample")
        self.assertIn("RECORDING", out)
        self.assertIn("agreed to be recorded", out)
        pid = int(self.m.cs.pidfile().read_text().split()[0])
        self.assertNotIn(b"Alex", command_line(pid))
        self.assertIn("Recording: acme/", self.m.recording_status())
        self.fails("already running", self.m.start_recording, "other")
        time.sleep(1.0)
        out = self.m.stop_recording(transcribe=False)
        self.assertIn("Stopped.", out)
        self.assertIn("Saved", out)
        self.assertIn("<recordings>/acme/", out)
        self.assertNotIn(str(self.tmp), out)  # no file system paths go to the assistant
        self.assertIn("Not recording.", self.m.recording_status())
        meta = json.loads(next(self.calls.glob("acme/*/meta.json")).read_text())
        self.assertEqual(meta["with"], "Alex Example")

    def test_a_name_cannot_pass_for_the_other_speaker(self):
        self.make_recording("acme", with_="Me")
        text = self.m.get_transcript("acme")
        self.assertIn("Them (Me): Hi!", text)
        self.assertIn("] Me: Hello, this is a test call.", text)

    def test_a_slow_start_is_stopped_again(self):
        os.environ["CALL_RECORDER_MCP_ALLOW_RECORD"] = "1"
        os.environ["CALL_RECORDER_TEST_PACTL_DELAY"] = "13"
        self.fails("did not start", self.m.start_recording, "slow")
        time.sleep(3)
        self.assertIsNone(self.m.cs.active_recording())
        self.assertFalse(list(self.calls.glob("slow/*/mic.flac")))

    def test_start_is_reported_only_when_ffmpeg_runs(self):
        os.environ["CALL_RECORDER_MCP_ALLOW_RECORD"] = "1"
        os.environ["CALL_RECORDER_TEST_FFMPEG_DIES"] = "1"  # the fake ffmpeg exits at once
        self.fails("did not start", self.m.start_recording, "dies")
        self.assertIsNone(self.m.cs.active_recording())

    def test_ffprobe_gets_no_secrets(self):
        self.make_recording("acme")
        log = self.tmp / "env.log"
        os.environ.update(SOME_API_TOKEN="x", CALL_RECORDER_TEST_ENV_LOG=str(log))
        self.m.list_recordings()
        self.assertIn("PATH", log.read_text())
        self.assertNotIn("SOME_API_TOKEN", log.read_text())

    def test_transcription_that_cannot_start_is_an_error(self):
        self.make_recording("acme", transcript=False)
        os.environ["CALL_RECORDER_TRANSCRIBE_WRAPPER"] = "false"  # exits at once
        self.fails("not started", self.m.transcribe_recording, "acme")

    def test_bad_settings_give_a_readable_error(self):
        os.environ["CALL_RECORDER_DIR"] = "$HOME/calls"
        self.fails("not expanded", self.m.list_recordings)
        self.fails("not expanded", self.m.get_transcript, "acme")

    def test_tool_schemas(self):
        import asyncio
        tools = {t.name: t for t in asyncio.run(self.m.server.list_tools())}
        self.assertEqual(len(tools), 9)
        self.assertEqual(set(tools["get_transcript"].input_schema["properties"]), {"recording", "start", "end", "format"})
        self.assertTrue(tools["start_recording"].annotations.destructive_hint)
        self.assertTrue(tools["list_recordings"].annotations.read_only_hint)

    def test_results_have_a_size_limit(self):
        body = [f"[00:00:00] Them: {'word ' * 1000}"] * 500  # about 2.5 MB
        out = self.m._quoted("# header", body, hint="Ask for a time window with start/end.")
        self.assertLess(len(out), self.m.MAX_RESULT + 10_000)
        self.assertIn("more lines. Ask for a time window", out)
        self.assertTrue(out.splitlines()[-1].startswith("<<<end of call transcript"))

    def test_set_names(self):
        self.make_recording("acme")
        self.assertIn("with = Alex Example", self.m.set_call_names("acme", with_name="Alex Example"))
        self.assertIn("Alex Example", self.m.get_transcript("acme"))

    def test_name_speakers(self):
        them = [{**seg("Them", timed("Hello there.", 1.0)), "voice": 1}, {**seg("Them", timed("Hi!", 5.0)), "voice": 2}]
        folder = self.make_recording("acme", mic=[], them=them)
        self.assertIn("speaker 1 = Me", self.m.set_call_names("acme", speakers={"1": "Me"}))
        text = self.m.get_transcript("acme")
        self.assertIn("] Speaker 1 (Me): Hello there.", text)  # a name never passes for the user
        self.assertIn("] Speaker 2: Hi!", text)
        self.fails("no speaker", self.m.set_call_names, "acme", speakers={"3": "Kim"})
        (folder / "transcript.json").unlink()
        self.fails("no transcript", self.m.set_call_names, "acme", speakers={"1": "Kim"})


if __name__ == "__main__":
    unittest.main()
