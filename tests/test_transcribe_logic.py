"""The merging and echo rules in transcribe.py, on synthetic Whisper output (no model needed)."""
import json
import os
import subprocess
import sys
import unittest

from helpers import ROOT, IsolatedTest, seg, timed

import transcribe as tr


class EchoTest(unittest.TestCase):
    def test_their_voice_in_my_mic_is_removed(self):
        them = [seg("Them", timed("Did the package arrive this morning?", 1.0))]
        # The same words reach the mic 0.2 s later through the speakers.
        me = [seg("Me", timed("Did the package arrive this morning?", 1.2))]
        pairs = tr.find_echo(me, them)
        self.assertEqual(pairs, 1)
        self.assertEqual(tr.apply_echo(me), [])
        self.assertEqual(len(tr.apply_echo(them)), 1)

    def test_genuine_words_in_an_echo_segment_survive(self):
        them = [seg("Them", timed("Can you read the shopping list back to me?", 1.0))]
        me = [seg("Me", timed("Can you read the shopping list back to me? Yes I can do that now", 1.1))]
        tr.find_echo(me, them)
        kept = tr.apply_echo(me)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["text"], "Yes I can do that now")
        self.assertIn("shopping list", kept[0]["echo_stripped"])

    def test_a_reply_that_repeats_the_question_is_kept(self):
        them = [seg("Them", timed("Great. When do the widgets ship?", 4.0))]
        me = [seg("Me", timed("Sure, the widgets ship on Tuesday.", 6.0))]  # 1.4 s later
        self.assertEqual(tr.find_echo(me, them), 0)
        self.assertEqual(tr.apply_echo(me)[0]["text"], "Sure, the widgets ship on Tuesday.")

    def test_overlapping_speech_with_a_few_shared_words_is_kept(self):
        them = [seg("Them", timed("I really agree that is fine", 1.0))]
        me = [seg("Me", timed("Yes I agree with that", 1.1))]
        self.assertEqual(tr.find_echo(me, them), 0)
        self.assertEqual(tr.apply_echo(me)[0]["text"], "Yes I agree with that")

    def test_different_speech_is_kept(self):
        them = [seg("Them", timed("How is the weather there?", 1.0))]
        me = [seg("Me", timed("Sunny and warm today, thanks.", 1.1))]
        self.assertEqual(tr.find_echo(me, them), 0)


class SplitTest(unittest.TestCase):
    def test_split_by_gaps(self):
        s = seg("Me", [("Yes.", 0.0, 0.3), ("Okay.", 10.0, 10.4)])
        out = tr.split_by_gaps([s])
        self.assertEqual([x["text"] for x in out], ["Yes.", "Okay."])
        self.assertEqual(out[1]["start"], 10.0)

    def test_interjection_cut(self):
        me = [seg("Me", timed("I painted the fence, and then I fixed the gate for a while", 0.0))]
        them = [seg("Them", timed("Oh nice, what color was it", 1.0))]
        out = tr.split_at_interjections(me, them)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0]["text"].endswith("fence,"))

    def test_build_turns(self):
        segs = [seg("Me", timed("one two", 0.0)), seg("Me", timed("three four", 1.0)),
                seg("Them", timed("five six", 3.0))]
        turns = tr.build_turns(segs)
        self.assertEqual([t["text"] for t in turns], ["one two three four", "five six"])


class ModelChoiceTest(unittest.TestCase):
    def test_model_folder_needs_a_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "medium.en"))
            old = os.getcwd()
            os.chdir(d)
            try:
                os.makedirs("org/model-name")
                self.assertFalse(tr.is_model_folder("medium.en"))  # never a folder from the cwd
                self.assertFalse(tr.is_model_folder("org/model-name"))  # a Hugging Face id
                self.assertTrue(tr.is_model_folder("./medium.en"))
                self.assertTrue(tr.is_model_folder(os.path.join(d, "medium.en")))
            finally:
                os.chdir(old)

    def test_unlikely_segments_are_dropped(self):
        made_up = seg("Them", timed("Thank you.", 1.0))
        for w in made_up["words"]:
            w["probability"] = 0.0
        real = seg("Them", timed("Thank you.", 3.0))
        self.assertEqual(tr.drop_unlikely([made_up, real]), [real])

    def test_default_model(self):
        self.assertEqual(tr.default_model("cuda", "en"), "large-v3")
        self.assertEqual(tr.default_model("cpu", "en"), "medium.en")
        self.assertEqual(tr.default_model("cpu", "de"), "medium")
        self.assertEqual(tr.default_model("cpu", None), "medium")  # language auto-detect


class NoTelemetryTest(unittest.TestCase):
    def test_library_telemetry_is_off(self):
        # transcribe.py sets these at import (before faster-whisper loads ONNX Runtime) ...
        self.assertEqual(os.environ.get("ORT_DISABLE_TELEMETRY"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        # ... and the wrapper exports them too.
        wrapper = (ROOT / "transcribe-call").read_text()
        for var in ("ORT_DISABLE_TELEMETRY=1", "HF_HUB_DISABLE_TELEMETRY=1", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1"):
            self.assertIn(var, wrapper)


class ReuseTest(IsolatedTest):
    def run_reuse(self, folder):
        return subprocess.run([sys.executable, str(ROOT / "transcribe.py"), "--reuse", "--", str(folder)],
                              capture_output=True, text=True)

    def test_reuse_rebuilds_outputs(self):
        them = [seg("Them", timed("Did the package arrive this morning?", 1.0))]
        me = [seg("Me", timed("Did the package arrive this morning?", 1.2)),
              seg("Me", timed("Yes, it came just before lunch.", 4.0))]
        folder = self.make_recording("acme", mic=me, them=them)
        victim = self.tmp / "victim.txt"
        victim.write_text("keep me")
        (folder / "transcript.md").symlink_to(victim)  # a planted link is replaced, not followed
        r = self.run_reuse(folder)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(victim.read_text(), "keep me")
        md = (folder / "transcript.md").read_text()
        self.assertIn("Them: Did the package arrive this morning?", md)
        self.assertIn("Me: Yes, it came just before lunch.", md)
        self.assertNotIn("Me: Did the package", md)
        data = json.loads((folder / "transcript.json").read_text())
        self.assertEqual(data["recording"], "acme/2000-01-01_1200")
        self.assertEqual(len(data["echo_removed"]), 1)
        self.assertNotIn(str(self.tmp), json.dumps(data))  # no absolute paths stored
        self.assertEqual(os.stat(folder / "transcript.json").st_mode & 0o777, 0o600)
        self.assertTrue((folder / "transcript.prev.json").exists())  # the previous one is kept

    def test_reuse_cleans_text_and_speakers(self):
        evil = seg("Them", timed("hello there friend", 1.0))
        evil["text"] = "hello \x1b]52;c;aGk=\x07 there"
        evil["speaker"] = "Me"  # the track decides the speaker, not the segment
        evil["words"][0]["word"] = "hello\x1b[2J"
        folder = self.make_recording("acme", mic=[], them=[evil])
        r = self.run_reuse(folder)
        self.assertEqual(r.returncode, 0, r.stderr)
        md = (folder / "transcript.md").read_text()
        self.assertNotIn("\x1b", md)
        self.assertIn("Them: hello", md)
        self.assertNotIn("Me:", md)

    def test_reuse_needs_a_valid_transcript(self):
        folder = self.make_recording("acme", transcript=False)
        self.assertNotEqual(self.run_reuse(folder).returncode, 0)
        (folder / "transcript.json").write_text(json.dumps({"model": "x", "device": "cpu",
                                                            "compute_type": "int8", "tracks": "nope"}))
        r = self.run_reuse(folder)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("valid transcript.json", r.stderr)
        bad_segment = {"start": 1, "text": "no end"}
        (folder / "transcript.json").write_text(json.dumps({"model": "x", "device": "cpu", "compute_type": "int8",
                                                            "tracks": {"mic": [bad_segment]}}))
        r = self.run_reuse(folder)
        self.assertIn("valid transcript.json", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
