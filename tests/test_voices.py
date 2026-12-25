"""Voice labeling (voices.py and what uses it), on made-up speaker turns. No model needed."""
import json
import os
import subprocess
import sys
import unittest

from helpers import ROOT, IsolatedTest, seg, timed

import callstore as cs
import voices


def text_by_voice(segments):
    return [(s.get("voice"), s["text"]) for s in segments]


class NumberTest(unittest.TestCase):
    def test_numbers_follow_the_order_people_first_speak(self):
        turns = voices.number_voices([(20, 40, 0), (0, 15, 7), (50, 60, 7)])
        self.assertEqual(turns, [[0, 15, 1], [20, 40, 2], [50, 60, 1]])

    def test_a_voice_heard_only_briefly_is_not_numbered(self):
        turns = voices.number_voices([(0, 3, "laugh"), (5, 25, "a"), (30, 50, "b")])
        self.assertEqual([t[2] for t in turns], [1, 2])

    def test_labeling_again_keeps_the_numbers(self):
        before = [[0, 40, 1], [40, 60, 2]]
        # Another model: other ids, slightly other times, and a new person who speaks first.
        turns = voices.number_voices([(0, 11, "new"), (11, 40, "x"), (40.5, 59, "y"), (70, 80, "x")], before)
        self.assertEqual(turns, [[0, 11, 3], [11, 40, 1], [40.5, 59, 2], [70, 80, 1]])


class JoinTest(unittest.TestCase):
    """Groups of speech from the speaker model, put together into people."""
    VOICES = {"a": [1, 0, 0], "a2": [0.9, 0.436, 0], "b": [0, 1, 0], "b2": [0.1, 0.995, 0], "noise": [0, 0, 1]}

    def join(self, groups, count=None, similarity=0.6):
        turns, at = [], 0.0
        for name, seconds in groups:
            turns.append((at, at + seconds, name))
            at += seconds
        prints = lambda start, end: self.VOICES[next(v for s, e, v in turns if s <= start < e)]
        return voices.join_groups(turns, prints, similarity, count)

    def test_groups_of_one_person_are_joined(self):
        self.assertEqual(self.join([("a2", 30), ("b", 90), ("b2", 20), ("a", 100)]), {"a": 0, "a2": 0, "b": 1, "b2": 1})

    def test_a_small_group_is_not_a_person(self):
        people = self.join([("a", 600), ("b", 500), ("b2", 3), ("noise", 15)])  # 15 s is under 2%
        self.assertEqual(people, {"a": 0, "b": 1, "b2": 1, "noise": None})
        self.assertEqual(self.join([("a", 60), ("noise", 15)]), {"a": 0, "noise": 1})  # here it is not

    def test_short_replies_are_not_a_person(self):
        groups = [("a", 60)] + [("noise", 1.5)] * 20
        self.assertEqual(self.join(groups), {"a": 0, "noise": None})

    def test_the_number_of_people_can_be_given(self):
        groups = [("a", 100), ("a2", 50), ("b", 80)]
        self.assertEqual(len(set(self.join(groups, count=3).values())), 3)
        self.assertEqual(len(set(self.join(groups, count=2).values())), 2)


class LabelTest(unittest.TestCase):
    TURNS = [[0.0, 2.9, 1], [3.0, 6.0, 2]]

    def test_a_segment_is_cut_where_the_voice_changes(self):
        s = seg("Them", timed("I think we ship it Tuesday. No, it is not ready at all.", 1.2))
        out = voices.label_words([s], self.TURNS)
        self.assertEqual(text_by_voice(out), [(1, "I think we ship it Tuesday."), (2, "No, it is not ready at all.")])
        self.assertEqual([w["word"] for p in out for w in p["words"]], [w["word"] for w in s["words"]])
        self.assertLessEqual(out[0]["end"], out[1]["start"])

    def test_a_single_stray_word_does_not_cut(self):
        s = seg("Them", timed("one two three four five", 0.0, step=1.0))
        out = voices.label_words([s], [[0, 1.9, 1], [2, 2.9, 2], [3, 6, 1]])
        self.assertEqual(text_by_voice(out), [(1, "one two three four five")])

    def test_words_between_turns_take_the_nearest_voice(self):
        near, far = seg("Them", [("hello", 6.3, 6.6)]), seg("Them", [("hello", 30.0, 30.3)])
        self.assertEqual(text_by_voice(voices.label_words([near, far], self.TURNS)), [(2, "hello"), (None, "hello")])

    def test_one_voice_changes_nothing(self):
        s = [seg("Them", timed("Only me here.", 0.0))]
        self.assertEqual(voices.label_words(s, [[0, 30, 1]]), s)


class CommandTest(IsolatedTest):
    """CALL_RECORDER_VOICE_COMMAND: another program that prints RTTM."""

    def test_rttm(self):
        rttm = "SPKR-INFO x\nSPEAKER them 1 1.5 2.0 <NA> <NA> speaker_0 <NA> <NA>\n\n"
        self.assertEqual(voices.parse_rttm(rttm), [(1.5, 3.5, "speaker_0")])
        with self.assertRaises(voices.VoiceError):
            voices.parse_rttm("SPEAKER them 1 soon 2.0 <NA> <NA> a <NA> <NA>")

    def test_bad_models_are_refused(self):
        for name in ("no-such-model", "org/repo", "org/../x.onnx", str(self.tmp / "missing.onnx")):
            with self.assertRaises(voices.VoiceError, msg=name):
                voices.model_file(name, voices.VOICE_MODELS)
        mine = self.tmp / "mine.onnx"
        mine.write_bytes(b"model")
        self.assertEqual(voices.model_file(str(mine), voices.VOICE_MODELS), str(mine))


class TranscriptTest(IsolatedTest):
    THEM = [seg("Them", timed("Hello, this is the first person.", 1.0)),
            seg("Them", timed("And this is the second person.", 25.0))]
    VOICES = {"model": "fake", "turns": [[0, 20, 1], [20, 45, 2]]}

    def labeled(self):
        folder = self.make_recording("acme", mic=[seg("Me", timed("Hi, both of you.", 10.0))], them=self.THEM)
        path = folder / "transcript.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "voices": self.VOICES}))
        self.run_ok("transcribe.py", "--reuse", "--", str(folder))
        return folder

    def run_tool(self, tool, *args):
        return subprocess.run([sys.executable, str(ROOT / tool), *args], capture_output=True, text=True)

    def run_ok(self, tool, *args):
        r = self.run_tool(tool, *args)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_a_rebuild_keeps_the_labels(self):
        folder = self.labeled()
        md = (folder / "transcript.md").read_text()
        self.assertIn("] Speaker 1: Hello, this is the first person.", md)
        self.assertIn("] Speaker 2: And this is the second person.", md)
        self.assertIn("] Me: Hi, both of you.", md)
        self.assertEqual(json.loads((folder / "transcript.json").read_text())["voices"], self.VOICES)
        self.run_ok("transcribe.py", "--reuse", "--no-voices", "--", str(folder))
        self.assertNotIn("Speaker", (folder / "transcript.md").read_text())

    def test_naming_speakers(self):
        folder = self.labeled()
        self.assertIn("name the speakers", self.run_ok("call-view", "acme"))
        out = self.run_ok("call-view", "acme", "--speaker", "1=Alex Example", "--speaker", "2=Sam\x1b[2J")
        self.assertIn("Alex Example", out)
        self.assertNotIn("\x1b", out)
        self.assertNotIn("name the speakers", out)
        self.assertIn("] Alex Example: Hello,", (folder / "transcript.md").read_text())
        self.assertEqual([t.get("voice") for t in cs.turns(folder)], [1, None, 2])
        # Names survive a rebuild, and an empty one goes back to the number.
        self.run_ok("transcribe.py", "--reuse", "--", str(folder))
        self.assertIn("] Alex Example: Hello,", (folder / "transcript.md").read_text())
        self.assertIn("Speaker 1", self.run_ok("call-view", "acme", "--speaker", "1="))

    def test_naming_a_speaker_that_is_not_there(self):
        self.labeled()
        for bad in ("3=Kim", "x=Kim", "Kim"):
            r = self.run_tool("call-view", "acme", "--speaker", bad)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertNotIn("Traceback", r.stderr)

    def test_malformed_voices_are_ignored(self):
        folder = self.labeled()
        path = folder / "transcript.json"
        data = json.loads(path.read_text())
        for bad in ("x", {"turns": [[0, 5]]}, {"turns": [[0, 5, "1"]]}, {"turns": [[0, 5, True]]}):
            path.write_text(json.dumps({**data, "voices": bad}))
            self.run_ok("transcribe.py", "--reuse", "--", str(folder))
            self.assertIn("] Them: Hello,", (folder / "transcript.md").read_text())

    def test_options_that_contradict_each_other(self):
        folder = self.labeled()
        for bad in (["--no-voices", "--relabel"], ["--reuse", "--voices", "2"], ["--voices", "0"]):
            self.assertNotEqual(self.run_tool("transcribe.py", *bad, "--", str(folder)).returncode, 0, bad)

    def test_labels_survive_a_transcription_whose_labeling_fails(self):
        folder = self.labeled()
        os.environ["CALL_RECORDER_VOICE_COMMAND"] = "/no/such/program"
        code = """if True:
            import json, sys, transcribe as tr
            raw = json.load(open(sys.argv[-1] + "/transcript.json"))["tracks"]
            tr.load_model = lambda *a, **k: (None, "fake", "cpu", "int8")
            tr.load_audio = lambda path: []
            tr.transcribe_track = lambda model, path, *a: raw[path.stem]
            tr.main()"""
        r = subprocess.run([sys.executable, "-c", code, str(folder)], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("could not tell the voices apart", r.stderr)
        self.assertIn("] Speaker 2: And this", (folder / "transcript.md").read_text())

    def test_relabel_failure_keeps_the_transcript(self):
        folder = self.labeled()
        before = (folder / "transcript.json").read_text()
        os.environ["CALL_RECORDER_VOICE_COMMAND"] = "/no/such/program"
        r = self.run_tool("transcribe.py", "--relabel", "--", str(folder))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual((folder / "transcript.json").read_text(), before)


if __name__ == "__main__":
    unittest.main()
