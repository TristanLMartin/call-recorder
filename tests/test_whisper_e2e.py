"""End to end with a real Whisper model on the CPU. Opt-in: it downloads the tiny.en model
(about 75 MB) from Hugging Face the first time.

    CALL_RECORDER_TEST_WHISPER=1 .venv/bin/python -m unittest discover -s tests -p 'test_whisper*' -v

The audio is generated here: a few seconds of sine tones made by ffmpeg. No real speech.
"""
import json
import os
import shutil
import subprocess
import unittest

from helpers import ROOT, IsolatedTest

ENABLED = os.environ.get("CALL_RECORDER_TEST_WHISPER") == "1"


@unittest.skipUnless(ENABLED, "set CALL_RECORDER_TEST_WHISPER=1 to run (downloads tiny.en)")
class WhisperTest(IsolatedTest):
    def test_tone_recording(self):
        self.assertTrue(shutil.which("ffmpeg"), "ffmpeg is needed")
        self.assertTrue((ROOT / ".venv" / "bin" / "python").exists(), "run install.sh first")
        os.environ["CALL_RECORDER_TEST_WHISPER"] = "1"
        folder = self.calls / "tone-test" / "2000-01-01_1200"
        folder.mkdir(parents=True)
        for name, freq in (("mic", 440), ("them", 660)):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            f"sine=frequency={freq}:duration=3", "-ar", "16000", "-ac", "1",
                            str(folder / f"{name}.flac")], check=True)
        r = subprocess.run([str(ROOT / "transcribe-call"), "--device", "cpu", "--model", "tiny.en",
                            "--", str(folder)], capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads((folder / "transcript.json").read_text())
        self.assertEqual((data["model"], data["device"]), ("tiny.en", "cpu"))
        self.assertEqual(set(data["tracks"]), {"mic", "them"})
        self.assertTrue((folder / "transcript.md").read_text().startswith("# Transcript: tone-test"))


if __name__ == "__main__":
    unittest.main()
