"""Recording with the real ffmpeg: only the PulseAudio inputs are replaced by generated tones.

Catches problems the fake ffmpeg can't, such as output format or file handling. Skipped when
ffmpeg or ffprobe is not installed. No audio hardware is used.
"""
import os
import shutil
import subprocess
import textwrap
import time
import unittest
from pathlib import Path

from helpers import ROOT, IsolatedTest, make_fake_tools

REAL_FFMPEG = shutil.which("ffmpeg")
REAL_FFPROBE = shutil.which("ffprobe")

# A stand-in for ffmpeg that swaps each "-f pulse ... -i SOURCE" input for a real-time sine
# tone, then runs the real ffmpeg with everything else unchanged.
WRAPPER = """\
    #!/usr/bin/env python3
    import os, sys
    a, out, i = sys.argv[1:], [], 0
    while i < len(a):
        if a[i] == "-f" and a[i + 1] == "pulse":
            j = a.index("-i", i)
            out += ["-re", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000"]
            i = j + 2
        else:
            out.append(a[i])
            i += 1
    os.execv({real!r}, [{real!r}] + out)
    """


@unittest.skipUnless(REAL_FFMPEG and REAL_FFPROBE, "ffmpeg/ffprobe not installed")
class RealFfmpegTest(IsolatedTest):
    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin"
        make_fake_tools(bindir)  # fake pactl; the fake ffmpeg/ffprobe are replaced below
        (bindir / "ffprobe").unlink()
        (bindir / "ffprobe").symlink_to(REAL_FFPROBE)
        wrapper = bindir / "ffmpeg"
        wrapper.write_text(textwrap.dedent(WRAPPER).format(real=REAL_FFMPEG))
        wrapper.chmod(0o755)
        os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
        self.rundir = self.tmp / "run" / "call-recorder"

    def duration(self, path: Path) -> float:
        out = subprocess.run([REAL_FFPROBE, "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
        return float(out.stdout.strip() or 0)

    def test_check(self):
        r = subprocess.run([str(ROOT / "record-call"), "--check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("mic   peak", r.stdout)

    def test_record_and_stop(self):
        rec = subprocess.Popen([str(ROOT / "record-call"), "--", "real"], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)
        try:
            end = time.time() + 20
            while time.time() < end and not (self.rundir / "recorder.started").exists():
                time.sleep(0.1)
            self.assertTrue((self.rundir / "recorder.started").exists(), "recording did not start")
            time.sleep(2)
            stop = subprocess.run([str(ROOT / "record-call"), "stop"], capture_output=True, text=True, timeout=60)
            self.assertEqual(stop.returncode, 0, stop.stdout + stop.stderr)
            stdout, stderr = rec.communicate(timeout=60)
        finally:
            if rec.poll() is None:
                rec.kill()
                rec.communicate()
        self.assertEqual(rec.returncode, 0, stdout + stderr)
        (folder,) = self.calls.glob("real/*")
        for name in ("mic.flac", "them.flac", "mix.m4a"):
            self.assertGreater(self.duration(folder / name), 1.0, name)
            self.assertEqual((folder / name).stat().st_mode & 0o077, 0, name)
        self.assertFalse(list(folder.glob("verify-*.log")), "a track failed verification")


if __name__ == "__main__":
    unittest.main()
