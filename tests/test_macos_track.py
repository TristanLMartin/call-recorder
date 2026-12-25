"""The macOS capture helper's timeline (gaps, device changes, clock drift), with made-up buffers.
Needs a Swift compiler; skipped elsewhere. No audio hardware or permission is used."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from helpers import MACOS, ROOT

CLT = "/Library/Developer/CommandLineTools"


def swift_env():
    """An environment in which swiftc runs (see install.sh), or None."""
    for env in (dict(os.environ), {**os.environ, "DEVELOPER_DIR": CLT}):
        try:
            if subprocess.run(["swiftc", "--version"], capture_output=True, env=env).returncode == 0:
                return env
        except OSError:
            return None
    return None


@unittest.skipUnless(MACOS, "macOS only")
class TrackTest(unittest.TestCase):
    def test_timeline(self):
        env = swift_env()
        if not env:
            self.skipTest("no Swift compiler")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "track-test"
            r = subprocess.run(["swiftc", "-swift-version", "5", "-O", str(ROOT / "macos/Track.swift"),
                                str(ROOT / "tests/macos/main.swift"), "-o", str(exe)],
                               capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
