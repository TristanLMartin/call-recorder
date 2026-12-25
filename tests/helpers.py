"""Test helpers: an isolated environment and synthetic recordings.

Every test runs with its own temporary recordings folder, config file and runtime folder,
so it never touches a real installation. All transcripts here are made up.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MACOS = sys.platform == "darwin"
THEM_DEVICE = "system audio" if MACOS else "test_out.monitor"

FAKE_TOOLS = {
    # Fake pactl: two sources, one default input and one default output.
    "pactl": """\
        #!/usr/bin/env python3
        import os, sys, time
        a = sys.argv[1:]
        time.sleep(float(os.environ.get("CALL_RECORDER_TEST_PACTL_DELAY", "0")))
        if a == ["get-default-source"]:
            print("test_mic")
        elif a == ["get-default-sink"]:
            print("test_out")
        elif a[:3] == ["list", "short", "sources"]:
            print("1\\ttest_mic\\tmodule-test\\ts16le 1ch 16000Hz\\tIDLE")
            print("2\\ttest_out.monitor\\tmodule-test\\ts16le 2ch 48000Hz\\tIDLE")
        else:
            sys.exit(1)
        """,
    # Fake macOS capture helper: one microphone; streams a tone until it is told to stop.
    "call-capture": """\
        #!/usr/bin/env python3
        import math, os, signal, struct, sys, time
        a = sys.argv[1:]
        if a[0] == "--resolve-mic":
            time.sleep(float(os.environ.get("CALL_RECORDER_TEST_PACTL_DELAY", "0")))
            if a[1] not in ("", "test_mic"):
                sys.exit(f"call-capture: microphone {a[1]!r} not found")
            print("test_mic")
            sys.exit(0)
        mode = os.environ.get("CALL_RECORDER_TEST_CAPTURE", "")
        if mode == "denied":
            sys.exit("call-capture: macOS has not given permission for: Microphone.")
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: os._exit(0))
        recorder = int(a[a.index("--watch-pid") + 1])
        time.sleep(0.3 if mode != "never-ready" else 60)
        with open(a[a.index("--ready-file") + 1], "w") as f:
            f.write("test_mic\\n")
        tone = [int(8000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(1600)]
        block = b"".join(struct.pack("<hh", x, x) for x in tone)
        try:
            while True:
                os.kill(recorder, 0)
                os.write(1, block)
                time.sleep(0.1)
        except (BrokenPipeError, ProcessLookupError):
            os._exit(0)
        """,
    # Fake ffmpeg: writes placeholder output files. A recording runs until SIGINT or until
    # its -t limit, with time sped up 100x (so the 5 s check takes 0.05 s).
    "ffmpeg": """\
        #!/usr/bin/env python3
        import os, select, signal, sys, time
        a = sys.argv[1:]
        piped = "pipe:0" in a  # macOS: the audio comes from the capture helper
        outs = [x[5:] for i, x in enumerate(a) if x.startswith("file:") and (i == 0 or a[i - 1] != "-i")]
        if "volumedetect" in " ".join(a):
            print("[Parsed_volumedetect_0] max_volume: -20.0 dB", file=sys.stderr)
            sys.exit(0)
        for i, x in enumerate(a):  # like real ffmpeg: an output needs a format or a known extension
            if x.startswith("file:") and a[i - 1] != "-i" and not x.endswith((".flac", ".m4a")) \
                    and "-f" not in a[max(0, i - 3):i]:
                print(f"Unable to choose an output format for '{x}'", file=sys.stderr)
                sys.exit(1)
        for o in outs:
            with open(o, "wb") as f:
                f.write(b"placeholder, not audio")
        if ("pulse" in a or piped) and os.environ.get("CALL_RECORDER_TEST_FFMPEG_DIES"):
            sys.exit(1)
        if "pulse" in a or piped:
            limit = float(a[a.index("-t") + 1]) / 100 if "-t" in a else float("inf")
            signal.signal(signal.SIGINT, lambda *_: sys.exit(255))
            if piped and not os.read(0, 1):
                sys.exit(0)
            end = time.time() + limit
            while time.time() < end:
                if piped and select.select([0], [], [], 0)[0] and not os.read(0, 1 << 16):
                    break
                time.sleep(0.02)
        """,
    # Fake notify-send: notes the call instead of showing a notification.
    "notify-send": """\
        #!/usr/bin/env python3
        import os, sys
        with open(os.environ["FAKE_NOTIFY_LOG"], "a") as f:
            f.write(" ".join(sys.argv[1:]) + "\\n")
        """,
    # Fake osascript (macOS notifications).
    "osascript": """\
        #!/usr/bin/env python3
        import os, sys
        with open(os.environ["FAKE_NOTIFY_LOG"], "a") as f:
            f.write(" ".join(sys.argv[1:]) + "\\n")
        """,
    "ffprobe": """\
        #!/usr/bin/env python3
        import os
        log = os.environ.get("CALL_RECORDER_TEST_ENV_LOG")
        if log:
            with open(log, "a") as f:
                f.write(" ".join(sorted(os.environ)) + "\\n")
        print("3.0")
        """,
}


def make_fake_tools(bindir: Path) -> None:
    bindir.mkdir(parents=True, exist_ok=True)
    for name, body in FAKE_TOOLS.items():
        p = bindir / name
        p.write_text(textwrap.dedent(body))
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    os.environ["CALL_RECORDER_CAPTURE_HELPER"] = str(bindir / "call-capture")


def command_line(pid: int) -> bytes:
    """The arguments of a running process, NUL-separated. Raises OSError if it is gone."""
    import callstore
    return b"\0".join(callstore.proc_argv(pid))


def process_state(pid: int) -> str:
    """The state letter of a process, e.g. S, T (stopped) or Z (zombie); empty if it is gone."""
    if MACOS:
        return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1]
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return ""


def seg(speaker: str, words: list[tuple[str, float, float]]) -> dict:
    """A Whisper-like segment from (word, start, end) tuples."""
    ws = [{"word": w if i == 0 else " " + w, "start": s, "end": e, "probability": 0.9}
          for i, (w, s, e) in enumerate(words)]
    return {"speaker": speaker, "start": ws[0]["start"], "end": ws[-1]["end"],
            "text": "".join(w["word"] for w in ws).strip(), "avg_logprob": -0.2,
            "no_speech_prob": 0.01, "words": ws}


def timed(text: str, start: float, step: float = 0.3) -> list[tuple[str, float, float]]:
    return [(w, round(start + i * step, 3), round(start + i * step + step * 0.8, 3))
            for i, w in enumerate(text.split())]


# A short, obviously made-up conversation.
FAKE_MIC = [seg("Me", timed("Hello, this is a test call.", 0.5)),
            seg("Me", timed("Sure, the widgets ship on Tuesday.", 6.0))]
FAKE_THEM = [seg("Them", timed("Hi! Can you hear me okay?", 2.5)),
             seg("Them", timed("Great. When do the widgets ship?", 4.0))]


class IsolatedTest(unittest.TestCase):
    """Sets CALL_RECORDER_* and XDG_* to fresh temporary folders for each test."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="call-recorder-test-")).resolve()
        self._env = dict(os.environ)
        for k in list(os.environ):
            if k.startswith("CALL_RECORDER_"):
                del os.environ[k]
        os.environ["CALL_RECORDER_DIR"] = str(self.tmp / "calls")
        os.environ["CALL_RECORDER_CONFIG"] = str(self.tmp / "config.env")
        os.environ["XDG_CONFIG_HOME"] = str(self.tmp / "config")
        os.environ["XDG_RUNTIME_DIR"] = str(self.tmp / "run")
        import callstore
        self._run_user_base = callstore.RUN_USER_BASE
        callstore.RUN_USER_BASE = self.tmp / "no-run-user"  # never fall back to the real /run/user
        os.environ["CALL_RECORDER_NOTIFY"] = "0"
        os.environ["FAKE_NOTIFY_LOG"] = str(self.tmp / "notify.log")
        (self.tmp / "run").mkdir(mode=0o700)
        self.calls = self.tmp / "calls"

    def tearDown(self):
        import callstore
        callstore.RUN_USER_BASE = self._run_user_base
        os.environ.clear()
        os.environ.update(self._env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_recording(self, label="acme", stamp="2000-01-01_1200", with_=None, transcript=True,
                       mic=None, them=None) -> Path:
        """A recording folder with placeholder audio files and a synthetic transcript."""
        folder = self.calls / label / stamp
        folder.mkdir(parents=True)
        (folder / "mic.flac").write_bytes(b"placeholder, not audio")
        (folder / "them.flac").write_bytes(b"placeholder, not audio")
        (folder / "meta.json").write_text(json.dumps({"label": label, "with": with_}))
        if transcript:
            mic = FAKE_MIC if mic is None else mic
            them = FAKE_THEM if them is None else them
            segments = sorted(mic + them, key=lambda s: s["start"])
            (folder / "transcript.json").write_text(json.dumps({
                "recording": f"{label}/{stamp}", "model": "fake", "device": "cpu",
                "compute_type": "int8", "language": "en", "segments": segments,
                "tracks": {"mic": mic, "them": them}, "echo_removed": []}))
        return folder
