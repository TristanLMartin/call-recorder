"""Shared helpers: settings, finding recordings, names, transcripts and recorder state.

Standard library only, so call-view runs with the system python3.
Layout: $CALL_RECORDER_DIR/<label>/<YYYY-MM-DD_HHMM>/{mic.flac, them.flac, mix.m4a, meta.json, transcript.*}
"""
from __future__ import annotations

import ctypes
import datetime
import json
import os
import re
import secrets
import stat
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
MACOS = sys.platform == "darwin"
GENERIC_LABELS = {"unlabeled", "call", "calls", "test", "tests"}

# Turn building (also used by transcribe.py): join consecutive segments of the same speaker
# when the gap between them is at most TURN_GAP seconds, up to TURN_MAX seconds per turn.
TURN_GAP = 2.0
TURN_MAX = 90.0

# Names this tool gives folders. Anything else in the recordings folder is ignored.
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")
RECORDING_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}(\d{2})?(-\d{1,3})?$")

# Limits for the JSON files this tool reads.
MAX_META_BYTES = 1 << 20
MAX_TRANSCRIPT_BYTES = 16 << 20
MAX_SEGMENTS = 100_000

# Every setting, with its default. Environment variables override the config file.
DEFAULTS = {
    "CALL_RECORDER_DIR": "~/calls",
    "CALL_RECORDER_MIC": "",
    "CALL_RECORDER_THEM": "",
    "CALL_RECORDER_MAX_HOURS": "4",
    "CALL_RECORDER_NOTIFY": "1",
    "CALL_RECORDER_MODEL": "",
    "CALL_RECORDER_DEVICE": "auto",
    "CALL_RECORDER_COMPUTE_TYPE": "",
    "CALL_RECORDER_LANGUAGE": "en",
    "CALL_RECORDER_PROMPT": "Hello, everyone. Let's begin.",
    "CALL_RECORDER_VOICES": "1",
    "CALL_RECORDER_VOICE_MODEL": "",
    "CALL_RECORDER_VOICE_SEGMENTATION": "",
    "CALL_RECORDER_VOICE_SIMILARITY": "",
    "CALL_RECORDER_VOICE_COMMAND": "",
    "CALL_RECORDER_ME_NAME": "Me",
    "CALL_RECORDER_MCP_ALLOW_RECORD": "0",
    "CALL_RECORDER_TRANSCRIBE_WRAPPER": "",
}
_KEY = re.compile(r"^CALL_RECORDER_[A-Z_]+$")
# Control, format (zero-width, bidi), private-use, surrogate, unassigned, and line/paragraph
# separator characters, plus invisible "filler" letters and variation selectors.
_UNSAFE_CATEGORIES = {"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"}
_INVISIBLE = {0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810), 0x3164, 0xFFA0, 0x2800,
              0x16FE4, *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)}
# Environment variables that are never passed to programs this tool starts.
SECRET_WORDS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "PRIVATE")
_warned_config = False
RUN_USER_BASE = Path("/run/user")  # where systemd keeps per-user runtime folders


class SettingError(RuntimeError):
    pass


def config_path() -> Path:
    """The config file: $CALL_RECORDER_CONFIG, else $XDG_CONFIG_HOME/call-recorder/config.env."""
    explicit = os.environ.get("CALL_RECORDER_CONFIG")
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_absolute() else Path.home() / p  # never relative to the current folder
    base = os.environ.get("XDG_CONFIG_HOME", "")
    if not os.path.isabs(base):  # the XDG spec says relative values are to be ignored
        base = str(Path.home() / ".config")
    return Path(base) / "call-recorder" / "config.env"


def parse_config(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines. Comments go on their own line ('# ...'); everything after the
    first '=' is the value, so a '#' later on the line is part of the value. One pair of
    matching surrounding quotes is removed. Only CALL_RECORDER_* keys are read."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if not _KEY.match(key):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        out[key] = val
    return out


def settings() -> dict[str, str]:
    """Effective settings: defaults < config file < environment. The config file is used only
    if you own it and nobody else can write to it (it can name a command to run)."""
    global _warned_config
    out = dict(DEFAULTS)
    path = config_path()
    try:
        # Check and read the same open file, so it can't be swapped in between.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            folders_ok = all(p.stat().st_uid in (0, os.getuid())
                             and not (p.stat().st_mode & 0o022 and not p.stat().st_mode & stat.S_ISVTX)
                             for p in path.resolve().parents)
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022
                    or not folders_ok or st.st_size > MAX_META_BYTES):
                if not _warned_config:
                    print(f"call-recorder: ignoring {path}: it and the folders above it must be owned by "
                          "you (or root) and not writable by others", file=sys.stderr)
                    _warned_config = True
            else:
                out.update(parse_config(f.read().decode()))
    except (OSError, UnicodeDecodeError):
        pass
    for k in DEFAULTS:
        if k in os.environ:
            out[k] = os.environ[k]
    return out


def setting(key: str) -> str:
    val = settings()[key]
    return val if val != "" else DEFAULTS[key]


def flag(key: str) -> bool:
    return setting(key).strip().lower() in ("1", "true", "yes", "on")


def calls_dir() -> Path:
    """The recordings folder, absolute and with symlinks resolved. A relative setting is taken
    relative to your home folder (the same for the shell scripts and the MCP server)."""
    raw = setting("CALL_RECORDER_DIR")
    if "$" in raw:
        raise SettingError(f"CALL_RECORDER_DIR: variables such as $HOME are not expanded; use ~ ({raw})")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path.home() / p
    p = p.resolve()
    if p in (Path("/"), Path.home().resolve()):
        raise SettingError(f"CALL_RECORDER_DIR must be a folder of its own, not {p}")
    return p


def mac_temp_dir() -> str:
    """macOS: the private temporary folder of this user (/var/folders/.../T)."""
    return os.confstr(65537) or ""  # _CS_DARWIN_USER_TEMP_DIR


def add_homebrew_path() -> None:
    """macOS: apps start programs without Homebrew's folders on PATH; put them there."""
    path = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if MACOS:
        path = [p for p in ("/opt/homebrew/bin", "/usr/local/bin") if p not in path and os.path.isdir(p)] + path
        os.environ["PATH"] = os.pathsep.join(path)


def runtime_dir() -> Path:
    """Private per-user folder for the pid/state files: $XDG_RUNTIME_DIR/call-recorder, else
    /run/user/<uid>/call-recorder, else $TMPDIR/call-recorder-<uid> (on macOS, the user's own
    temporary folder whatever TMPDIR says, because apps and terminals can set it differently). Every program of this tool
    (terminal or MCP server) picks the same one. Created with mode 700; refused if someone
    else owns it."""
    base = os.environ.get("XDG_RUNTIME_DIR", "")
    if not os.path.isabs(base):
        run = RUN_USER_BASE / str(os.getuid())
        try:
            st = run.lstat()
            ok = stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077
        except OSError:
            ok = False
        base = str(run) if ok else ""
    if base:
        d = Path(base) / "call-recorder"
    else:
        tmp = mac_temp_dir() if MACOS else os.environ.get("TMPDIR", "")
        d = Path(tmp if os.path.isabs(tmp) else "/tmp") / f"call-recorder-{os.getuid()}"
    try:
        d.mkdir(mode=0o700, parents=False, exist_ok=True)
    except FileNotFoundError:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = d.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise SettingError(f"{d} is not a folder owned by this user; refusing to use it")
    if st.st_mode & 0o077:
        os.chmod(d, 0o700)
    return d


def pidfile() -> Path:
    return runtime_dir() / "recorder.pid"


def statefile() -> Path:
    return runtime_dir() / "recorder.folder"


def startedfile() -> Path:
    """Written by record-call once ffmpeg is confirmed to be recording."""
    return runtime_dir() / "recorder.started"


def read_small(path: Path, limit: int = 64 << 10) -> str:
    """The end of a small text file (a log), read without following symlinks or blocking."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return ""
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            return ""
        f.seek(max(0, st.st_size - limit))
        return f.read(limit).decode(errors="replace")


# ------------------------------------------------------------------ safe files
def _check_private_dir(d: Path) -> None:
    """A folder recordings live in: a real folder (not a symlink), owned by this user, and not
    writable by anyone else. Every folder above it must be owned by root or this user and not
    writable by others (unless sticky, like /tmp), so nobody can swap a folder on the way."""
    st = d.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise SettingError(f"{d} is not a folder (or is a symlink); refusing to use it")
    if st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise SettingError(f"{d} must be owned by you and not writable by others; refusing to use it")
    for parent in d.parents:
        parent_st = parent.stat()
        if parent_st.st_uid not in (0, os.getuid()) or (parent_st.st_mode & 0o022 and not parent_st.st_mode & stat.S_ISVTX):
            raise SettingError(f"{parent} (above {d}) can be changed by other users; refusing to use it")


def _make_private(d: Path) -> None:
    """Our own folders are readable by us only (also ones made by older versions or by hand)."""
    st = d.lstat()
    if st.st_uid == os.getuid() and stat.S_ISDIR(st.st_mode) and st.st_mode & 0o077:
        os.chmod(d, 0o700)


def new_recording(label: str | None, now: datetime.datetime | None = None) -> Path:
    """Create the folder for a new recording: <calls dir>/<label>/<YYYY-MM-DD_HHMM>, with the
    seconds (and if needed a counter) added when that name is taken. Returns its path."""
    root = calls_dir()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_private_dir(root)
    _make_private(root)
    label_dir = root / clean_label(label)
    try:
        label_dir.mkdir(mode=0o700)
    except FileExistsError:
        pass
    _check_private_dir(label_dir)
    _make_private(label_dir)
    now = now or datetime.datetime.now()
    base = now.strftime("%Y-%m-%d_%H%M")
    for name in [base, now.strftime("%Y-%m-%d_%H%M%S"), *(f"{now:%Y-%m-%d_%H%M%S}-{n}" for n in range(1, 100))]:
        try:
            (label_dir / name).mkdir(mode=0o700)  # fails if the name exists, even as a symlink
            return label_dir / name
        except FileExistsError:
            continue
    raise SettingError(f"cannot create a new folder in {label_dir}")


def write_private(path: Path, text: str) -> None:
    """Write a file readable by this user only, atomically. A symlink at `path` is replaced,
    never followed, so a planted link cannot redirect the write."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def open_private_log(path: Path):
    """Open a log file for writing without following a symlink or writing through a hard link
    planted at `path` (it is replaced by a new file instead)."""
    if path.is_symlink():
        path.unlink()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        st = os.fstat(fd)
        ok = stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
        if not ok:
            os.close(fd)
    except OSError:  # e.g. a FIFO with no reader
        ok = False
    if not ok:  # a FIFO, device, or hard link to another file: replace it with a new file
        path.unlink()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.ftruncate(fd, 0)
    return os.fdopen(fd, "w")


def read_json(path: Path, max_bytes: int):
    """Read a JSON file safely: a regular file only (no symlinks, FIFOs or devices), at most
    max_bytes. Raises ValueError for anything malformed, OSError if it can't be read."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path.name} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"{path.name} is too large")
        data = f.read(max_bytes + 1)
    try:
        return json.loads(data)
    except (ValueError, RecursionError, MemoryError) as e:
        raise ValueError(f"{path.name} is not valid JSON") from e


def clean_text(value, limit: int | None = None) -> str:
    """Text safe to print in a terminal or hand to an assistant: no control characters,
    escape codes, newlines, zero-width or bidi characters, or private-use characters."""
    s = "".join(" " if unicodedata.category(c) in _UNSAFE_CATEGORIES or ord(c) in _INVISIBLE
                or (c != " " and unicodedata.category(c) == "Zs") else c
                for c in str(value)).strip()
    return s[:limit] if limit else s


def clean_text_lines(text: str) -> str:
    """clean_text for each line of a multi-line text (tool output, logs); indentation is kept."""
    return "\n".join(clean_text("." + line)[1:].rstrip() for line in str(text).splitlines()).strip("\n")


# ------------------------------------------------------------------ labels and references
def clean_label(label: str | None) -> str:
    """Folder name for a label: lowercase ASCII letters, digits and . _ - only, starting with a
    letter or digit, at most 100 characters. Empty -> 'unlabeled'."""
    s = re.sub(r"[^a-z0-9._-]+", "-", (label or "").lower())
    s = re.sub(r"^[-._]+", "", s)[:100].rstrip("-")
    return s or "unlabeled"


def is_audio_file(p: Path) -> bool:
    """A real audio file of a recording: a regular file, not a symlink to somewhere else."""
    try:
        return stat.S_ISREG(p.lstat().st_mode)
    except OSError:
        return False


def _is_recording(r: Path) -> bool:
    return (RECORDING_RE.match(r.name) is not None and r.is_dir() and not r.is_symlink()
            and (is_audio_file(r / "mic.flac") or is_audio_file(r / "them.flac")))


def _subfolders(d: Path) -> list[Path]:
    try:
        return list(d.iterdir())
    except OSError:  # unreadable folder: skip it rather than fail everything
        return []


def _private_label_dir(d: Path) -> bool:
    try:
        _check_private_dir(d)
        return True
    except (SettingError, OSError):
        return False


def recordings(label: str | None = None) -> list[Path]:
    """All recording folders, oldest first (optionally only one label). Raises SettingError if
    the recordings folder could be changed by other users; skips label folders that could."""
    root = calls_dir()
    if not root.is_dir():
        return []
    _check_private_dir(root)
    labels = [root / clean_label(label)] if label else [p for p in _subfolders(root) if LABEL_RE.match(p.name)]
    out = [r for l in labels if l.is_dir() and _private_label_dir(l) for r in _subfolders(l) if _is_recording(r)]
    return sorted(out, key=lambda r: (r.name, r.parent.name))


def resolve(ref: str | None) -> Path:
    """Turn 'acme', 'acme/2000-01-01_1200', a full path, or None (latest) into a recording folder.

    The result is always exactly <calls dir>/<label>/<recording>, after following symlinks,
    with names this tool creates, and it contains mic.flac or them.flac.
    """
    root = calls_dir()
    if not ref:
        found = recordings()
        if not found:
            raise LookupError(f"no recordings in {root}")
        return found[-1]
    try:
        p = Path(ref).expanduser()
        if not p.is_absolute():
            parts = [x for x in ref.strip().strip("/").split("/") if x]
            if not parts or len(parts) > 2 or any(x in (".", "..") for x in parts):
                raise LookupError(f"not a recording: {clean_text(ref)!r} (use <label> or <label>/<date_time>)")
            if len(parts) == 1:
                found = recordings(parts[0])
                if not found:
                    raise LookupError(f"no recordings for '{clean_label(parts[0])}' in {root}")
                return found[-1]
            p = root / clean_label(parts[0]) / parts[1]
        p = p.resolve()
    except SettingError:
        raise
    except (RuntimeError, ValueError, OSError):
        raise LookupError(f"not a recording: {clean_text(ref)!r}") from None
    if (p.parent.parent != root or not LABEL_RE.match(p.parent.name) or not _is_recording(p)
            or not _private_label_dir(p.parent)):
        raise LookupError(f"{clean_text(ref)} is not a recording folder inside {root}")
    _check_private_dir(root)
    return p


def ref_of(folder: Path) -> str:
    """Short id for a recording: '<label>/<date_time>'."""
    return clean_text(f"{folder.parent.name}/{folder.name}")


# ------------------------------------------------------------------ names / metadata
def load_meta(folder: Path) -> dict:
    try:
        meta = read_json(folder / "meta.json", MAX_META_BYTES)
        return meta if isinstance(meta, dict) else {"label": folder.parent.name}
    except (OSError, ValueError):
        return {"label": folder.parent.name}


def save_meta(folder: Path, **changes) -> dict:
    meta = load_meta(folder)
    meta.update(changes)
    write_private(folder / "meta.json", json.dumps(meta, indent=2) + "\n")
    return meta


def display_label(folder: Path) -> str | None:
    """A display name from the label ('book-club' -> 'Book Club'), or None for generic labels."""
    label = clean_text(load_meta(folder).get("label") or folder.parent.name, 100)
    if label in GENERIC_LABELS:
        return None
    return " ".join(w.capitalize() for w in re.split(r"[-_\s]+", label) if w) or None


def names(folder: Path) -> dict[str, str]:
    """Display names: {'Me': ..., 'Them': ...}. Them = person's name, else label, else 'Them'."""
    meta = load_meta(folder)
    me = clean_text(meta.get("me") or "", 200) or clean_text(setting("CALL_RECORDER_ME_NAME"), 200)
    them = clean_text(meta.get("with") or "", 200) or display_label(folder) or "Them"
    return {"Me": me or "Me", "Them": them}


MAX_VOICES = 100


def voice_number(x) -> int | None:
    """x if it is a valid number of a voice on the 'them' track, else None."""
    return x if isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= MAX_VOICES else None


def voice_names(folder: Path) -> dict[int, str]:
    """The names given to numbered voices: {1: 'Alex', ...}. Voices without a name are left out."""
    saved = load_meta(folder).get("voices")
    out = {}
    for k, v in saved.items() if isinstance(saved, dict) else ():
        n = voice_number(int(k)) if isinstance(k, str) and re.fullmatch(r"[0-9]{1,3}", k) else None
        name = clean_text(v, 200) if isinstance(v, str) else ""
        if n and name:
            out[n] = name
    return out


def name_voices(folder: Path, given: dict[str, str]) -> dict[int, str]:
    """Save names for numbered voices ({'1': 'Alex'}; an empty name removes one) and put them in
    transcript.md. Raises ValueError for a voice the transcript doesn't have."""
    data = read_json(folder / "transcript.json", MAX_TRANSCRIPT_BYTES)
    known = sorted({s["voice"] for s in load_segments(folder) if voice_number(s.get("voice"))})
    now = voice_names(folder)
    for k, v in given.items():
        n = int(k) if re.fullmatch(r"[0-9]{1,3}", str(k)) else None
        if n not in known:
            have = f"it has {', '.join(map(str, known))}" if known else "its voices are not labeled"
            raise ValueError(f"no speaker {clean_text(k, 40)!r} in {ref_of(folder)} ({have})")
        now[n] = clean_text(v, 200)
    now = {n: name for n, name in sorted(now.items()) if name}
    save_meta(folder, voices={str(n): name for n, name in now.items()})
    write_private(folder / "transcript.md", markdown(folder, data))
    return now


# ------------------------------------------------------------------ transcripts
def hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def is_time(x) -> bool:
    """A plausible time in seconds (not a bool, NaN, infinity or an absurdly large number)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and -1e7 < x < 1e7


def parse_time(s: str | None) -> float | None:
    """'1:02:03', '12:30', '90' -> seconds. Raises ValueError on anything else."""
    if s in (None, ""):
        return None
    parts = str(s).strip().split(":")
    secs = 0.0
    try:
        if len(parts) > 3:
            raise ValueError
        for x in parts:
            secs = secs * 60 + float(x)
        if not is_time(secs):
            raise ValueError
    except ValueError:
        raise ValueError(f"not a time: {clean_text(s, 40)!r} (use hh:mm:ss, mm:ss or seconds)") from None
    return secs


def valid_segment(s) -> bool:
    return (isinstance(s, dict) and s.get("speaker") in ("Me", "Them") and isinstance(s.get("text"), str)
            and is_time(s.get("start")) and is_time(s.get("end")))


def load_segments(folder: Path) -> list[dict]:
    """The merged segments of transcript.json; malformed entries are skipped.
    Raises ValueError/OSError if the file itself is unreadable."""
    data = read_json(folder / "transcript.json", MAX_TRANSCRIPT_BYTES)
    segs = data.get("segments") if isinstance(data, dict) else None
    if isinstance(segs, list) and len(segs) > MAX_SEGMENTS:
        raise ValueError(f"transcript.json has more than {MAX_SEGMENTS} segments")
    return [s for s in segs if valid_segment(s)] if isinstance(segs, list) else []


def merge_turns(segments: list[dict]) -> list[dict]:
    """Join consecutive segments of one speaker into turns: [{speaker, start, end, text}]."""
    out: list[dict] = []
    parts: list[list[str]] = []
    for s in segments:
        if not s.get("text"):
            continue
        last = out[-1] if out else None
        voice = voice_number(s.get("voice"))
        if (last and last["speaker"] == s["speaker"] and last.get("voice") == voice
                and s["start"] - last["end"] <= TURN_GAP and s["end"] - last["start"] <= TURN_MAX):
            parts[-1].append(s["text"])
            last["end"] = max(last["end"], s["end"])
        else:
            out.append({"speaker": s["speaker"], "start": s["start"], "end": s["end"]})
            if voice:
                out[-1]["voice"] = voice
            parts.append([s["text"]])
    for t, p in zip(out, parts):
        t["text"] = " ".join(p)
    return out


def turns(folder: Path) -> list[dict]:
    """Merged conversation turns with display names: [{speaker, name, start, end, text}], plus
    'voice' (a number) when the people on the 'them' track were told apart.
    Text is cleaned (see clean_text), so it is safe to print."""
    nm, voices = names(folder), voice_names(folder)
    out = []
    for t in merge_turns(load_segments(folder)):
        n = t.get("voice")
        out.append({"speaker": t["speaker"], "name": voices.get(n, f"Speaker {n}") if n else nm[t["speaker"]],
                    "start": t["start"], "end": t["end"], "text": clean_text(t["text"])})
        if n:
            out[-1]["voice"] = n
    return out


def markdown(folder: Path, data: dict) -> str:
    """The text of transcript.md, from what is in transcript.json."""
    voices = voice_names(folder)
    segments = [s for s in data.get("segments", []) if valid_segment(s)]
    about = (f"_Whisper {clean_text(data.get('model'), 64)} on {clean_text(data.get('device'), 64)}. "
             "Me = mic.flac, Them = them.flac.")
    if any(voice_number(s.get("voice")) for s in segments):
        about += " The people on them.flac were told apart by a speaker model, which makes mistakes."
    out = [f"# Transcript: {clean_text(f'{folder.parent.name}/{folder.name}')}", "", about + "_", ""]
    for t in merge_turns(segments):
        n = t.get("voice")
        who = voices.get(n, f"Speaker {n}") if n else t["speaker"]
        out.append(f"[{hms(t['start'])}] {who}: {clean_text(t['text'])}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ state
# What programs started by this tool's MCP server (and ffprobe) get from the environment.
ENV_KEEP = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "NO_COLOR",
            "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "DBUS_SESSION_BUS_ADDRESS",
            "DISPLAY", "WAYLAND_DISPLAY", "PULSE_SERVER", "PULSE_SINK", "PULSE_SOURCE",
            "PIPEWIRE_REMOTE", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"}
ENV_PREFIXES = ("CALL_RECORDER_", "LC_", "HF_")


def without_secrets(env: dict[str, str]) -> dict[str, str]:
    """A copy of an environment without variables whose names look like secrets."""
    return {k: v for k, v in env.items() if not any(w in k.upper() for w in SECRET_WORDS)}


def child_env() -> dict[str, str]:
    """The reduced environment for helper programs: only what they need, no secrets."""
    return without_secrets({k: v for k, v in os.environ.items() if k in ENV_KEEP or k.startswith(ENV_PREFIXES)})


def duration(folder: Path) -> float | None:
    for f in ("mic.flac", "them.flac"):
        if is_audio_file(folder / f):
            try:
                r = subprocess.run(["ffprobe", "-v", "error", "-f", "flac", "-show_entries", "format=duration",
                                    "-of", "default=nw=1:nk=1", f"file:{folder / f}"],
                                   capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL,
                                   env=child_env())
                d = float(r.stdout.strip())
                return d if is_time(d) and d >= 0 else None
            except (ValueError, OSError, subprocess.TimeoutExpired):
                return None
    return None


def _mac_process(pid: int) -> tuple[int, str] | None:
    """macOS: (user id, start time) of a running process; None if it is gone or a zombie."""
    info = ctypes.create_string_buffer(136)  # struct proc_bsdinfo of <sys/proc_info.h>
    libc = ctypes.CDLL(None)
    if pid <= 0 or libc.proc_pidinfo(pid, 3, ctypes.c_uint64(0), info, len(info)) != len(info):  # PROC_PIDTBSDINFO
        return None
    status, uid = struct.unpack_from("=I", info, 4)[0], struct.unpack_from("=I", info, 20)[0]
    seconds, micros = struct.unpack_from("=QQ", info, 120)
    return None if status == 5 else (uid, f"{seconds}.{micros:06d}")  # 5: SZOMB


def _mac_argv(pid: int) -> list[bytes]:
    """macOS: the arguments of a process of this user (sysctl KERN_PROCARGS2). Raises OSError."""
    libc = ctypes.CDLL(None, use_errno=True)
    mib = (ctypes.c_int * 3)(1, 49, pid)  # CTL_KERN, KERN_PROCARGS2
    size = ctypes.c_size_t(os.sysconf("SC_ARG_MAX"))
    buf = ctypes.create_string_buffer(size.value)
    if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0 or size.value < 4:
        raise OSError(ctypes.get_errno(), "cannot read the process arguments")
    # int argc, the program's path, NUL padding, then argc arguments (then the environment).
    data = buf.raw[4:size.value]
    argc = struct.unpack_from("=i", buf.raw)[0]
    return data[data.index(b"\0"):].lstrip(b"\0").split(b"\0")[:argc] if b"\0" in data else []


def _mac_pids() -> list[int]:
    libc = ctypes.CDLL(None)
    buf = (ctypes.c_int * (libc.proc_listallpids(None, 0) + 100))()
    return [p for p in buf[:max(0, libc.proc_listallpids(buf, ctypes.sizeof(buf)))] if p > 0]


def proc_start_time(pid: int) -> str | None:
    """The kernel's start time of a process (field 22 of /proc/PID/stat), to detect pid reuse."""
    if MACOS:
        process = _mac_process(pid)
        return process[1] if process else None
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
        return data[data.rindex(")") + 2:].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def proc_uid(pid: int) -> int:
    """The user a process belongs to. Raises OSError if it is gone."""
    if MACOS:
        process = _mac_process(pid)
        if not process:
            raise ProcessLookupError(pid)
        return process[0]
    return os.stat(f"/proc/{pid}").st_uid


def proc_argv(pid: int) -> list[bytes]:
    """The command line of a process of this user. Raises OSError if it can't be read."""
    return _mac_argv(pid) if MACOS else Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")


def _pids() -> list[int]:
    return _mac_pids() if MACOS else [int(d.name) for d in Path("/proc").iterdir() if d.name.isdigit()]


def is_recorder(pid: int, start: str | None = None) -> bool:
    """True if pid is a running record-call script of this user (bash .../record-call ...),
    and, when given, started at `start` (so a reused pid is never mistaken for it)."""
    try:
        if proc_uid(pid) != os.getuid():
            return False
        argv = proc_argv(pid)
    except OSError:
        return False
    if len(argv) < 2 or os.path.basename(argv[0]) != b"bash" or not argv[1].endswith(b"/record-call"):
        return False
    return start is None or proc_start_time(pid) == start


def is_recording_ffmpeg(pid: int, start: str) -> bool:
    """True if pid is still the ffmpeg a recorder started (named "record-call (mic)")."""
    try:
        if proc_uid(pid) != os.getuid() or proc_start_time(pid) != start:
            return False
        return any(b"record-call (mic)" in a for a in proc_argv(pid))
    except OSError:
        return False


def _pid_and_start(path: Path) -> tuple[int, str | None]:
    fields = path.read_text().split()
    return int(fields[0]), (fields[1] if len(fields) > 1 else None)


def active_recording() -> Path | None:
    """The folder of the running recording, or None. Also reports an ffmpeg that is still
    recording after its recorder was killed (`call stop` stops it)."""
    try:
        pid, start = _pid_and_start(pidfile())
        alive = is_recorder(pid, start)
    except (OSError, ValueError, IndexError, SettingError):
        alive = False
    if not alive:
        try:
            ffpid, ffstart = _pid_and_start(runtime_dir() / "ffmpeg.pid")
            alive = ffstart is not None and is_recording_ffmpeg(ffpid, ffstart)
        except (OSError, ValueError, IndexError, SettingError):
            alive = False
    if not alive:
        return None
    try:
        # Reported even if it is in another recordings folder (e.g. a different
        # CALL_RECORDER_DIR), so it can always be seen and stopped.
        return Path(statefile().read_text().strip()).resolve()
    except (OSError, SettingError):
        return None


def transcribing() -> list[Path]:
    """Recording folders a transcribe.py process of this user is working on right now."""
    out = []
    for pid in _pids():
        try:
            if proc_uid(pid) != os.getuid():
                continue
            argv = proc_argv(pid)
        except OSError:
            continue
        if os.fsencode(TOOL_DIR / "transcribe.py") in argv:
            for a in argv:
                if a.startswith(b"/"):
                    p = Path(os.fsdecode(a))
                    if (p / "mic.flac").exists() or (p / "them.flac").exists():
                        out.append(p.resolve())
    return out


if __name__ == "__main__":
    # Used by the shell scripts:
    #   callstore.py get CALL_RECORDER_<NAME>   one effective setting
    #   callstore.py new-recording LABEL        create a new recording folder, print its path
    #   callstore.py runtime-dir                the private runtime folder
    # and by record-call on macOS, which has no /proc, flock or mv -T:
    #   callstore.py proc-start PID | is-recorder PID [START] | is-ffmpeg PID START
    #   callstore.py lock FD                    lock an inherited descriptor (exit 1 if it is taken)
    #   callstore.py rename FROM TO             replaces a symlink at TO, never follows it
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "get" and sys.argv[2] in DEFAULTS:
            print(setting(sys.argv[2]))
        elif len(sys.argv) == 3 and sys.argv[1] == "new-recording":
            print(new_recording(sys.argv[2]))
        elif sys.argv[1:] == ["calls-dir"]:
            print(calls_dir())
        elif sys.argv[1:] == ["runtime-dir"]:
            print(runtime_dir())
        elif len(sys.argv) == 3 and sys.argv[1] == "proc-start":
            print(proc_start_time(int(sys.argv[2])) or sys.exit(1))
        elif len(sys.argv) == 4 and sys.argv[1] == "is-recorder":
            sys.exit(not (sys.argv[2].isdigit() and is_recorder(int(sys.argv[2]), sys.argv[3] or None)))
        elif len(sys.argv) == 4 and sys.argv[1] == "is-ffmpeg":
            sys.exit(not (sys.argv[2].isdigit() and is_recording_ffmpeg(int(sys.argv[2]), sys.argv[3])))
        elif len(sys.argv) == 3 and sys.argv[1] == "lock":
            import fcntl
            try:
                fcntl.flock(int(sys.argv[2]), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(1)
        elif len(sys.argv) == 4 and sys.argv[1] == "rename":
            os.replace(sys.argv[2], sys.argv[3])
        else:
            sys.exit("usage: callstore.py get CALL_RECORDER_<NAME> | new-recording LABEL | calls-dir | runtime-dir")
    except (SettingError, OSError) as e:
        sys.exit(f"call-recorder: {e}")
