"""Transcribe a record-call folder (mic.flac + them.flac) into transcript.md / transcript.json.

Run through the `transcribe-call` wrapper, which picks the venv and the CUDA libraries.
Everything runs locally with faster-whisper. Defaults come from the CALL_RECORDER_* settings
(see README.md); command-line options override them.
"""
from __future__ import annotations

import argparse
import bisect
import fcntl
import json
import os
import re
import stat
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

# No telemetry from the libraries this loads (also set by transcribe-call): Hugging Face's, and
# ONNX Runtime's, which faster-whisper uses for voice detection and which would otherwise send
# usage data to Microsoft. And no stored Hugging Face token with model downloads.
os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", ORT_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callstore as cs  # noqa: E402
import voices  # noqa: E402

TRACKS = (("mic", "Me"), ("them", "Them"))

# Echo handling: a matched run of words counts as one piece of speech heard on both tracks
# when the matching words start within this many seconds of each other.
ECHO_MAX_OFFSET = 1.5
# The copy that starts more than this much later than the other is the echo. Inside this
# window the "Me" copy is treated as the echo, because the usual case is the call playing
# through speakers into the mic (and the monitor track hears it before the speakers do).
ECHO_TIE_WINDOW = 0.15
# A match whose copies start more than ECHO_CLOSE_OFFSET apart only counts when it covers at
# least ECHO_FAR_SHARE of the echo copy's words (otherwise it is probably a repeated phrase).
ECHO_CLOSE_OFFSET = 0.5
ECHO_FAR_SHARE = 0.6
# Drop a whole segment when at least this share of its words are echo.
ECHO_DROP_SHARE = 0.6
# Below that, strip runs of echoed words this long or longer and keep the rest.
ECHO_MIN_RUN = 3
# In a mostly-echo segment, keep genuine runs of at least this many words.
KEEP_MIN_RUN = 4
# Segments longer than this (seconds) are never compared for echo.
MAX_ECHO_SEGMENT = 120.0
# At most this many segment pairs are compared (real calls need far fewer).
MAX_ECHO_COMPARISONS = 200_000
# Limits for Whisper output read back from transcript.json (--reuse).
MAX_SEGMENTS_PER_TRACK = 50_000
MAX_WORDS_PER_SEGMENT = 2_000

# Whisper can glue short utterances separated by long pauses into one segment (e.g. two
# one-word replies spread over a long stretch while the other person talks). Split segments
# wherever the gap between two words is longer than this, so each piece lands at the right time.
SPLIT_GAP = 1.0
# Crosstalk: a segment of mine can keep going after they start talking. Cut it where the other
# speaker starts a line of at least this many words, so the chat shows the real order. Shorter
# lines ("Yeah.", "Mm-hmm.") don't cut, or every backchannel would chop up the speaker's line.
INTERJECT_MIN_WORDS = 3

# transcript.md turns use the same rules as everything else (callstore.TURN_GAP / TURN_MAX).
hms = cs.hms
build_turns = cs.merge_turns


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def norm(word: str) -> str:
    return re.sub(r"[^\w']+", "", word.lower())


# ------------------------------------------------------------------ model
def default_model(device: str, language: str | None) -> str:
    """large-v3 on a GPU; on the CPU medium.en for English, the multilingual medium otherwise."""
    if device == "cuda":
        return "large-v3"
    return "medium.en" if language == "en" else "medium"


def is_model_folder(name: str) -> bool:
    """A model given as a folder: an absolute path, or one starting with ./, ../ or ~. Anything
    else (medium.en, org/model-name) is a Hugging Face model id, so a folder that happens to
    have that name in the current directory is never loaded by accident."""
    return name.startswith(("/", "./", "../", "~")) and os.path.isdir(os.path.expanduser(name))


def model_path(name: str) -> str:
    """Local folder of a model. The Hugging Face cache is used without contacting the network;
    the model is downloaded only when it is not there yet."""
    if is_model_folder(name):
        return os.path.expanduser(name)
    from faster_whisper.utils import download_model

    try:
        return download_model(name, local_files_only=True)
    except Exception:
        if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
            sys.exit(f"transcribe-call: model {name} is not downloaded yet, and HF_HUB_OFFLINE is set")
        log(f"Downloading Whisper model {name} from Hugging Face (first use only; no account or token needed)...")
        try:
            return download_model(name)
        except Exception as e:
            sys.exit(f"transcribe-call: cannot download model {name} ({type(e).__name__}); "
                     "check the network connection and the model name")


def load_model(args, language: str | None, force_cpu: bool = False):
    import ctranslate2
    from faster_whisper import WhisperModel

    cuda = (not force_cpu and args.device in ("auto", "cuda")
            and ctranslate2.get_cuda_device_count() > 0)
    if args.device == "cuda" and not cuda:
        sys.exit("transcribe-call: --device cuda requested but no CUDA GPU is usable")
    device = "cuda" if cuda else "cpu"
    model = args.model or default_model(device, language)
    compute = (args.compute_type if not force_cpu else None) or ("float16" if cuda else "int8")
    log(f"Loading Whisper model {model} on {device} ({compute})...")
    path = model_path(model)
    try:
        return WhisperModel(path, device=device, compute_type=compute), model, device, compute
    except Exception as e:  # e.g. CUDA libraries missing: fall back to CPU
        if device != "cuda" or args.device == "cuda":
            raise
        log(f"CUDA failed ({e}); falling back to the CPU.")
        return load_model(args, language, force_cpu=True)


def load_audio(path: Path):
    """Decode to mono 16 kHz float32 with the system ffmpeg (avoids PyAV version issues)."""
    import subprocess

    import numpy as np

    # Never decode more than a recording can be long (plus a margin): a small crafted file
    # could otherwise decompress to many gigabytes.
    try:
        max_seconds = float(cs.setting("CALL_RECORDER_MAX_HOURS")) * 3600 + 600
    except ValueError:
        max_seconds = 4 * 3600 + 600
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "flac", "-i", f"file:{path}",
         "-t", f"{max_seconds:.0f}", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, stdin=subprocess.DEVNULL,
    )
    if r.returncode != 0:
        sys.exit(f"transcribe-call: cannot decode {path.name}: {r.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(r.stdout, dtype=np.float32)


def transcribe_track(model, path: Path, speaker: str, language: str | None, prompt: str = "") -> list[dict]:
    segments, info = model.transcribe(
        load_audio(path),
        language=language,
        word_timestamps=True,
        # faster-whisper's default VAD settings. Don't shorten min_silence_duration_ms: much
        # shorter values cut speech into many tiny chunks and can silently drop clear speech.
        vad_filter=True,
        # A punctuated prompt makes large-v3 keep punctuation/capitals; conditioning on the
        # previous window carries that style forward past the first 30 s.
        initial_prompt=prompt or None,
        condition_on_previous_text=True,
        hallucination_silence_threshold=2.0,  # skip made-up text in long silences / loops
        beam_size=5,
    )
    out = []
    t0 = time.time()
    for s in segments:
        words = [
            {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3), "probability": round(w.probability, 3)}
            for w in (s.words or [])
        ]
        out.append(
            {
                "speaker": speaker,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text.strip(),
                "avg_logprob": round(s.avg_logprob, 3),
                "no_speech_prob": round(s.no_speech_prob, 3),
                "words": words,
            }
        )
        print(f"\r  {speaker}: {hms(s.end)} / {hms(info.duration)}", end="", file=sys.stderr, flush=True)
    print(f"\r  {speaker}: {len(out)} segments in {time.time() - t0:.0f}s" + " " * 20, file=sys.stderr)
    return out


# ------------------------------------------------------------------ echo / bleed removal
def find_echo(me: list[dict], them: list[dict]) -> int:
    """Mark words that are the same speech heard on both tracks, on the copy that is the echo.

    Sets seg["echo_words"] (word indices) on the losing segment. Returns pairs matched.
    """
    pairs = comparisons = 0
    # Only segments close in time can match: sort theirs by start and look at a window.
    # Whisper segments are at most ~30 s long; longer ones (never real) are not matched.
    them = sorted((t for t in them if t["end"] - t["start"] <= MAX_ECHO_SEGMENT), key=lambda t: t["start"])
    starts = [t["start"] for t in them]
    for m in me:
        if m["end"] - m["start"] > MAX_ECHO_SEGMENT:
            continue
        lo = bisect.bisect_left(starts, m["start"] - ECHO_MAX_OFFSET - MAX_ECHO_SEGMENT)
        hi = bisect.bisect_right(starts, m["end"] + ECHO_MAX_OFFSET)
        for t in them[lo:hi]:
            if t["start"] > m["end"] + ECHO_MAX_OFFSET or t["end"] < m["start"] - ECHO_MAX_OFFSET:
                continue
            mw = [norm(w["word"]) for w in m["words"]]
            tw = [norm(w["word"]) for w in t["words"]]
            if not mw or not tw:
                continue
            comparisons += 1
            if comparisons > MAX_ECHO_COMPARISONS:
                log("Echo check stopped early: too many overlapping segments.")
                return pairs
            sm = SequenceMatcher(None, mw, tw, autojunk=False)
            blocks = [b for b in sm.get_matching_blocks() if b.size]
            # Only matches that happen at (nearly) the same time count.
            blocks = [b for b in blocks if abs(m["words"][b.a]["start"] - t["words"][b.b]["start"]) <= ECHO_MAX_OFFSET]
            whole = sum(b.size for b in blocks) == len(mw) == len(tw)  # e.g. "Yeah." heard on both tracks
            if not whole:
                # An echo repeats a run of consecutive words. Single words that happen to match
                # ("I", "the") while two people talk over each other are not an echo.
                if not blocks or max(b.size for b in blocks) < ECHO_MIN_RUN:
                    continue
                blocks = [b for b in blocks if b.size >= 2]
            matched = sum(b.size for b in blocks)
            first = max(blocks, key=lambda b: b.size)
            t_me = m["words"][first.a]["start"]
            t_them = t["words"][first.b]["start"]
            if t_them <= t_me + ECHO_TIE_WINDOW:
                loser, idx = m, [i for b in blocks for i in range(b.a, b.a + b.size)]
            else:
                loser, idx = t, [i for b in blocks for i in range(b.b, b.b + b.size)]
            # Far apart in time, a few shared words are more likely a reply that repeats the
            # question ("When do the widgets ship?" / "The widgets ship on Tuesday") than an echo.
            if (not whole and abs(t_them - t_me) > ECHO_CLOSE_OFFSET
                    and matched < ECHO_FAR_SHARE * len(loser["words"])):
                continue
            loser.setdefault("echo_words", set()).update(idx)
            pairs += 1
    return pairs


def apply_echo(segments: list[dict]) -> list[dict]:
    """Return the segments to keep after echo removal; annotate what was dropped/stripped.

    Echoed words are removed in runs. A segment that is mostly echo keeps only runs of
    >= KEEP_MIN_RUN genuine words (real speech that Whisper put in the same segment as the
    echo); a segment that is mostly genuine loses only echo runs of >= ECHO_MIN_RUN words.
    """
    kept = []
    for s in segments:
        echo = set(s.pop("echo_words", set()))
        if not echo:
            kept.append(s)
            continue
        n = len(s["words"])
        mostly_echo = len(echo) / max(1, n) >= ECHO_DROP_SHARE
        # runs of consecutive indices with the same echo flag
        runs, i = [], 0
        while i < n:
            j = i
            while j < n and ((j in echo) == (i in echo)):
                j += 1
            runs.append((i in echo, list(range(i, j))))
            i = j
        if mostly_echo:
            keep = {k for is_echo, r in runs if not is_echo and len(r) >= KEEP_MIN_RUN for k in r}
        else:
            keep = set(range(n)) - {k for is_echo, r in runs if is_echo and len(r) >= ECHO_MIN_RUN for k in r}
        if len(keep) == n:
            kept.append(s)
            continue
        if not keep:
            s["dropped_as_echo"] = True
            continue
        words = [w for k, w in enumerate(s["words"]) if k in keep]
        s["echo_stripped"] = "".join(w["word"] for k, w in enumerate(s["words"]) if k not in keep).strip()
        s["text"] = "".join(w["word"] for w in words).strip()
        s["start"], s["end"] = words[0]["start"], words[-1]["end"]
        kept.append(s)
    return kept


def split_segments(segments: list[dict], cut_here) -> list[dict]:
    """Split each segment between words prev and w wherever cut_here(prev, w) is true."""
    out = []
    for s in segments:
        words = s.get("words") or []
        if len(words) < 2:
            out.append(s)
            continue
        pieces, cur = [], [words[0]]
        for w in words[1:]:
            if cut_here(cur[-1], w):
                pieces.append(cur)
                cur = []
            cur.append(w)
        pieces.append(cur)
        if len(pieces) == 1:
            out.append(s)
            continue
        for ws in pieces:
            piece = {k: v for k, v in s.items() if k not in ("words", "text", "start", "end")}
            piece.update(start=ws[0]["start"], end=ws[-1]["end"],
                         text="".join(w["word"] for w in ws).strip(), words=ws)
            out.append(piece)
    return out


def split_by_gaps(segments: list[dict]) -> list[dict]:
    return split_segments(segments, lambda prev, w: w["start"] - prev["end"] > SPLIT_GAP)


def split_at_interjections(segments: list[dict], other: list[dict]) -> list[dict]:
    """Cut segments where the other speaker starts a real line (crosstalk).

    The cut goes at the natural break (punctuation or a pause of 0.3 s+) closest to the moment
    they start, within 0.5 s before to 1.5 s after it, and every piece keeps at least 2 words,
    so sentences aren't chopped mid-phrase. No natural break nearby: no cut.
    """
    starts = sorted(o["start"] for o in other if len(o.get("words") or []) >= INTERJECT_MIN_WORDS)
    out = []
    for s in segments:
        words = s.get("words") or []
        word_starts = [w["start"] for w in words]  # in time order, as Whisper gives them
        cuts: set[int] = set()
        lo = bisect.bisect_right(starts, words[0]["start"]) if words else 0
        for c in starts[lo:]:
            if not words or c >= words[-1]["start"]:
                break
            best = None
            # Only words that start near c can be a cut point; look at those alone.
            first = max(2, bisect.bisect_left(word_starts, c - 0.5))
            last = min(len(words) - 1, bisect.bisect_right(word_starts, c + 1.5))
            for i in range(first, last):  # cut before words[i]; both sides keep 2+ words
                prev, w = words[i - 1], words[i]
                if not (c - 0.5 <= w["start"] <= c + 1.5):
                    continue
                if prev["word"].rstrip().endswith((".", "?", "!", ",")) or w["start"] - prev["end"] >= 0.3:
                    d = abs(w["start"] - c)
                    if best is None or d < best[0]:
                        best = (d, i)
            if best:
                cuts.add(best[1])
        keep, last = [], 0
        for i in sorted(cuts):
            if i - last >= 2 and len(words) - i >= 2:
                keep.append(i)
                last = i
        cut_ids = {id(words[i]) for i in keep}
        out += split_segments([s], lambda prev, w: id(w) in cut_ids) if keep else [s]
    return out


# ------------------------------------------------------------------ output
def lock_folder(folder: Path):
    """One transcription per recording at a time. Returns the open lock file (keep it open)."""
    try:
        fd = os.open(folder / ".transcribe.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as e:
        sys.exit(f"transcribe-call: cannot create the lock file in {folder.name}: {e}")
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        sys.exit(f"transcribe-call: {folder.name}/.transcribe.lock is not a regular file")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"transcribe-call: {folder.name} is already being transcribed")
    return fd


def normalize_tracks(raw) -> dict[str, list[dict]]:
    """Whisper output per track, checked and cleaned: known fields only, numeric times, text
    without control or invisible characters, and the speaker taken from the track name.
    Raises ValueError if the structure is wrong."""
    if not isinstance(raw, dict) or not set(raw) <= {name for name, _ in TRACKS}:
        raise ValueError("tracks must be an object with 'mic' and/or 'them'")
    out: dict[str, list[dict]] = {}
    for name, speaker in TRACKS:
        segs = raw.get(name, [])
        if not isinstance(segs, list):
            raise ValueError(f"tracks.{name} must be a list")
        if len(segs) > MAX_SEGMENTS_PER_TRACK:
            raise ValueError(f"tracks.{name} has more than {MAX_SEGMENTS_PER_TRACK} segments")
        clean = []
        for s in segs:
            if not (isinstance(s, dict) and cs.is_time(s.get("start")) and cs.is_time(s.get("end"))
                    and isinstance(s.get("text", ""), str) and isinstance(s.get("words", []), list)):
                raise ValueError(f"malformed segment in tracks.{name}")
            if len(s.get("words", [])) > MAX_WORDS_PER_SEGMENT:
                raise ValueError(f"a segment in tracks.{name} has more than {MAX_WORDS_PER_SEGMENT} words")
            words = []
            for w in s.get("words", []):
                if not (isinstance(w, dict) and isinstance(w.get("word"), str)
                        and cs.is_time(w.get("start")) and cs.is_time(w.get("end"))):
                    raise ValueError(f"malformed word in tracks.{name}")
                p = w.get("probability", 1.0)
                text = cs.clean_text(w["word"])  # Whisper words carry their leading space: keep it
                words.append({"word": " " + text if text and w["word"][:1].isspace() else text,
                              "start": w["start"], "end": w["end"],
                              "probability": p if cs.is_time(p) else 1.0})
            seg = {"speaker": speaker, "start": s["start"], "end": s["end"],
                   "text": cs.clean_text(s.get("text", "")), "words": words}
            for k in ("avg_logprob", "no_speech_prob"):
                if cs.is_time(s.get(k)):
                    seg[k] = s[k]
            clean.append(seg)
        out[name] = clean
    return out


# A segment in which Whisper gives every word a probability below this is dropped: these are
# almost always made-up repeats over silence or noise.
MIN_WORD_PROBABILITY = 0.05


def drop_unlikely(segments: list[dict]) -> list[dict]:
    return [s for s in segments
            if not s["words"] or any(w["probability"] >= MIN_WORD_PROBABILITY for w in s["words"])]


def main() -> None:
    p = argparse.ArgumentParser(prog="transcribe-call", description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path, help="a folder made by record-call (contains mic.flac / them.flac)")
    p.add_argument("--model", default=cs.setting("CALL_RECORDER_MODEL") or None,
                   help="Whisper model (default: CALL_RECORDER_MODEL, else large-v3 on a CUDA GPU, "
                        "else medium.en, or medium for other languages)")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default=cs.setting("CALL_RECORDER_DEVICE"),
                   help="where to run Whisper (default: CALL_RECORDER_DEVICE, else auto)")
    p.add_argument("--compute-type", default=cs.setting("CALL_RECORDER_COMPUTE_TYPE") or None,
                   help="CTranslate2 compute type (default: CALL_RECORDER_COMPUTE_TYPE, else float16 on GPU, "
                        "int8 on CPU)")
    p.add_argument("--language", default=cs.setting("CALL_RECORDER_LANGUAGE"),
                   help="spoken language code, or 'auto' to detect (default: CALL_RECORDER_LANGUAGE, else en)")
    p.add_argument("--prompt", default=cs.setting("CALL_RECORDER_PROMPT"),
                   help="initial text that sets Whisper's punctuation style (default: CALL_RECORDER_PROMPT)")
    p.add_argument("--keep-echo", action="store_true", help="don't remove speech duplicated across tracks")
    p.add_argument("--reuse", action="store_true",
                   help="rebuild transcript.md/json from the Whisper output already in transcript.json "
                        "(no re-transcription; picks up changes to merging/echo rules)")
    p.add_argument("--voices", type=int, metavar="N",
                   help="how many people are on the 'them' track, if you know (default: work it out)")
    p.add_argument("--no-voices", action="store_true",
                   help="don't tell the people on the 'them' track apart (default: CALL_RECORDER_VOICES)")
    p.add_argument("--relabel", action="store_true",
                   help="like --reuse, but tell the voices apart again (for example with another "
                        "CALL_RECORDER_VOICE_MODEL)")
    args = p.parse_args()
    if args.voices is not None and not 1 <= args.voices <= cs.MAX_VOICES:
        sys.exit(f"transcribe-call: --voices must be between 1 and {cs.MAX_VOICES}")
    if args.no_voices and (args.relabel or args.voices):
        sys.exit("transcribe-call: --no-voices cannot be combined with --relabel or --voices")
    if args.reuse and args.voices:
        sys.exit("transcribe-call: use --relabel instead of --reuse to tell the voices apart again")
    args.reuse = args.reuse or args.relabel

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"transcribe-call: no such folder: {folder}")
    tracks = [(name, spk, folder / f"{name}.flac") for name, spk in TRACKS]
    # Only real files: a symlink named mic.flac could point at audio outside the recording.
    present = [(n, s, f) for n, s, f in tracks if cs.is_audio_file(f) and f.stat().st_size > 0]
    if not present and not args.reuse:
        sys.exit(f"transcribe-call: no mic.flac or them.flac in {folder}")
    if not args.reuse:
        present_paths = {path for *_, path in present}
        for _name, _speaker, path in tracks:
            if path not in present_paths:
                log(f"warning: {path.name} missing or empty; transcribing the other track only")

    language = None if args.language == "auto" else args.language
    if args.device not in ("auto", "cuda", "cpu"):
        sys.exit(f"transcribe-call: device must be auto, cuda or cpu (got {args.device!r})")
    lock = lock_folder(folder)  # noqa: F841 (held until the process exits)
    found = previous_voices(folder)
    if args.reuse:
        try:
            old = cs.read_json(folder / "transcript.json", cs.MAX_TRANSCRIPT_BYTES)
            raw = normalize_tracks(old["tracks"])
            model_name, device, compute = (cs.clean_text(old[k], 64) for k in ("model", "device", "compute_type"))
            language = old.get("language")
            language = None if language == "auto" or not isinstance(language, str) else cs.clean_text(language, 16)
        except (OSError, ValueError, KeyError, TypeError) as e:
            sys.exit(f"transcribe-call: --reuse needs a valid transcript.json in {folder} ({e})")
        log(f"Rebuilding from the saved {model_name} output (no re-transcription)...")
    else:
        if language and language != "en" and (args.model or "").endswith(".en"):
            sys.exit("transcribe-call: an English-only (.en) model can't transcribe other languages")
        model, model_name, device, compute = load_model(args, language)
        if model_name.endswith(".en") and language is None:
            language = "en"
        raw = {}
        for name, speaker, path in present:
            log(f"Transcribing {path.name} ({speaker})...")
            try:
                raw[name] = transcribe_track(model, path, speaker, language, args.prompt)
            except RuntimeError as e:
                # Missing CUDA libraries often show up only here, at the first real GPU work.
                if device != "cuda" or args.device == "cuda" or raw:
                    raise
                log(f"CUDA failed ({e}); falling back to the CPU.")
                model, model_name, device, compute = load_model(args, language, force_cpu=True)
                raw[name] = transcribe_track(model, path, speaker, language, args.prompt)

    raw = normalize_tracks(raw)
    about = {"model": model_name, "device": device, "compute_type": compute, "language": language or "auto"}
    keep_previous(folder)
    wanted = args.relabel or args.voices or (
        not args.reuse and not args.no_voices and cs.setting("CALL_RECORDER_VOICES").strip() not in ("", "0"))
    audio = folder / "them.flac"
    if not wanted:
        # A rebuild keeps the labels it has; a new transcription without labels drops them.
        write_transcript(folder, about, raw, args.keep_echo, found if args.reuse and not args.no_voices else None)
        return
    if not raw.get("them") or not cs.is_audio_file(audio):
        if args.relabel:
            sys.exit(f"transcribe-call: no speech on them.flac to label in {folder}")
        write_transcript(folder, about, raw, args.keep_echo, None)
        return
    if not args.relabel:  # save the transcript first: labeling takes a while and can fail
        write_transcript(folder, about, raw, args.keep_echo, found)
    log("Telling the voices on them.flac apart...")
    t0 = time.time()
    try:
        found = voices.find_voices(load_audio(audio), args.voices, found["turns"] if found else [])
    except Exception as e:
        why = str(e) if isinstance(e, voices.VoiceError) else f"{type(e).__name__}: {e}"
        if args.relabel:
            sys.exit(f"transcribe-call: could not tell the voices apart: {why}")
        log(f"warning: could not tell the voices apart, so {'the labels are from the last time' if found else 'they are all Them'}: {why}")
        return
    people = {number for *_, number in found["turns"]}
    log(f"  {len(people) or 'no'} voice(s) in {time.time() - t0:.0f}s ({found['model']})")
    write_transcript(folder, about, raw, args.keep_echo, found)
    if len(people) > 1:
        ref = cs.ref_of(folder)
        log(f"To name them: call view {ref} --speaker 1=NAME --speaker 2=NAME\n"
            f"Wrong number of people? call transcribe --relabel --voices N {ref}")


def previous_voices(folder: Path) -> dict | None:
    """The voices found the last time, from transcript.json."""
    try:
        return voices.clean_voices(cs.read_json(folder / "transcript.json", cs.MAX_TRANSCRIPT_BYTES).get("voices"))
    except (OSError, ValueError, AttributeError):
        return None


def keep_previous(folder: Path) -> None:
    old_json = folder / "transcript.json"
    if cs.is_audio_file(old_json):  # a regular file (not a link): keep a copy of it
        try:
            fd = os.open(old_json, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as f:
                if os.fstat(f.fileno()).st_size <= cs.MAX_TRANSCRIPT_BYTES:
                    cs.write_private(folder / "transcript.prev.json", f.read(cs.MAX_TRANSCRIPT_BYTES).decode(errors="replace"))
                else:
                    log("warning: the previous transcript.json is too large to keep a copy of")
        except OSError as e:
            log(f"warning: could not keep the previous transcript ({e.strerror})")


def write_transcript(folder: Path, about: dict, raw: dict, keep_echo: bool, found: dict | None) -> None:
    """Merge the two tracks and write transcript.md and transcript.json."""
    me = drop_unlikely([dict(s) for s in raw.get("mic", [])])
    them = drop_unlikely([dict(s) for s in raw.get("them", [])])
    pairs = 0 if keep_echo else find_echo(me, them)
    me_kept, them_kept = apply_echo(me), apply_echo(them)
    removed = [s for s in me + them if s.get("dropped_as_echo") or s.get("echo_stripped")]
    if removed:
        log(f"Echo/bleed: dropped {sum(1 for s in removed if s.get('dropped_as_echo'))} segment(s), "
            f"trimmed {sum(1 for s in removed if s.get('echo_stripped'))} ({pairs} duplicate pair(s))")

    me_split, them_split = split_by_gaps(me_kept), split_by_gaps(them_kept)
    if found:
        them_split = voices.label_words(them_split, found["turns"])
    me_split, them_split = (split_at_interjections(me_split, them_split),
                            split_at_interjections(them_split, me_split))
    merged = sorted(me_split + them_split,
                    key=lambda s: (s["start"], s["speaker"] != "Them"))
    data = {
        "recording": cs.clean_text(f"{folder.parent.name}/{folder.name}"),
        **about,
        "segments": merged,  # kept segments merged by start time (what transcript.md is built from)
        "tracks": raw,  # Whisper segments per track (cleaned, before echo removal and merging)
        "echo_removed": [
            {k: v for k, v in s.items() if k != "words"} for s in removed
        ],
    }
    if found:
        data["voices"] = found  # who speaks when on them.flac: [start, end, number]
    cs.write_private(folder / "transcript.md", cs.markdown(folder, data))
    cs.write_private(folder / "transcript.json", json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    log(f"Wrote {cs.clean_text(folder / 'transcript.md')} and transcript.json ({len(build_turns(merged))} lines)")


if __name__ == "__main__":
    main()
