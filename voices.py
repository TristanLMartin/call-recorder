"""Voice labeling: which of the people on the "them" track says each word.

find_voices() runs a speaker model and returns who speaks when; label_words() puts that on
Whisper's words. Everything runs locally. The models are settings, so a better one can be used
without changing this file:

  CALL_RECORDER_VOICE_MODEL, CALL_RECORDER_VOICE_SEGMENTATION   another ONNX model for sherpa-onnx
  CALL_RECORDER_VOICE_COMMAND                                   any other program that prints RTTM
"""
from __future__ import annotations

import bisect
import math
import os
import shlex
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import callstore as cs

# Built-in models: files in public Hugging Face repositories, pinned to one revision.
SEGMENTATION_MODELS = {
    "pyannote-3.0": ("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "model.onnx",
                     "9403a6902bb58e3d5ae8c7e77c3422de279db2e0"),
}
_EMBEDDINGS = ("csukuangfj/speaker-embedding-models", "7829dca2f727a909e19d85983779c16db91a8f98")
VOICE_MODELS = {
    "titanet-small": (_EMBEDDINGS[0], "nemo_en_titanet_small.onnx", _EMBEDDINGS[1]),
    "titanet-large": (_EMBEDDINGS[0], "nemo_en_titanet_large.onnx", _EMBEDDINGS[1]),
    "wespeaker-resnet34": (_EMBEDDINGS[0], "wespeaker_en_voxceleb_resnet34_LM.onnx", _EMBEDDINGS[1]),
    "wespeaker-resnet221": (_EMBEDDINGS[0], "wespeaker_en_voxceleb_resnet221_LM.onnx", _EMBEDDINGS[1]),
}
DEFAULT_SEGMENTATION = "pyannote-3.0"
DEFAULT_VOICE_MODEL = "titanet-small"
DEFAULT_SIMILARITY = 0.6

SAMPLE_RATE = 16000
# sherpa-onnx groups the speech first. On a long call it finds too many voices: this threshold makes
# sure that each group is one person, and join_groups() then puts the groups of a person together.
GROUPING_THRESHOLD = 0.7
# A group that sounds like nobody else is a person of its own when it has at least this share of
# the speech, and at least one stretch this many seconds long: "yeah" and "wow" sound different
# from the same person's sentences. Other groups go to the voice they are most like, if they are
# at least this similar.
MIN_VOICE_SHARE = 0.02
MIN_VOICE_STRETCH = 3.0
MIN_STRAY_SIMILARITY = 0.5
# How much of each group is used to compare it with the others.
MAX_SAMPLE_SECONDS = 60.0

# A voice heard for less than this many seconds in the whole call is not numbered: it is
# usually a laugh, a noise or two people talking at once. Its lines stay "Them".
MIN_VOICE_SECONDS = 10.0
# A word outside every stretch of speech takes the nearest voice within this many seconds.
MAX_WORD_DISTANCE = 1.0
MAX_TURNS = 100_000


class VoiceError(RuntimeError):
    pass


# ------------------------------------------------------------------ models
def model_file(name: str, catalog: dict[str, tuple[str, str, str]]) -> str:
    """The local file of a model: a name from the catalog, a path (absolute, or starting with
    ./, ../ or ~), or a file on Hugging Face as org/repository/file.onnx. Downloaded once."""
    if name.startswith(("/", "./", "../", "~")):
        path = os.path.expanduser(name)
        if not os.path.isfile(path):
            raise VoiceError(f"no such model file: {name}")
        return path
    if name in catalog:
        repo, file, revision = catalog[name]
    else:
        parts = name.split("/")
        if len(parts) < 3 or not all(parts) or ".." in parts:
            raise VoiceError(f"unknown model {cs.clean_text(name, 100)!r}: use one of {', '.join(catalog)}, "
                             "a path to an .onnx file, or org/repository/file.onnx on Hugging Face")
        repo, file, revision = "/".join(parts[:2]), "/".join(parts[2:]), None
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, file, revision=revision, local_files_only=True)
    except Exception:
        try:
            return hf_hub_download(repo, file, revision=revision)
        except Exception as e:
            raise VoiceError(f"cannot download the model {repo}/{file} ({type(e).__name__})") from None


def run_sherpa(audio, count: int | None) -> tuple[list[tuple], str]:
    """Label voices with sherpa-onnx: split the audio into speech, then group it by voice."""
    try:
        import sherpa_onnx as so
    except ImportError:
        raise VoiceError("sherpa-onnx is not installed; run ./install.sh") from None
    segmentation = cs.setting("CALL_RECORDER_VOICE_SEGMENTATION") or DEFAULT_SEGMENTATION
    model = cs.setting("CALL_RECORDER_VOICE_MODEL") or DEFAULT_VOICE_MODEL
    raw = cs.setting("CALL_RECORDER_VOICE_SIMILARITY")
    try:
        similarity = float(raw) if raw else DEFAULT_SIMILARITY
        if not 0 < similarity < 1:
            raise ValueError
    except ValueError:
        raise VoiceError(f"CALL_RECORDER_VOICE_SIMILARITY must be a number between 0 and 1, not {raw!r}") from None
    threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    embedding = so.SpeakerEmbeddingExtractorConfig(model=model_file(model, VOICE_MODELS), num_threads=threads)
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=model_file(segmentation, SEGMENTATION_MODELS)),
            num_threads=threads),
        embedding=embedding,
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=GROUPING_THRESHOLD),
        min_duration_on=0.3, min_duration_off=0.5)
    if not config.validate():
        raise VoiceError(f"sherpa-onnx cannot use these models: {segmentation}, {model}")
    def progress(done: int, total: int) -> int:
        print(f"\r  {100 * done // max(1, total)}%", end="", file=sys.stderr, flush=True)
        return 0  # anything else stops it

    result = so.OfflineSpeakerDiarization(config).process(audio, callback=progress).sort_by_start_time()
    print("\r", end="", file=sys.stderr)
    turns = [(r.start, r.end, r.speaker) for r in result]

    extractor = so.SpeakerEmbeddingExtractor(embedding)

    def fingerprint(start: float, end: float) -> list[float]:
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)])
        stream.input_finished()
        return extractor.compute(stream) if extractor.is_ready(stream) else []

    people = join_groups(turns, fingerprint, similarity, count)
    turns = [(s, e, people[v]) for s, e, v in turns if people[v] is not None]
    return turns, f"{Path(model).name} + {Path(segmentation).name}"


def join_groups(turns: list[tuple], fingerprint, similarity: float, count: int | None) -> dict:
    """{group: person} for the groups of speech in turns; None for a group that is like nobody.

    From the longest group to the shortest: each joins the person whose longest group it is at
    least `similarity` like, or else is a new person. fingerprint(start, end) describes the voice
    in a stretch of audio as a list of numbers. With a count, the similarity that gives that many
    people is used."""
    total: dict = {}
    spans: dict = {}
    for s, e, v in turns:
        total[v] = total.get(v, 0.0) + e - s
        spans.setdefault(v, []).append((e - s, s, e))
    prints = {}
    for v, found in spans.items():
        left, parts = MAX_SAMPLE_SECONDS, []
        for length, s, e in sorted(found, reverse=True):
            if left <= 0 or (parts and length < 1):
                break
            length = min(length, left)
            left -= length
            if vector := _unit(fingerprint(s, s + length)):
                parts.append([x * length for x in vector])
        prints[v] = _unit([sum(column) for column in zip(*parts)])
    order = sorted(total, key=total.get, reverse=True)
    smallest = max(MIN_VOICE_SECONDS, MIN_VOICE_SHARE * sum(total.values()))

    def join(threshold: float) -> tuple[dict, int]:
        people: dict = {}
        first: list = []  # the longest group of each person
        for v in order:
            alike = [sum(a * b for a, b in zip(prints[v], prints[f])) for f in first]
            best = max(range(len(first)), key=alike.__getitem__) if first else None
            if best is not None and alike[best] >= threshold:
                people[v] = best
            elif total[v] >= smallest and max(spans[v])[0] >= MIN_VOICE_STRETCH and prints[v]:
                people[v] = len(first)
                first.append(v)
            else:
                people[v] = best if best is not None and alike[best] >= MIN_STRAY_SIMILARITY else None
        return people, len(first)

    if not count:
        return join(similarity)[0]
    options = [join(x / 100) for x in sorted(range(5, 100), key=lambda x: abs(x / 100 - similarity))]
    return min(options, key=lambda option: abs(option[1] - count))[0]


def _unit(vector: list[float]) -> list[float]:
    size = math.sqrt(sum(x * x for x in vector))
    return [x / size for x in vector] if size else []


# ------------------------------------------------------------------ any other program
def parse_rttm(text: str) -> list[tuple]:
    """(start, end, voice) from RTTM, the usual output format of speaker labeling programs:
    SPEAKER <file> <channel> <start> <duration> <NA> <NA> <voice> <NA> <NA>"""
    out = []
    for line in text.splitlines():
        f = line.split()
        if not f or f[0] != "SPEAKER":
            continue
        try:
            start, length, voice = float(f[3]), float(f[4]), f[7]
        except (IndexError, ValueError):
            raise VoiceError(f"not a valid RTTM line: {cs.clean_text(line, 100)!r}") from None
        out.append((start, start + length, voice))
    return out


def run_command(command: str, audio, count: int | None) -> tuple[list[tuple], str]:
    """Run CALL_RECORDER_VOICE_COMMAND with a 16 kHz mono WAV file as its last argument and read
    RTTM from its output. CALL_RECORDER_VOICE_COUNT holds the number of voices, if known."""
    import numpy as np

    try:
        argv = shlex.split(command)
    except ValueError as e:
        raise VoiceError(f"CALL_RECORDER_VOICE_COMMAND: {e}") from None
    argv[0] = os.path.expanduser(argv[0])
    env = cs.child_env()
    env.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)  # some models need the user's Hugging Face login
    env["CALL_RECORDER_VOICE_COUNT"] = str(count or "")
    with tempfile.TemporaryDirectory(prefix="call-voices-") as tmp:
        path = os.path.join(tmp, "them.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        try:
            r = subprocess.run([*argv, path], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                               errors="replace", env=env)
        except OSError as e:
            raise VoiceError(f"cannot run {cs.clean_text(argv[0], 200)}: {e.strerror}") from None
    if r.returncode != 0:
        raise VoiceError(f"{cs.clean_text(argv[0], 200)} failed (exit {r.returncode})")
    return parse_rttm(r.stdout), Path(argv[0]).name


# ------------------------------------------------------------------ who speaks when
def number_voices(found: list[tuple], previous: list[list] = ()) -> list[list]:
    """[[start, end, number]] in time order. Numbers count up from 1 in the order people first
    speak, without voices shorter than MIN_VOICE_SECONDS in total. When the call was labeled
    before, a voice keeps the number it had, so the names given to the numbers still fit."""
    turns = sorted((s, e, v) for s, e, v in found if cs.is_time(s) and cs.is_time(e) and e > s >= 0)
    if len(turns) > MAX_TURNS:
        raise VoiceError(f"more than {MAX_TURNS} stretches of speech")
    total: dict = {}
    for s, e, v in turns:
        total[v] = total.get(v, 0.0) + e - s
    voices = [v for v in total if total[v] >= MIN_VOICE_SECONDS]  # in the order they first speak
    shared: dict[tuple, float] = {}
    for s, e, v in turns:
        for ps, pe, number in previous:
            if v in voices and min(e, pe) > max(s, ps):
                shared[v, number] = shared.get((v, number), 0.0) + min(e, pe) - max(s, ps)
    numbers: dict = {}
    for v, number in sorted(shared, key=shared.get, reverse=True):
        if v not in numbers and number not in numbers.values():
            numbers[v] = number
    # A number that had an owner before is not given to somebody new.
    taken = {number for *_, number in previous} | set(numbers.values())
    fresh = (n for n in range(1, len(taken) + len(voices) + 1) if n not in taken)
    for v in voices:
        if v not in numbers:
            numbers[v] = next(fresh)
    return [[round(s, 3), round(e, 3), numbers[v]] for s, e, v in turns if v in numbers]


def find_voices(audio, count: int | None = None, previous: list[list] = ()) -> dict:
    """{'model': what was used, 'turns': [[start, end, number]]} for mono 16 kHz float audio."""
    command = cs.setting("CALL_RECORDER_VOICE_COMMAND").strip()
    found, model = run_command(command, audio, count) if command else run_sherpa(audio, count)
    return {"model": cs.clean_text(model, 200), "turns": number_voices(found, previous)}


def clean_voices(raw) -> dict | None:
    """The 'voices' entry of a transcript.json, checked; None if there is none or it is malformed."""
    if not isinstance(raw, dict) or not isinstance(raw.get("turns"), list) or len(raw["turns"]) > MAX_TURNS:
        return None
    for t in raw["turns"]:
        if not (isinstance(t, list) and len(t) == 3 and cs.is_time(t[0]) and cs.is_time(t[1])
                and cs.voice_number(t[2])):
            return None
    model = raw.get("model")
    return {"model": cs.clean_text(model, 200) if isinstance(model, str) else "", "turns": raw["turns"]}


# ------------------------------------------------------------------ on the transcript
def label_words(segments: list[dict], turns: list[list]) -> list[dict]:
    """Give each segment the voice that says it ('voice': number), cutting it where the voice
    changes. With one voice or none in the call there is nothing to tell apart: no change."""
    if len({number for *_, number in turns}) < 2:
        return segments
    turns = sorted(turns)
    longest = max(e - s for s, e, _ in turns)
    starts = [t[0] for t in turns]
    out = []
    for s in segments:
        words = s.get("words") or [{"word": s["text"], "start": s["start"], "end": s["end"]}]
        voices = _smooth([_voice_at(turns, starts, longest, w["start"], w["end"]) for w in words])
        i = 0
        while i < len(words):
            j = i
            while j < len(words) and voices[j] == voices[i]:
                j += 1
            piece = dict(s)
            if j - i < len(words):
                piece.update(start=words[i]["start"], end=words[j - 1]["end"], words=words[i:j],
                             text="".join(w["word"] for w in words[i:j]).strip())
            if voices[i] is not None:
                piece["voice"] = voices[i]
            out.append(piece)
            i = j
    return out


def _voice_at(turns, starts, longest, start: float, end: float) -> int | None:
    """The voice that covers most of start..end, else the nearest one."""
    lo = bisect.bisect_left(starts, start - longest - MAX_WORD_DISTANCE)
    hi = bisect.bisect_right(starts, end + MAX_WORD_DISTANCE)
    best, best_score = None, -MAX_WORD_DISTANCE
    covered: dict[int, float] = {}
    for s, e, number in turns[lo:hi]:
        overlap = min(e, end) - max(s, start)
        if overlap > 0:
            covered[number] = overlap = covered.get(number, 0.0) + overlap
        if overlap > best_score:
            best, best_score = number, overlap
    return best


def _smooth(voices: list) -> list:
    """Give a single stray word inside a segment, or at its edge, to the voice around it: speaker
    models place the changes only roughly."""
    out = list(voices)
    for i in range(1, len(out) - 1):
        if out[i] != out[i - 1] and out[i - 1] == voices[i + 1]:
            out[i] = out[i - 1]
    if len(out) > 2:
        if out[0] != out[1] == out[2]:
            out[0] = out[1]
        if out[-1] != out[-2] == out[-3]:
            out[-1] = out[-2]
    return out
