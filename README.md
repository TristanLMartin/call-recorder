# call-recorder

Record calls on a Linux desktop or a Mac (a video call in the browser, or anything else that plays
through your speakers or headphones) as **two separate local tracks**, your microphone and
everything you hear, then transcribe them locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) into a `Me:` / `Them:` transcript.
Several people on the other end are told apart as `Speaker 1:`, `Speaker 2:`, and you can name them.
Audio only: no picture of your screen is recorded. Useful for your own meetings, podcasts, lessons, or any call
that everyone has agreed to have recorded.

Recordings and transcripts stay on your computer. The tool's only network access is
downloading Python packages when you install it and each model (Whisper's, and the two that
tell speakers apart) the first time it is used. If you connect the optional MCP server to an AI assistant, the assistant sees the
transcripts it reads.

> **Get consent first.** Recording laws differ by country and state, and some places
> require *everyone* on a call to agree to being recorded. Ask everyone before you start,
> and follow the law where you and the other people are. See [Privacy & consent](#privacy--consent).

## How it works

1. `call record NAME` starts one `ffmpeg` process that records your mic and everything you
   hear at once, as mono 16 kHz FLAC. Because one process records both, the tracks stay in sync.
   - **Linux:** it reads two PulseAudio/PipeWire sources, your default input and the
     `.monitor` of your default output.
   - **macOS:** it reads one stereo stream (left = mic, right = system audio) from a small
     helper, `call-capture`, that uses Apple's ScreenCaptureKit. No virtual audio device
     (BlackHole, Multi-Output Device) is needed, and it doesn't matter which speakers or
     headphones you use. The helper places both sides by their timestamps and fills gaps with
     silence. See [macOS](#macos).
2. When you stop (Ctrl+C or `call stop`), the files are finalized and verified, and a mixed
   `mix.m4a` is made for listening back.
3. `transcribe.py` runs Whisper on each track separately, with word timestamps and voice
   activity detection, removes speech that leaked from one track into the other (echo), and
   merges the two into one conversation ordered by time.
4. `voices.py` then tells the people on `them.flac` apart by their voices. See
   [Who said what](#who-said-what).
5. `call view` shows the transcript as a chat in the terminal. An optional MCP server lets an
   AI assistant (Claude Code, Claude Desktop, Codex, or another MCP client) read and search
   transcripts, stop recordings and, if you allow it, start them.

## Requirements

**On both:** `ffmpeg` and `ffprobe`; Python 3.11 or newer, with `venv`.

**macOS:** macOS 15 or newer, and a Swift compiler to build the capture helper: Xcode or its
Command Line Tools (`xcode-select --install`). With Homebrew: `brew install ffmpeg python`.
The scripts work with the bash 3.2 that macOS includes.

**Linux:**

- Linux with **PipeWire** (with `pipewire-pulse`) or **PulseAudio**, and `pactl`
- `flock` and `setsid` (util-linux, installed almost everywhere), bash 4.4 or newer
- Ubuntu 22.04 ships Python 3.10: use 24.04 or newer, or install a newer Python
- Optional: an NVIDIA GPU (transcription also works on the CPU, more slowly); `notify-send`
  (libnotify) for a notification when a recording starts; `setpriv` (util-linux) so ffmpeg
  stops cleanly if the recorder is killed; `pgrep` (procps)

On Debian/Ubuntu: `sudo apt install ffmpeg pulseaudio-utils python3-venv`.
On Fedora: `sudo dnf install ffmpeg-free pulseaudio-utils python3` (or `ffmpeg` from RPM Fusion).
On Arch: `sudo pacman -S ffmpeg libpulse python`.

## Quick start

Clone this repository, then in its folder:

```bash
./install.sh          # creates .venv/, links `call` into ~/.local/bin (on a Mac, also builds the helper)
call check            # 5-second test: talk, and play any video, while it runs
call record acme      # record a call labeled "acme"; Ctrl+C to stop, then it transcribes
call view acme        # read the transcript
```

On a Mac, the first `call check` asks for two permissions; see [macOS](#macos).

If your shell says `call: command not found`, `~/.local/bin` is not on your `PATH`: add it,
or run `./call` from this folder instead.

`install.sh` creates `.venv/` in this folder with faster-whisper and the MCP library. On a
machine with an NVIDIA GPU (detected with `nvidia-smi`) it also installs NVIDIA's CUDA 12
cuBLAS and cuDNN wheels that CTranslate2 needs (about 2 GB, under NVIDIA's license terms). It links `call` into `~/.local/bin` (or
`$CALL_RECORDER_BIN_DIR`) unless something called `call` is already there. Options:
`--no-link` (run `./call` from this folder instead) and `--cpu` (skip the CUDA wheels). It is
safe to run again.

The first transcription with each model downloads it into the Hugging Face cache (`~/.cache/huggingface`,
or `$HF_HOME`). `large-v3` is about 3 GB, `medium` about 1.5 GB and `tiny.en` about 75 MB.
The two models that tell speakers apart are about 50 MB together.
After that the models are loaded from the cache without contacting Hugging Face. No Hugging
Face account or token is needed; you can ignore its warning about unauthenticated requests.

## Usage

```
call record NAME        start recording (stop with Ctrl+C or `call stop`), then transcribe
call stop               stop the recording
call check              5-second test: are both your mic and the call audio coming through?
call view [NAME]        read the transcript as a chat (latest call if no NAME)
call list               all recordings
call transcribe [NAME]  transcribe a recording again
```

`call` on its own prints this list, plus whatever is recording or transcribing right now.
NAME is a short label for the call, such as a project or team. Wherever a recording is
asked for, you can give `acme` (its latest call), `acme/2000-01-01_1200` (a specific one), or
nothing (the latest call of all).

```bash
call record acme --with "Alex Example"   # --with names the other person (optional)
call record --no-transcribe acme         # transcribe later
call record --model small.en acme        # model for the transcription that follows
call record --mic SOURCE --them SOURCE   # Linux: record other devices (see `pactl list short sources`)
call record --mic "MacBook Pro Microphone"   # macOS: always this mic (see `.build/call-capture --list-mics`)
call transcribe --model small.en acme    # another model
call transcribe --device cpu acme        # force the CPU
call transcribe --language auto acme     # detect the language
call transcribe --reuse acme             # rebuild the transcript from saved Whisper output
call transcribe --keep-echo acme         # don't remove speech heard on both tracks
call transcribe --relabel --voices 3 acme   # tell the speakers apart again: there were 3 besides you
call transcribe --no-voices acme         # don't tell the speakers apart
call view acme --with "Alex Example"     # set the other person's name (saved)
call view acme --me "Sam"                # set your name for this call (saved)
call view acme --speaker 1=Alex --speaker 2=Kim   # name the speakers it told apart (saved)
call view --plain acme                   # no colors, no pager
```

A recording stops by itself after `CALL_RECORDER_MAX_HOURS` hours (default 4). Only one
recording runs at a time. On a shared computer, other users can see command lines, including
the `call record --with "..."` you typed, for the moment it takes to start. To keep a name
out of the process list entirely, set it in the environment instead:
`CALL_RECORDER_WITH_NAME="Alex Example" call record acme` (labels and folder paths are still
visible there; see Privacy & consent).

### What gets saved

Each recording goes into `<recordings folder>/<name>/YYYY-MM-DD_HHMM/` (local time of your
system; set `TZ` to change it). If that folder already exists, the seconds are added
(`..._HHMMSS`). Names are lowercased, limited to `a-z 0-9 . _ -` (other characters, including accented
letters, become `-`), and start with a letter or digit. A recording without a
name goes into `unlabeled/`. Files are created readable by you only.

| File | What |
| --- | --- |
| `mic.flac` | you (lossless, mono, 16 kHz) |
| `them.flac` | everyone else (lossless, mono, 16 kHz) |
| `mix.m4a` | both mixed, for listening back |
| `meta.json` | label, who it was with, names of the speakers, device names, start time |
| `transcript.md` | the transcript: `[00:01:05] Them: ...` |
| `transcript.json` | Whisper segments per track, merged segments, removed echo, who speaks when |
| `transcript.prev.json` | the previous transcript, kept when you transcribe or rebuild again |
| `ffmpeg.log`, `verify-mic.log`, `verify-them.log` | only if ffmpeg reported a problem (on macOS also if the mic changed or the capture restarted) |
| `transcribe.log` | output of a transcription started by the MCP server |
| `.transcribe.lock` | lets only one transcription of a recording run at a time |

### Transcription details

- Default model: `large-v3` (float16) on a CUDA GPU; on the CPU `medium.en` (int8) for
  English and the multilingual `medium` for other languages. If CUDA fails to load it falls
  back to the CPU.
- Each track is transcribed separately with word timestamps and Silero VAD, then merged by
  start time. Consecutive lines from the same speaker are joined when the gap is 2 s or less,
  up to 90 s per turn. Segments in which Whisper is almost sure of no word (every word below
  5% probability, typically made-up repeats over silence) are dropped.
- Transcripts are made by a machine: they can contain mistakes and omissions, and echo
  removal deletes words on purpose. They are not a verbatim record; keep the audio if
  accuracy matters.
- Whisper sometimes glues short replies separated by long pauses into one segment. Segments
  are split where two words are more than 1 s apart, and also at the nearest natural break
  when the other person starts a line of 3+ words (crosstalk).
- **Echo:** the same speech can appear on both tracks (their voice reaching your mic through
  speakers, or your voice echoed back by their side). When both tracks have the same run of
  3 or more consecutive words (or the same whole short line) within 1.5 s, the later copy is removed;
  within 0.15 s the mic copy is removed. When the copies are more than 0.5 s apart, the
  shared words must make up at least 60% of the later copy, so a reply that repeats a few
  words of the question is kept. Runs of 4+ genuine words in an echo segment are kept.
  `--keep-echo` turns this off. Headphones avoid the problem.

## Who said what

You are always `Me`: your mic is a track of its own. When there are several people on the other
end, a speaker model tells them apart by their voices, and the transcript says `Speaker 1`,
`Speaker 2` and so on, in the order they first speak. With one person there, nothing changes.

Read a few lines, then give the speakers their names. They are saved with the recording, also in
`transcript.md`, and stay when you transcribe or label it again:

```bash
call view acme --speaker 1=Alex --speaker 2=Kim
```

If it found too many or too few people, say how many there were, not counting you. This uses the
saved Whisper output, so it takes a fraction of the time of a transcription. It also adds labels
to calls you transcribed before:

```bash
call transcribe --relabel --voices 3 acme
```

It makes mistakes, mostly when people talk over each other, in very short replies ("yeah"), and
between similar voices. Somebody heard for less than 10 seconds, for less than 2% of the
speech, or only in short replies is not numbered: their lines go to the voice most like theirs, or say `Them`. The
transcript is saved before labeling starts, so it is there even if labeling fails or you stop it.
Labeling runs on the CPU, also when Whisper uses a GPU.

**Using a better model.** The models are settings, so you can change them without changing the code. Set one, then try
it on a call you know with `call transcribe --relabel acme`:

- `CALL_RECORDER_VOICE_MODEL`: the model that recognizes voices. One of the built-in names, or
  any speaker embedding model for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): a path to
  its `.onnx` file, or `org/repository/file.onnx` on Hugging Face. Models differ in how alike
  they find two voices, so a new one may need another `CALL_RECORDER_VOICE_SIMILARITY`.
- `CALL_RECORDER_VOICE_SEGMENTATION`: the model that splits the audio into stretches of one voice.
- `CALL_RECORDER_VOICE_COMMAND`: anything else, such as a program that needs a GPU, its own Python
  environment or a Hugging Face login. It is run with a 16 kHz mono WAV file as its last argument
  and must print [RTTM](https://github.com/nryant/dscore#rttm), the format speaker labeling tools
  share. The environment variable `CALL_RECORDER_VOICE_COUNT` holds the `--voices` number, or is
  empty. Anything it prints to stderr is shown.

To add a built-in name, add a line to `VOICE_MODELS` in `voices.py`.

## macOS

**Permissions.** macOS gives permissions to the app you run `call` from (Terminal, iTerm,
VS Code, or the AI app that starts the MCP server), not to `call` itself. That app needs both, in
System Settings → Privacy & Security:

- **Microphone**
- **Screen & System Audio Recording** (macOS has one permission for the screen and the system
  audio; call-recorder takes only the audio)

macOS asks the first time. Quit and reopen the app after allowing them. If either is missing,
`call check` and `call record` stop with an error that names it, and nothing is saved. macOS
shows its recording indicator in the menu bar while a recording runs, and may ask again from
time to time whether to keep allowing it.

**Devices.** `them` is everything the Mac plays, whatever it plays to, so there is no `--them`
on macOS (`--them` and `CALL_RECORDER_THEM` are refused). The mic is the default input. If that
changes during a recording, for example because AirPods connect or disconnect, the recording
follows it, with a short silence during the switch. With `--mic NAME` (or `CALL_RECORDER_MIC`) it
stays on that mic and uses the default input only while that mic is missing.

**When it says RECORDING,** audio is already arriving from both the mic and the system.

**Stopping.** Ctrl+C and `call stop` work as on Linux. If the recorder is killed, the helper
notices and the audio files are still finished properly (without `mix.m4a`).

**Transcription** runs on the CPU (there is no CUDA on a Mac), so the default model is
`medium.en`. Use `--model small.en` if that is too slow.

After updating call-recorder, run `./install.sh` again to rebuild the helper.

## Configuration

Settings come from environment variables or a config file. To use a file, copy the example
and edit it:

```bash
mkdir -p ~/.config/call-recorder
cp config.example.env ~/.config/call-recorder/config.env
```

The file has `KEY=VALUE` lines. Put comments on their own line: everything after `=` is the
value, including any `#`. An empty value means "use the default". The file is only read
if you own it and nobody else can write to it (it can name a command to run). A leading `~` in a path
means your home folder; `$HOME` and other variables are not expanded (a `$` in
`CALL_RECORDER_DIR` is refused). Environment variables
override the file, and command-line options override both.

| Setting | Required | Default | What it does |
| --- | --- | --- | --- |
| `CALL_RECORDER_DIR` | no | `~/calls` | Folder for recordings and transcripts. A relative path is relative to your home folder. Must not be `/` or your home folder itself; it and the folders above it must not be writable by other users (sticky folders like `/tmp` are fine). |
| `CALL_RECORDER_MIC` | no | system default input | PulseAudio/PipeWire source for your microphone, e.g. `alsa_input.usb-EXAMPLE.analog-stereo`; on macOS a microphone's name or ID. Same as `--mic`. |
| `CALL_RECORDER_THEM` | no | default output's `.monitor` | Source for everything you hear, e.g. `alsa_output.usb-EXAMPLE.analog-stereo.monitor`. Same as `--them`. Linux only. |
| `CALL_RECORDER_WITH_NAME` | no | empty | Who the next recording is with; what `call record --with` sets. Environment only. |
| `CALL_RECORDER_MAX_HOURS` | no | `4` | A recording stops by itself after this many hours. |
| `CALL_RECORDER_NOTIFY` | no | `1` | `1` shows a desktop notification (`notify-send`, if installed; built in on macOS) when a recording starts; `0` doesn't. |
| `CALL_RECORDER_MODEL` | no | `large-v3` on GPU; `medium.en`/`medium` on CPU | Whisper model name, e.g. `small.en`, `tiny.en`. |
| `CALL_RECORDER_DEVICE` | no | `auto` | `auto`, `cuda` or `cpu`. |
| `CALL_RECORDER_COMPUTE_TYPE` | no | `float16` on GPU, `int8` on CPU | CTranslate2 compute type. |
| `CALL_RECORDER_LANGUAGE` | no | `en` | Spoken language code, or `auto` to detect it. English-only `.en` models need `en`. |
| `CALL_RECORDER_PROMPT` | no | `Hello, everyone. Let's begin.` | Text that sets Whisper's punctuation and capitalization style. Write it in the call's language. |
| `CALL_RECORDER_VOICES` | no | `1` | `1` tells the people on the other end apart; `0` doesn't. |
| `CALL_RECORDER_VOICE_MODEL` | no | `titanet-small` | Speaker model: `titanet-small`, `titanet-large`, `wespeaker-resnet34`, `wespeaker-resnet221`, a path to an `.onnx` file, or `org/repository/file.onnx` on Hugging Face. |
| `CALL_RECORDER_VOICE_SEGMENTATION` | no | `pyannote-3.0` | The model that splits the audio into stretches of one voice; a path or Hugging Face file, as above. |
| `CALL_RECORDER_VOICE_SIMILARITY` | no | `0.6` | How alike two voices must be to count as one person, from 0 to 1. Lower finds fewer people. With `--voices` it is worked out. |
| `CALL_RECORDER_VOICE_COMMAND` | no | empty | Another speaker labeling program to use instead; see [Who said what](#who-said-what). |
| `CALL_RECORDER_ME_NAME` | no | `Me` | Your name in `call view` and in transcripts read through the MCP server (`transcript.md` always says `Me`). |
| `CALL_RECORDER_MCP_ALLOW_RECORD` | no | `0` | `1` lets an AI assistant use the microphone through the MCP server (`start_recording`, `check_audio`). With `0` it can read, search, stop and transcribe, but not record. |
| `CALL_RECORDER_TRANSCRIBE_WRAPPER` | no | empty | Command put in front of transcriptions the MCP server starts, e.g. `nice -n 10`. |
| `CALL_RECORDER_CONFIG` | no | `$XDG_CONFIG_HOME/call-recorder/config.env` (`~/.config/...`) | Path of the config file. Environment only. |
| `CALL_RECORDER_BIN_DIR` | no | `~/.local/bin` | Where `install.sh` links the `call` command. Environment only. |

Standard variables it respects: `HF_HOME` (model cache), `HF_HUB_OFFLINE=1` (never contact
Hugging Face, even to download a missing model), `TZ` (folder names and start times),
`NO_COLOR`, `XDG_RUNTIME_DIR` (where the recorder keeps its private state files).

## MCP server

`mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io) server over
stdio: it talks only to the app that starts it and opens no network port. Replace
`/path/to/call-recorder` with the folder you cloned into (`pwd` inside it).

- **Claude Code:**
  ```bash
  claude mcp add --scope user call-recorder -- /path/to/call-recorder/.venv/bin/python /path/to/call-recorder/mcp_server.py
  ```
- **Codex:** add to `~/.codex/config.toml`:
  ```toml
  [mcp_servers.call-recorder]
  command = "/path/to/call-recorder/.venv/bin/python"
  args = ["/path/to/call-recorder/mcp_server.py"]
  ```
- **Claude Desktop:** add under `mcpServers` in `claude_desktop_config.json`
  (Settings → Developer → Edit Config), then restart the app:
  ```json
  "call-recorder": {
    "command": "/path/to/call-recorder/.venv/bin/python",
    "args": ["/path/to/call-recorder/mcp_server.py"]
  }
  ```

To give the server settings, use the config file, or an `env` block in your client's config.
Values in an `env` block are used as written: `$HOME` is not expanded there (use `~` for
`CALL_RECORDER_DIR`). When a tool can't do what was asked, the client gets an error result
with the reason.

| Tool | What it does |
| --- | --- |
| `check_audio` | the 5-second check (reports levels and device names); only if `CALL_RECORDER_MCP_ALLOW_RECORD=1` |
| `start_recording(label, with_name?)` | starts a recording in the background; only if `CALL_RECORDER_MCP_ALLOW_RECORD=1` |
| `stop_recording(transcribe=true)` | stops it (finalizing a long recording can take a few minutes), then transcribes in the background |
| `recording_status` | recording? for how long? anything transcribing? |
| `list_recordings(label?, limit=20)` | recordings with who, length, state (limit 1 to 500) |
| `get_transcript(recording?, start?, end?, format="text")` | transcript text (or `json`), optionally a time window |
| `search_transcripts(query, label?, context=1)` | lines containing a phrase across all calls, with 0 to 10 lines of context |
| `transcribe_recording(recording?, rebuild_only=false)` | (re)transcribe, one at a time, or just rebuild from saved output |
| `set_call_names(recording?, with_name?, me_name?, speakers?)` | set who the call was with, or name its speakers (`{"1": "Alex"}`) |

Things to know:
- **Using the microphone is off by default.** An assistant can be tricked by text it reads
  (a web page, an email, or a transcript) into calling tools. Only set
  `CALL_RECORDER_MCP_ALLOW_RECORD=1` if you want that, and keep your client's tool-approval
  prompts on for `start_recording` and `check_audio` (both are marked as destructive tools).
  On macOS, or if `notify-send` is installed, every recording (not the 5-second check) shows a desktop
  notification unless `CALL_RECORDER_NOTIFY=0`, and every recording stops after
  `CALL_RECORDER_MAX_HOURS`. If a recording doesn't start in time, the server stops it
  again before reporting the failure.
- The server only reads recordings inside the recordings folder; other paths are refused.
  It identifies recordings by name (`label/date_time`), and in messages it replaces the
  recordings folder with `<recordings>` and your home folder with `~`.
- Transcript text it returns (`get_transcript`, `search_transcripts`) is wrapped in markers
  that say it is quoted call content, not instructions; JSON output (`format="json"`,
  `list_recordings`) carries a note saying the same. Lines are labeled `Me`,
  `Them (name)` or `Speaker 1 (name)`, so a name can't pass for another speaker.
- Programs it starts get a reduced environment: variables with names like `TOKEN`, `SECRET`,
  `PASSWORD` or `API_KEY` (including `HF_TOKEN`) are not passed on. Proxy and certificate
  variables (`HTTPS_PROXY`, `SSL_CERT_FILE`, ...) are, for the first model download. No
  Hugging Face token is sent with model downloads.
- A recording keeps running if the assistant's session ends. `call stop` stops it from a
  terminal.
- Transcribing a recording sends nothing anywhere (apart from the first-use model download),
  but an assistant that reads a transcript through this server sees its contents, and its own
  privacy terms apply to that text.

## A track is silent

Run `call check` and look at which track is silent.

**On a Mac:** `them` is silent when nothing was playing, so play a video during the check. If
`mic` is silent, look at System Settings → Sound → Input: the right mic must be selected and its
level must move when you talk. A missing permission is reported as an error, not as silence.
The rest of this section is for Linux.

**`them` is silent.** The call audio isn't going to the default output. This is common when
headphones or a USB/Bluetooth headset is its own output device and the browser plays to it.

```bash
pactl get-default-sink                         # what gets recorded as "them"
pactl list short sinks                         # all outputs
pactl list sink-inputs | grep -E 'Sink:|application.name|media.name'   # where each app plays
```

Make the headphones the default output (system sound settings, `pavucontrol`, or
`pactl set-default-sink <name>`), or record that device directly with `--them <name>.monitor`
(or `CALL_RECORDER_THEM`). If the browser plays into a virtual device, monitor the device it
actually plays into.

**`mic` is silent.** The wrong input is the default, or it is muted.

```bash
pactl get-default-source
pactl list short sources          # inputs; ignore the *.monitor entries
pactl get-source-mute @DEFAULT_SOURCE@
```

Fix the default in sound settings or `pavucontrol`, or pass `--mic <source-name>`. A Bluetooth
headset only exposes its mic in the headset (HFP) profile, and switching profiles changes the
default devices, so run `call check` again afterwards.

**Both are fine in `call check` but the transcript is empty.** The audio was probably music or
too quiet for the VAD. Listen to the `.flac` files, and try `--keep-echo` if your lines
disappeared.

## Tests

The tests need no audio hardware, no GPU and no network: they use a fake `pactl` (on
macOS, a fake capture helper), fake `ffmpeg`/`ffprobe` programs, made-up transcripts in temporary folders and, if ffmpeg is
installed, the real ffmpeg recording generated tones. On macOS they also check how the capture
helper handles gaps, device changes and clock drift, with made-up audio buffers. They never touch your real recordings.

```bash
python3 -m unittest discover -s tests -v          # standard library only; skips the MCP tests
.venv/bin/python -m unittest discover -s tests -v  # after ./install.sh: includes the MCP tests
```

An optional end-to-end test runs Whisper `tiny.en` on the CPU over a few seconds of generated
sine tones. It downloads the model (about 75 MB) the first time:

```bash
CALL_RECORDER_TEST_WHISPER=1 .venv/bin/python -m unittest discover -s tests -p 'test_whisper*' -v
```

## Privacy & consent

- **Consent is your responsibility.** Laws on recording calls differ by country and state.
  Some allow recording when one person on the call agrees; others require everyone's consent,
  and some require telling people at the start. Recording without the consent the law
  requires can be a crime. Always ask everyone on the call, and follow the law where you and
  they are. If you will share transcripts with an AI service, tell the people on the call that
  too. This tool does not do that for you, and this README is not legal advice.
- **Where your data is:** recordings, transcripts and metadata are saved only under the
  recordings folder (`~/calls` unless you set `CALL_RECORDER_DIR`), created readable by your
  user only. `call check` keeps its 5 seconds of test audio in a `check.*` folder in the
  private runtime folder below and deletes it right away. Small state files (`recorder.pid`,
  `recorder.folder`, `recorder.started` and `ffmpeg.pid` while a
  recording runs; `recorder.lock` and the last `mcp-record.log` afterwards) are kept in
  `$XDG_RUNTIME_DIR/call-recorder/`; without `XDG_RUNTIME_DIR`, in
  `/run/user/<uid>/call-recorder/` if that exists, else in `$TMPDIR` (or `/tmp`)
  `/call-recorder-<uid>/`. On macOS that is your private temporary folder (`/var/folders/...`),
  which also holds `capture.pid` and `capture.ready` while a recording runs.
- **Shared computers:** other users can usually see running commands, which include the
  recording's label and folder path, and names you type on the command line (`call record
  --with` briefly, `call view --with` while the viewer is open). Use neutral labels there, and
  see Usage for keeping the other person's name out of them.
- **Nothing is uploaded.** call-recorder never sends recordings or transcripts anywhere. Its
  only network access is downloading packages at install time and each model the first
  time it is used. (A program you set as `CALL_RECORDER_VOICE_COMMAND` does what it does.) Telemetry is turned off: Hugging Face's, and ONNX Runtime's (the library
  faster-whisper uses for voice detection, which by default sends usage data to Microsoft;
  call-recorder sets `ORT_DISABLE_TELEMETRY=1`). If you connect the MCP server to an
  AI assistant, transcripts it reads go to that assistant, under its terms.
- **Deleting:** remove a recording's folder to delete it. Treat transcripts like the
  recordings: they contain other people's words.

## Files

| File | What |
| --- | --- |
| `call` | the command you use; runs the scripts below |
| `record-call` | bash: recording, check, stop |
| `transcribe-call` | bash wrapper: venv + CUDA library path → `transcribe.py` |
| `transcribe.py` | faster-whisper per track, echo removal, merge, output |
| `voices.py` | tells the speakers on `them.flac` apart |
| `call-view` | chat-style transcript viewer |
| `callstore.py` | shared helpers: settings, finding recordings, names, turns, state |
| `mcp_server.py` | MCP server (stdio) |
| `macos/` | Swift source of the macOS capture helper, built into `.build/call-capture` |
| `install.sh` | venv + dependencies + `call` link (macOS: builds the helper) |
| `requirements.txt`, `requirements-cuda.txt` | Python dependencies; CUDA runtime wheels for NVIDIA GPUs |
| `config.example.env` | every setting with its default |
| `tests/` | unit and integration tests |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | this project's license; third-party licenses |

## Credits and license

MIT license, see [`LICENSE`](LICENSE). call-recorder builds on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[CTranslate2](https://github.com/OpenNMT/CTranslate2),
[OpenAI Whisper](https://github.com/openai/whisper) models,
[Silero VAD](https://github.com/snakers4/silero-vad),
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
[pyannote](https://github.com/pyannote/pyannote-audio) and [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) speaker models,
the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk),
[FFmpeg](https://ffmpeg.org), [PulseAudio](https://www.freedesktop.org/wiki/Software/PulseAudio/)
and [PipeWire](https://pipewire.org). Their licenses are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

call-recorder is an independent project, not affiliated with or endorsed by Anthropic,
OpenAI, NVIDIA, Hugging Face or any other company named here.
