# Third-party software

call-recorder's own code is under the MIT license (see `LICENSE`). It does not include or
redistribute any third-party code or model files. `install.sh` downloads the Python packages
below (and their dependencies) from PyPI, and the Whisper models and the models that
tell speakers apart are downloaded from Hugging Face on first use. Each keeps its own license.

| Project | Used for | License |
| --- | --- | --- |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | speech-to-text; bundles the Silero VAD model | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | runs the Whisper models (CPU and CUDA) | MIT; its Linux wheels include the GNU OpenMP runtime `libgomp` (GPL-3.0 with the GCC Runtime Library Exception) and statically link Intel oneMKL (Intel Simplified Software License, proprietary) and oneDNN (Apache-2.0) |
| [OpenAI Whisper](https://github.com/openai/whisper) models, converted for CTranslate2 ([Systran on Hugging Face](https://huggingface.co/Systran)) | the speech recognition models | MIT |
| [Silero VAD](https://github.com/snakers4/silero-vad) (bundled in faster-whisper) | finding speech in the audio | MIT |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | tells speakers apart; bundles ONNX Runtime (MIT) | Apache-2.0 |
| [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0), converted for sherpa-onnx ([csukuangfj on Hugging Face](https://huggingface.co/csukuangfj)) | the model that splits audio into stretches of one voice | MIT |
| [NVIDIA NeMo TitaNet](https://huggingface.co/nvidia/speakerverification_en_titanet_large) and [WeSpeaker](https://github.com/wenet-e2e/wespeaker) voice models, converted for sherpa-onnx (same source) | recognizing voices | CC-BY-4.0 (WeSpeaker ResNet221: Apache-2.0) |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | the MCP server | MIT |
| [Hugging Face Hub client](https://github.com/huggingface/huggingface_hub) | model download | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | runs the VAD model (its usage telemetry is turned off with `ORT_DISABLE_TELEMETRY=1`) | MIT |
| [PyAV](https://github.com/PyAV-Org/PyAV) | faster-whisper dependency (call-recorder itself decodes with the system `ffmpeg`) | BSD-3-Clause; its binary wheels may also bundle FFmpeg and codec libraries (such as x264 and x265) under LGPL/GPL licenses (see [PyAV's build](https://github.com/PyAV-Org/pyav-ffmpeg) and [FFmpeg's license page](https://ffmpeg.org/legal.html)) |
| [NumPy](https://numpy.org) | faster-whisper dependency | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0); its binary wheels also include OpenBLAS and LAPACK (BSD-3-Clause) and libgfortran (GPL-3.0 with the GCC Runtime Library Exception) |
| [tokenizers](https://github.com/huggingface/tokenizers) | faster-whisper dependency | Apache-2.0 |
| NVIDIA cuBLAS, cuDNN and related CUDA wheels (`requirements-cuda.txt`, NVIDIA GPUs only) | CUDA runtime for CTranslate2 | NVIDIA proprietary license |

Other packages pulled in by these (for example pydantic, starlette, uvicorn, httpx2,
cryptography, PyJWT, tqdm, protobuf, PyYAML and typing_extensions) are under permissive licenses
such as MIT, BSD, Apache-2.0 and PSF-2.0, or the weak-copyleft MPL-2.0 (tqdm, together with MIT). Run `.venv/bin/pip list` and
`.venv/bin/pip show <package>` to see each one.

System programs it runs, which you install yourself:

| Program | Used for | License |
| --- | --- | --- |
| [FFmpeg](https://ffmpeg.org) (`ffmpeg`, `ffprobe`) | recording, encoding, decoding | LGPL-2.1+ / GPL, depending on the build |
| `pactl`, the [PulseAudio](https://www.freedesktop.org/wiki/Software/PulseAudio/) command-line client (pulseaudio-utils / libpulse); works with PulseAudio and with [PipeWire](https://pipewire.org)'s pipewire-pulse | finding audio devices | LGPL-2.1+ |
| `flock`, `setsid`, `setpriv` from [util-linux](https://github.com/util-linux/util-linux), `pgrep` from [procps](https://gitlab.com/procps-ng/procps) | locking, process handling | GPL-2.0-or-later and other free licenses (varies by file) |
| `notify-send` from [libnotify](https://gitlab.gnome.org/GNOME/libnotify) (optional) | "recording started" notification | LGPL-2.1+ |
