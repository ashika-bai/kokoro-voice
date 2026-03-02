# Kokoro Voice 💖

Voice module for OpenClaw assistant - ASR (Speech-to-Text) + TTS (Text-to-Speech) with local models.

## Features

- **ASR**: Whisper-based speech recognition (faster-whisper)
- **TTS**: Piper / Bark / Fish Speech for natural voice synthesis
- **Local-first**: All processing runs locally on GPU (RTX 5070 Ti)
- **Privacy**: Voice data never leaves your machine

## Tech Stack

| Component | Library | Model |
|-----------|---------|-------|
| ASR | faster-whisper | whisper-large-v3 |
| TTS | Piper / Fish Speech | TBD |

## Requirements

- Python 3.10+
- CUDA-compatible GPU (tested on RTX 5070 Ti)
- CUDA 12.x

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run ASR demo
python -m kokoro_voice.asr --input audio.wav

# Run TTS demo
python -m kokoro_voice.tts --text "Hello, master!" --output output.wav
```

## Project Structure

```
kokoro-voice/
├── kokoro_voice/
│   ├── __init__.py
│   ├── asr.py          # Speech-to-Text module
│   ├── tts.py          # Text-to-Speech module
│   └── utils.py        # Shared utilities
├── models/             # Downloaded models (gitignored)
├── tests/
├── requirements.txt
└── README.md
```

## License

MIT