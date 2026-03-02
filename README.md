# Kokoro Voice 💖

Voice module for OpenClaw assistant - TTS with voice cloning capabilities.

## Features

- **Multi-engine TTS**: GPT-SoVITS and Fish Speech
- **Voice Cloning**: Use reference audio to clone voices
- **Cross-language Synthesis**: Japanese reference → Chinese output
- **Audio Preprocessing**: Prepare long audio files for training
- **Local-first**: All processing runs locally on GPU

## Tech Stack

| Component | Library | Use Case |
|-----------|---------|----------|
| TTS Engine 1 | GPT-SoVITS | Voice cloning, cross-language synthesis |
| TTS Engine 2 | Fish Speech | Fast Chinese synthesis |
| Preprocessing | ffmpeg + Whisper | Audio splitting, transcription |

## Requirements

- Python 3.10+
- CUDA-compatible GPU (tested on RTX 5070 Ti)
- CUDA 12.x
- ffmpeg (for audio processing)

## Installation

```bash
# Clone the repository
git clone https://github.com/ashika-bai/kokoro-voice.git
cd kokoro-voice

# Install dependencies
pip install -r requirements.txt

# Install GPT-SoVITS (optional but recommended)
git clone https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS && pip install -r requirements.txt && cd ..

# Install Fish Speech (optional)
pip install fish-speech
```

## Quick Start

### Basic TTS

```python
from kokoro_voice import synthesize

# Using GPT-SoVITS (recommended for voice cloning)
synthesize(
    text="你好，主人！",
    output="output.wav",
    engine="gpt-sovits",
    reference_audio="japanese_voice.wav",  # Your Japanese reference
    reference_text="日本語のテキスト"
)

# Using Fish Speech
synthesize(
    text="你好，主人！",
    output="output.wav",
    engine="fish-speech"
)
```

### Switch Engines

```python
from kokoro_voice import TTS, TTSEngine

tts = TTS(engine=TTSEngine.GPT_SOVITS)

# Generate with GPT-SoVITS
tts.synthesize("你好", output="hello.wav", reference_audio="ref.wav")

# Switch to Fish Speech
tts.switch_engine(TTSEngine.FISH_SPEECH)
tts.synthesize("你好", output="hello_fish.wav")
```

### Prepare Long Audio for Training

```python
from kokoro_voice import AudioPreprocessor

# Preprocess hours of Japanese audio
preprocessor = AudioPreprocessor(
    input_dir="./raw_audio",
    output_dir="./processed"
)

# Split by silence, filter, and create dataset
audio_files = preprocessor.scan_audio_files()
all_segments = []

for audio_file in audio_files:
    segments = preprocessor.split_by_silence(audio_file)
    all_segments.extend(segments)

filtered = preprocessor.filter_segments(all_segments)
dataset = preprocessor.generate_dataset(
    filtered,
    transcribe=True,  # Auto-transcribe with Whisper
    language="ja"
)
```

### CLI Usage

```bash
# Synthesize speech
python -m kokoro_voice.tts \
    --text "你好，主人！" \
    --output output.wav \
    --engine gpt-sovits \
    --ref-audio reference.wav \
    --ref-text "参考文本"

# Prepare audio dataset
python -m kokoro_voice.preprocess \
    prepare \
    --input ./raw_audio \
    --output ./dataset \
    --transcribe \
    --language ja
```

## Project Structure

```
kokoro-voice/
├── kokoro_voice/
│   ├── __init__.py
│   ├── tts.py          # TTS engines (GPT-SoVITS, Fish Speech)
│   └── preprocess.py   # Audio preprocessing for training
├── requirements.txt
└── README.md
```

## Voice Cloning Workflow

```
Japanese Audio (hours)
        ↓
   Preprocess
   (split, filter)
        ↓
   Transcribe
   (Whisper)
        ↓
   Fine-tune
   (GPT-SoVITS)
        ↓
 Chinese Voice
```

## Resources

- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) - Voice cloning engine
- [Fish Speech](https://github.com/fishaudio/fish-speech) - Chinese TTS engine
- [Piper Voices](https://huggingface.co/rhasspy/piper-voices) - Voice models

## License

MIT