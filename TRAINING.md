# Training Guide

This guide explains how to use your long Japanese audio files for voice cloning.

## Overview

```
Long Japanese Audio (hours)
         ↓
    Preprocessing
    (split, clean)
         ↓
    Transcription
    (Whisper auto-transcribe)
         ↓
    Fine-tuning
    (GPT-SoVITS)
         ↓
    Chinese Voice Output
```

## Step 1: Prepare Your Audio Files

Place your Japanese audio files in a directory:

```
raw_audio/
├── audio1.wav      # Can be hours long
├── audio2.mp3
├── audio3.flac
└── ...
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`

## Step 2: Preprocess Audio

Run the preprocessing script to:
1. Split audio by silence
2. Filter out too short/long segments
3. Auto-transcribe with Whisper
4. Generate training dataset

```bash
python -m kokoro_voice.preprocess prepare \
    --input ./raw_audio \
    --output ./dataset \
    --transcribe \
    --language ja
```

This will create:

```
dataset/voice_dataset/
├── wavs/
│   ├── voice_dataset_00000.wav
│   ├── voice_dataset_00001.wav
│   └── ...
├── metadata.json
├── filelist_sovits.txt      # For GPT-SoVITS training
└── filelist_fish.jsonl      # For Fish Speech training
```

## Step 3: Fine-tune GPT-SoVITS

### Option A: Use the web UI

```bash
cd GPT-SoVITS
python webui.py
```

1. Go to "训练" tab
2. Select your dataset directory
3. Configure training parameters
4. Start training

### Option B: Command line

```bash
cd GPT-SoVITS

# Prepare training data
python prepare_datasets/1-get-text.py \
    --inp_text ../dataset/voice_dataset/filelist_sovits.txt \
    --inp_wav_dir ../dataset/voice_dataset/wavs

# Train SoVITS model
python s2_train.py -c configs/s2.json

# Train GPT model
python s1_train.py -c configs/s1.json
```

## Step 4: Use Your Fine-tuned Model

```python
from kokoro_voice import synthesize

synthesize(
    text="你好，主人！",
    output="output.wav",
    engine="gpt-sovits",
    # Use your fine-tuned model
    sovits_path="./GPT-SoVITS/output/your_model.pth",
    gpt_path="./GPT-SoVITS/output/your_model.ckpt",
    reference_audio="./dataset/voice_dataset/wavs/voice_dataset_00000.wav",
    reference_text="日本語のテキスト"
)
```

## Tips for Best Results

### Audio Quality
- ✅ Clear recordings without background noise
- ✅ Single speaker
- ✅ Consistent volume
- ❌ Avoid music or sound effects
- ❌ Avoid overlapping voices

### Dataset Size
| Duration | Quality |
|----------|---------|
| 5-10 min | Basic cloning |
| 30-60 min | Good quality |
| 2+ hours | Excellent quality |

Your "hours of Japanese material" is ideal! 🎉

### Training Parameters
- **Batch size**: Adjust based on GPU memory (RTX 5070 Ti should handle 8-16)
- **Epochs**: 10-20 for good convergence
- **Learning rate**: Default usually works well

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size
- Use gradient accumulation
- Train on smaller segments first

### "Poor voice quality"
- Check audio quality of source files
- Increase training duration
- Try different reference audio

### "Wrong language output"
- Make sure `language="zh"` in synthesize()
- Check that reference_text matches reference_audio language