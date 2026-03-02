# 完整使用教程

本教程适用于在 WSL2 环境下处理 Windows 上的日语语音素材。

---

## 目录

1. [环境准备](#1-环境准备)
2. [访问 Windows 文件](#2-访问-windows-文件)
3. [处理单句语音素材](#3-处理单句语音素材)
4. [训练 GPT-SoVITS](#4-训练-gpt-sovits)
5. [使用模型生成语音](#5-使用模型生成语音)
6. [常见问题](#6-常见问题)

---

## 1. 环境准备

### 1.1 安装系统依赖

```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装 Python 和 ffmpeg
sudo apt install -y python3.10 python3-pip python3-venv ffmpeg git

# 验证安装
python3 --version
ffmpeg -version
```

### 1.2 创建虚拟环境

```bash
# 创建工作目录
mkdir -p ~/voice-project
cd ~/voice-project

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 升级 pip
pip install --upgrade pip
```

### 1.3 安装 kokoro-voice

```bash
# 克隆项目
git clone https://github.com/ashika-bai/kokoro-voice.git
cd kokoro-voice

# 安装依赖
pip install -r requirements.txt
```

### 1.4 安装 GPT-SoVITS

```bash
cd ~/voice-project

# 克隆 GPT-SoVITS
git clone https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS

# 安装依赖
pip install -r requirements.txt
```

---

## 2. 访问 Windows 文件

WSL2 可以直接访问 Windows 文件系统：

### 2.1 Windows 路径映射

| Windows 路径 | WSL2 路径 |
|-------------|----------|
| `C:\Users\YourName\Audio` | `/mnt/c/Users/YourName/Audio` |
| `D:\Audio` | `/mnt/d/Audio` |

### 2.2 查看你的文件

```bash
# 列出 C 盘用户目录
ls /mnt/c/Users/

# 找到你的音频文件夹（假设在 Downloads）
ls /mnt/c/Users/你的用户名/Downloads/audio/
```

### 2.3 复制文件到 WSL（推荐）

为了更好的性能，建议复制到 WSL 内部：

```bash
# 创建音频目录
mkdir -p ~/voice-project/raw_audio

# 复制所有 .ogg 文件（假设 Windows 路径）
cp /mnt/c/Users/你的用户名/Downloads/audio/*.ogg ~/voice-project/raw_audio/

# 查看复制结果
ls ~/voice-project/raw_audio/ | head -20
```

---

## 3. 处理单句语音素材

由于你的素材已经是单句的 `.ogg` 文件，不需要切分，只需要：
1. 转换格式（ogg → wav）
2. 自动转录（Whisper）
3. 生成训练数据集

### 3.1 转换音频格式

```bash
cd ~/voice-project

# 创建输出目录
mkdir -p processed/wavs

# 批量转换 ogg → wav
for f in raw_audio/*.ogg; do
    filename=$(basename "$f" .ogg)
    ffmpeg -y -i "$f" -ar 22050 -ac 1 -acodec pcm_s16le "processed/wavs/${filename}.wav"
done

# 查看转换结果
ls processed/wavs/ | wc -l
```

### 3.2 自动转录

创建转录脚本：

```bash
cd ~/voice-project/kokoro-voice

# 创建转录脚本
cat > transcribe_wavs.py << 'EOF'
import os
import json
from pathlib import Path
from faster_whisper import WhisperModel
from tqdm import tqdm

# 配置
WAVS_DIR = Path("../processed/wavs")
OUTPUT_FILE = Path("../processed/metadata.json")
LANGUAGE = "ja"  # 日语

# 加载模型
print("Loading Whisper model...")
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

# 转录所有文件
wavs = sorted(WAVS_DIR.glob("*.wav"))
print(f"Found {len(wavs)} audio files")

metadata = []

for wav_path in tqdm(wavs, desc="Transcribing"):
    # 转录
    segments, info = model.transcribe(str(wav_path), language=LANGUAGE)
    text = "".join(seg.text for seg in segments).strip()
    
    # 获取时长
    import subprocess
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path)],
        capture_output=True, text=True
    )
    duration = float(result.stdout.strip())
    
    metadata.append({
        "wav_name": wav_path.name,
        "text": text,
        "duration": duration,
        "language": info.language
    })

# 保存元数据
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"\nDone! Saved {len(metadata)} entries to {OUTPUT_FILE}")

# 生成 GPT-SoVITS 文件列表
sovits_filelist = Path("../processed/filelist.txt")
with open(sovits_filelist, "w", encoding="utf-8") as f:
    for entry in metadata:
        f.write(f"wavs/{entry['wav_name']}|{entry['text']}|{entry['language']}\n")

print(f"Generated filelist: {sovits_filelist}")
EOF

# 运行转录
python transcribe_wavs.py
```

### 3.3 检查转录结果

```bash
# 查看前几条记录
head -20 ../processed/filelist.txt

# 查看完整元数据
cat ../processed/metadata.json | head -50
```

---

## 4. 训练 GPT-SoVITS

### 4.1 准备训练数据

```bash
cd ~/voice-project/GPT-SoVITS

# 创建数据目录
mkdir -p data/custom

# 复制音频文件
cp -r ../processed/wavs data/custom/

# 复制文件列表
cp ../processed/filelist.txt data/custom/
```

### 4.2 配置训练参数

编辑配置文件 `configs/s2.json`（SoVITS）和 `configs/s1.json`（GPT）：

```json
// configs/s2.json 关键配置
{
  "train": {
    "batch_size": 8,        // 根据 GPU 内存调整
    "epochs": 20,           // 训练轮数
    "learning_rate": 0.0001
  },
  "data": {
    "text_path": "data/custom/filelist.txt",
    "wav_dir": "data/custom/wavs"
  }
}
```

### 4.3 开始训练

#### 方式一：使用 Web UI（推荐新手）

```bash
cd ~/voice-project/GPT-SoVITS

# 启动 Web UI
python webui.py
```

然后在浏览器打开 `http://localhost:9874`：
1. 切换到「训练」标签
2. 选择数据目录 `data/custom`
3. 设置训练参数
4. 点击「开始训练」

#### 方式二：命令行训练

```bash
cd ~/voice-project/GPT-SoVITS

# 第一步：生成训练数据
python prepare_datasets/1-get-text.py \
    --inp_text data/custom/filelist.txt \
    --inp_wav_dir data/custom/wavs \
    --opt_path data/custom/processed

# 第二步：训练 SoVITS 模型
python s2_train.py -c configs/s2.json

# 第三步：训练 GPT 模型
python s1_train.py -c configs/s1.json
```

训练时间取决于数据量：
- 100 句：约 30 分钟
- 1000 句：约 2-3 小时
- 更多数据需要更长时间

### 4.4 查看训练结果

```bash
# 模型保存在
ls logs/

# 找到最新的模型文件
ls -lt logs/*/*.pth logs/*/*.ckpt | head -5
```

---

## 5. 使用模型生成语音

### 5.1 基本使用

```bash
cd ~/voice-project/kokoro-voice

# 创建推理脚本
cat > inference.py << 'EOF'
import sys
sys.path.insert(0, "../GPT-SoVITS")

from kokoro_voice import synthesize

# 配置你的模型路径
SOVITS_MODEL = "../GPT-SoVITS/logs/s2/你的模型.pth"
GPT_MODEL = "../GPT-SoVITS/logs/s1/你的模型.ckpt"
REF_AUDIO = "../processed/wavs/某个音频.wav"  # 参考音频
REF_TEXT = "日本語のテキスト"  # 参考音频的文本

# 生成中文语音
synthesize(
    text="你好主人，我是乙女心，很高兴为你服务！",
    output="output.wav",
    engine="gpt-sovits",
    sovits_path=SOVITS_MODEL,
    gpt_path=GPT_MODEL,
    reference_audio=REF_AUDIO,
    reference_text=REF_TEXT,
    language="zh"  # 输出语言：中文
)

print("Done! Check output.wav")
EOF

# 运行推理
python inference.py
```

### 5.2 批量生成

```bash
cat > batch_inference.py << 'EOF'
import sys
sys.path.insert(0, "../GPT-SoVITS")

from kokoro_voice import TTS
from pathlib import Path

# 初始化 TTS
tts = TTS(
    engine="gpt-sovits",
    sovits_path="../GPT-SoVITS/logs/s2/你的模型.pth",
    gpt_path="../GPT-SoVITS/logs/s1/你的模型.ckpt"
)

# 要生成的文本列表
texts = [
    ("你好主人", "hello.wav"),
    ("今天天气真好", "weather.wav"),
    ("有什么我可以帮你的吗？", "help.wav"),
]

# 参考音频
REF_AUDIO = "../processed/wavs/某个音频.wav"
REF_TEXT = "日本語のテキスト"

# 批量生成
for text, filename in texts:
    tts.synthesize(
        text=text,
        output=filename,
        reference_audio=REF_AUDIO,
        reference_text=REF_TEXT,
        language="zh"
    )
    print(f"Generated: {filename}")
EOF

python batch_inference.py
```

### 5.3 使用 Fish Speech（备选）

如果 GPT-SoVITS 效果不理想，可以试试 Fish Speech：

```bash
# 安装 Fish Speech
pip install fish-speech

# 使用
python << 'EOF'
from kokoro_voice import synthesize

synthesize(
    text="你好主人，我是乙女心！",
    output="output_fish.wav",
    engine="fish-speech",
    language="zh"
)
EOF
```

---

## 6. 常见问题

### Q1: WSL2 访问 Windows 文件很慢？

**解决**：复制文件到 WSL 内部再处理：
```bash
cp -r /mnt/c/Users/你的用户名/audio ~/voice-project/raw_audio
```

### Q2: CUDA 内存不足？

**解决**：
1. 减小 batch_size
2. 使用更小的模型
```bash
# 使用 base 模型转录
model = WhisperModel("base", device="cuda", compute_type="int8")
```

### Q3: 转录结果不准确？

**解决**：
1. 使用更大的 Whisper 模型：`large-v3`
2. 手动修正转录文本
```bash
# 编辑文件列表
nano ../processed/filelist.txt
```

### Q4: 训练后声音不像？

**解决**：
1. 增加训练数据
2. 选择更清晰的参考音频
3. 调整推理参数：
```python
synthesize(
    text="...",
    top_k=5,          # 尝试 3-10
    top_p=0.9,        # 尝试 0.8-1.0
    temperature=1.0,  # 尝试 0.8-1.2
)
```

### Q5: 输出的中文有口音？

这是正常的，因为模型是用日语训练的。可以：
1. 增加训练数据
2. 使用 Fish Speech 做后处理
3. 接受这个特点（有点日语口音也很可爱 💕）

### Q6: 如何使用 GPU？

确保安装了 CUDA：
```bash
# 检查 CUDA
nvidia-smi

# 检查 PyTorch CUDA 支持
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 完整流程总结

```bash
# 1. 环境准备
cd ~/voice-project
source venv/bin/activate

# 2. 复制音频文件
cp /mnt/c/Users/你的用户名/audio/*.ogg raw_audio/

# 3. 转换格式
for f in raw_audio/*.ogg; do
    ffmpeg -y -i "$f" -ar 22050 -ac 1 "processed/wavs/$(basename $f .ogg).wav"
done

# 4. 转录
cd kokoro-voice
python transcribe_wavs.py

# 5. 训练
cd ../GPT-SoVITS
python webui.py
# 或命令行训练

# 6. 推理
cd ../kokoro-voice
python inference.py
```

---

## 需要帮助？

- GPT-SoVITS 官方文档：https://github.com/RVC-Boss/GPT-SoVITS
- Fish Speech 官方文档：https://github.com/fishaudio/fish-speech
- 项目 Issues：https://github.com/ashika-bai/kokoro-voice/issues

祝你训练顺利！🎉