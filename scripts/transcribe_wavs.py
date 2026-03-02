#!/usr/bin/env python3
"""
转录脚本 - 批量转录音频文件
适用于单句语音素材（已经是分开的音频文件）

用法:
    python transcribe_wavs.py --input ../processed/wavs --output ../processed/metadata.json

参数:
    --input, -i      : 音频文件目录 (默认: ../processed/wavs)
    --output, -o     : 输出元数据文件 (默认: ../processed/metadata.json)
    --language, -l   : 语言代码 (默认: ja 日语)
    --model, -m      : Whisper 模型大小 (默认: large-v3)
"""

import os
import json
import subprocess
import argparse
from pathlib import Path
from tqdm import tqdm


def get_audio_duration(audio_path: str) -> float:
    """获取音频时长"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True
    )
    return float(result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description="批量转录音频文件")
    parser.add_argument("--input", "-i", default="../processed/wavs", help="音频文件目录")
    parser.add_argument("--output", "-o", default="../processed/metadata.json", help="输出元数据文件")
    parser.add_argument("--language", "-l", default="ja", help="语言代码 (ja=日语, zh=中文, en=英语)")
    parser.add_argument("--model", "-m", default="large-v3", help="Whisper 模型大小")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_file = Path(args.output)
    language = args.language
    model_size = args.model

    # 检查输入目录
    if not input_dir.exists():
        print(f"错误: 目录不存在: {input_dir}")
        print("\n请先创建目录并放入音频文件:")
        print(f"  mkdir -p {input_dir}")
        print(f"  cp /mnt/c/Users/你的用户名/audio/*.wav {input_dir}/")
        return

    # 查找音频文件
    audio_extensions = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(input_dir.glob(f"*{ext}"))
        audio_files.extend(input_dir.glob(f"*{ext.upper()}"))

    audio_files = sorted(audio_files)

    if not audio_files:
        print(f"错误: 目录中没有音频文件: {input_dir}")
        print(f"支持的格式: {', '.join(audio_extensions)}")
        return

    print(f"找到 {len(audio_files)} 个音频文件")
    print(f"使用模型: Whisper {model_size}")
    print(f"语言: {language}")
    print()

    # 加载 Whisper 模型
    print("加载 Whisper 模型...")
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    except ImportError:
        print("错误: faster_whisper 未安装")
        print("请运行: pip install faster-whisper")
        return
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("尝试使用 CPU...")
        try:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
        except Exception as e2:
            print(f"CPU 模式也失败: {e2}")
            return

    # 转录
    metadata = []
    output_dir = output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    for audio_path in tqdm(audio_files, desc="转录中"):
        try:
            # 转录
            segments, info = model.transcribe(str(audio_path), language=language)
            text = "".join(seg.text for seg in segments).strip()

            # 获取时长
            duration = get_audio_duration(audio_path)

            # 过滤太短的文件
            if duration < 0.5:
                continue

            metadata.append({
                "wav_name": audio_path.name,
                "text": text,
                "duration": round(duration, 2),
                "language": info.language
            })

        except Exception as e:
            print(f"\n警告: 处理失败 {audio_path.name}: {e}")
            continue

    # 保存元数据
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n完成! 共转录 {len(metadata)} 个文件")
    print(f"保存到: {output_file}")

    # 生成文件列表
    filelist_path = output_dir / "filelist.txt"
    with open(filelist_path, "w", encoding="utf-8") as f:
        for entry in metadata:
            f.write(f"wavs/{entry['wav_name']}|{entry['text']}|{entry['language']}\n")

    print(f"文件列表: {filelist_path}")

    # 统计
    total_duration = sum(e['duration'] for e in metadata)
    print(f"\n统计:")
    print(f"  文件数: {len(metadata)}")
    print(f"  总时长: {total_duration:.1f} 秒 ({total_duration/60:.1f} 分钟)")

    # 显示前几条
    print(f"\n前 5 条记录:")
    for entry in metadata[:5]:
        print(f"  {entry['wav_name']}: {entry['text'][:30]}...")


if __name__ == "__main__":
    main()