#!/usr/bin/env python3
"""
音频格式转换脚本 - 将各种格式转换为 WAV
适用于准备训练数据

用法:
    python convert_audio.py --input ../raw_audio --output ../processed/wavs

参数:
    --input, -i      : 输入音频目录
    --output, -o     : 输出 WAV 目录 (默认: ../processed/wavs)
    --sample-rate, -r: 采样率 (默认: 22050)
"""

import os
import subprocess
import argparse
from pathlib import Path
from tqdm import tqdm


def convert_audio(input_path: Path, output_path: Path, sample_rate: int = 22050) -> bool:
    """
    转换音频文件为 WAV 格式

    Args:
        input_path: 输入文件路径
        output_path: 输出文件路径
        sample_rate: 采样率

    Returns:
        是否成功
    """
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ar", str(sample_rate),  # 采样率
        "-ac", "1",               # 单声道
        "-acodec", "pcm_s16le",   # 16-bit PCM
        str(output_path)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="音频格式转换")
    parser.add_argument("--input", "-i", required=True, help="输入音频目录")
    parser.add_argument("--output", "-o", default="../processed/wavs", help="输出 WAV 目录")
    parser.add_argument("--sample-rate", "-r", type=int, default=22050, help="采样率")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    sample_rate = args.sample_rate

    # 检查输入目录
    if not input_dir.exists():
        print(f"错误: 目录不存在: {input_dir}")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找音频文件
    audio_extensions = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"]
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(input_dir.glob(f"**/*{ext}"))
        audio_files.extend(input_dir.glob(f"**/*{ext.upper()}"))

    # 去重并排序
    audio_files = sorted(set(audio_files))

    if not audio_files:
        print(f"错误: 目录中没有音频文件: {input_dir}")
        print(f"支持的格式: {', '.join(audio_extensions)}")
        return

    print(f"找到 {len(audio_files)} 个音频文件")
    print(f"输出目录: {output_dir}")
    print(f"采样率: {sample_rate} Hz")
    print()

    # 转换
    success_count = 0
    fail_count = 0

    for input_path in tqdm(audio_files, desc="转换中"):
        # 生成输出文件名
        output_name = input_path.stem + ".wav"
        output_path = output_dir / output_name

        # 转换
        if convert_audio(input_path, output_path, sample_rate):
            success_count += 1
        else:
            fail_count += 1
            print(f"\n警告: 转换失败 {input_path.name}")

    print(f"\n完成!")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"  总计: {len(audio_files)}")

    # 列出输出文件
    output_files = list(output_dir.glob("*.wav"))
    print(f"\n输出文件: {len(output_files)} 个 WAV 文件")
    print(f"目录: {output_dir}")


if __name__ == "__main__":
    main()