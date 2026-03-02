#!/usr/bin/env python3
"""
推理脚本 - 使用训练好的模型生成语音

用法:
    python inference.py --text "你好主人" --output output.wav

参数:
    --text, -t           : 要合成的文本
    --output, -o         : 输出音频文件 (默认: output.wav)
    --engine, -e         : TTS 引擎 (gpt-sovits 或 fish-speech)
    --sovits-model       : SoVITS 模型路径
    --gpt-model          : GPT 模型路径
    --ref-audio, -r      : 参考音频路径
    --ref-text           : 参考音频文本
    --language, -l       : 输出语言 (默认: zh)
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="语音合成推理")
    parser.add_argument("--text", "-t", required=True, help="要合成的文本")
    parser.add_argument("--output", "-o", default="output.wav", help="输出音频文件")
    parser.add_argument("--engine", "-e", default="gpt-sovits", 
                       choices=["gpt-sovits", "fish-speech"], help="TTS 引擎")
    parser.add_argument("--sovits-model", help="SoVITS 模型路径 (.pth)")
    parser.add_argument("--gpt-model", help="GPT 模型路径 (.ckpt)")
    parser.add_argument("--ref-audio", "-r", help="参考音频路径")
    parser.add_argument("--ref-text", help="参考音频文本内容")
    parser.add_argument("--language", "-l", default="zh", help="输出语言")
    args = parser.parse_args()

    print(f"引擎: {args.engine}")
    print(f"文本: {args.text}")
    print(f"输出: {args.output}")
    print()

    if args.engine == "gpt-sovits":
        # 检查参数
        if not args.ref_audio:
            print("警告: 未指定参考音频，将使用默认声音")
        if not args.sovits_model or not args.gpt_model:
            print("警告: 未指定模型路径，请先训练模型或下载预训练模型")

        from kokoro_voice import synthesize

        synthesize(
            text=args.text,
            output=args.output,
            engine="gpt-sovits",
            sovits_path=args.sovits_model,
            gpt_path=args.gpt_model,
            reference_audio=args.ref_audio,
            reference_text=args.ref_text,
            language=args.language
        )

    elif args.engine == "fish-speech":
        from kokoro_voice import synthesize

        synthesize(
            text=args.text,
            output=args.output,
            engine="fish-speech",
            language=args.language
        )

    print(f"\n完成! 音频已保存到: {args.output}")


if __name__ == "__main__":
    main()