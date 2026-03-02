"""
Audio preprocessing module for voice cloning preparation.
Handles long audio files: splitting, filtering, and dataset generation.
"""

import os
import re
import json
from pathlib import Path
from typing import List, Optional, Tuple, Callable
from dataclasses import dataclass, asdict
from loguru import logger
import subprocess

import numpy as np


@dataclass
class AudioSegment:
    """Represents a processed audio segment"""
    audio_path: str
    text: Optional[str] = None
    duration: float = 0.0
    speaker: Optional[str] = None
    sample_rate: int = 22050
    
    def to_dict(self) -> dict:
        return asdict(self)


class AudioPreprocessor:
    """
    Preprocess long audio files for voice cloning.
    
    Workflow:
    1. Detect silence and split into segments
    2. Filter by duration and quality
    3. Optionally transcribe (for training data)
    4. Generate dataset for fine-tuning
    """
    
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        min_segment_duration: float = 1.0,
        max_segment_duration: float = 30.0,
        min_silence_duration: float = 0.5,
        silence_threshold_db: float = -35.0
    ):
        """
        Initialize audio preprocessor.
        
        Args:
            input_dir: Directory containing source audio files
            output_dir: Directory for processed segments
            min_segment_duration: Minimum segment length in seconds
            max_segment_duration: Maximum segment length in seconds
            min_silence_duration: Minimum silence to split on (seconds)
            silence_threshold_db: Silence threshold in dB
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.min_segment_duration = min_segment_duration
        self.max_segment_duration = max_segment_duration
        self.min_silence_duration = min_silence_duration
        self.silence_threshold_db = silence_threshold_db
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "segments").mkdir(exist_ok=True)
        (self.output_dir / "wavs").mkdir(exist_ok=True)
    
    def scan_audio_files(self) -> List[Path]:
        """Scan input directory for audio files"""
        audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(self.input_dir.glob(f"**/*{ext}"))
            audio_files.extend(self.input_dir.glob(f"**/*{ext.upper()}"))
        
        logger.info(f"Found {len(audio_files)} audio files")
        return sorted(audio_files)
    
    def split_by_silence(
        self,
        audio_path: Path,
        output_subdir: Optional[str] = None
    ) -> List[Path]:
        """
        Split audio file by silence using ffmpeg.
        
        Args:
            audio_path: Path to audio file
            output_subdir: Subdirectory for output segments
            
        Returns:
            List of paths to split segments
        """
        if output_subdir is None:
            output_subdir = audio_path.stem
        
        output_dir = self.output_dir / "segments" / output_subdir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Use ffmpeg with silencedetect to split
        # First, detect silence timestamps
        cmd_detect = [
            "ffmpeg", "-i", str(audio_path),
            "-af", f"silencedetect=noise={self.silence_threshold_db}dB:d={self.min_silence_duration}",
            "-f", "null", "-"
        ]
        
        result = subprocess.run(cmd_detect, capture_output=True, text=True)
        
        # Parse silence timestamps
        silence_starts = []
        silence_ends = []
        
        for line in result.stderr.split("\n"):
            if "silence_start:" in line:
                match = re.search(r"silence_start:\s*([\d.]+", line)
                if match:
                    silence_starts.append(float(match.group(1)))
            elif "silence_end:" in line:
                match = re.search(r"silence_end:\s*([\d.]+)", line)
                if match:
                    silence_ends.append(float(match.group(1)))
        
        # Calculate segment timestamps
        segments = []
        prev_end = 0.0
        
        for start, end in zip(silence_starts, silence_ends):
            if start - prev_end >= self.min_segment_duration:
                segments.append((prev_end, start))
            prev_end = end
        
        # Add final segment
        duration = self._get_duration(audio_path)
        if duration - prev_end >= self.min_segment_duration:
            segments.append((prev_end, duration))
        
        # Split audio into segments
        segment_paths = []
        for i, (start, end) in enumerate(segments):
            if end - start > self.max_segment_duration:
                # Further split long segments
                sub_segments = self._split_long_segment(audio_path, start, end, output_dir, i)
                segment_paths.extend(sub_segments)
            else:
                output_path = output_dir / f"seg_{i:04d}.wav"
                self._extract_segment(audio_path, start, end, output_path)
                segment_paths.append(output_path)
        
        logger.info(f"Split {audio_path.name} into {len(segment_paths)} segments")
        return segment_paths
    
    def _split_long_segment(
        self,
        audio_path: Path,
        start: float,
        end: float,
        output_dir: Path,
        base_index: int
    ) -> List[Path]:
        """Split a long segment into smaller pieces"""
        segment_paths = []
        duration = end - start
        num_splits = int(duration // self.max_segment_duration) + 1
        split_duration = duration / num_splits
        
        for j in range(num_splits):
            seg_start = start + j * split_duration
            seg_end = min(start + (j + 1) * split_duration, end)
            
            output_path = output_dir / f"seg_{base_index:04d}_{j:02d}.wav"
            self._extract_segment(audio_path, seg_start, seg_end, output_path)
            segment_paths.append(output_path)
        
        return segment_paths
    
    def _extract_segment(
        self,
        audio_path: Path,
        start: float,
        end: float,
        output_path: Path
    ) -> None:
        """Extract a segment from audio file"""
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-ss", str(start),
            "-to", str(end),
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            str(output_path)
        ]
        subprocess.run(cmd, capture_output=True)
    
    def _get_duration(self, audio_path: Path) -> float:
        """Get audio duration in seconds"""
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return float(result.stdout.strip())
    
    def filter_segments(
        self,
        segments: List[Path],
        min_duration: Optional[float] = None,
        max_duration: Optional[float] = None
    ) -> List[Path]:
        """
        Filter segments by duration and quality.
        
        Args:
            segments: List of segment paths
            min_duration: Minimum duration (uses instance default if None)
            max_duration: Maximum duration (uses instance default if None)
            
        Returns:
            Filtered list of segment paths
        """
        min_dur = min_duration or self.min_segment_duration
        max_dur = max_duration or self.max_segment_duration
        
        filtered = []
        for seg in segments:
            duration = self._get_duration(seg)
            if min_dur <= duration <= max_dur:
                filtered.append(seg)
        
        logger.info(f"Filtered: {len(segments)} → {len(filtered)} segments")
        return filtered
    
    def normalize_audio(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        target_db: float = -20.0
    ) -> Path:
        """
        Normalize audio volume.
        
        Args:
            input_path: Input audio path
            output_path: Output path (default: overwrite)
            target_db: Target dB level
            
        Returns:
            Path to normalized audio
        """
        if output_path is None:
            output_path = input_path
        
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-af", f"loudnorm=I={target_db}:TP=-1:LRA=11",
            str(output_path)
        ]
        subprocess.run(cmd, capture_output=True)
        
        return output_path
    
    def generate_dataset(
        self,
        segments: List[Path],
        output_name: str = "dataset",
        transcribe: bool = False,
        language: str = "ja"
    ) -> Path:
        """
        Generate training dataset with metadata.
        
        Args:
            segments: List of audio segment paths
            output_name: Name for dataset
            transcribe: Whether to auto-transcribe segments
            language: Language code for transcription
            
        Returns:
            Path to dataset directory
        """
        dataset_dir = self.output_dir / output_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        wav_dir = dataset_dir / "wavs"
        wav_dir.mkdir(exist_ok=True)
        
        metadata = []
        
        for i, seg_path in enumerate(tqdm(segments, desc="Processing segments")):
            # Copy to dataset directory
            wav_name = f"{output_name}_{i:05d}.wav"
            wav_path = wav_dir / wav_name
            
            # Normalize and convert
            self.normalize_audio(seg_path, wav_path)
            
            # Get duration
            duration = self._get_duration(wav_path)
            
            # Transcribe if requested
            text = None
            if transcribe:
                text = self._transcribe_segment(wav_path, language)
            
            entry = {
                "audio_path": str(wav_path),
                "wav_name": wav_name,
                "text": text,
                "duration": duration,
                "original_path": str(seg_path)
            }
            metadata.append(entry)
        
        # Save metadata
        metadata_path = dataset_dir / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        # Generate filelists for training
        self._generate_filelists(dataset_dir, metadata)
        
        logger.info(f"Dataset generated: {dataset_dir}")
        logger.info(f"Total segments: {len(metadata)}")
        logger.info(f"Total duration: {sum(e['duration'] for e in metadata) / 3600:.2f} hours")
        
        return dataset_dir
    
    def _transcribe_segment(self, audio_path: Path, language: str) -> str:
        """Transcribe audio segment using Whisper"""
        try:
            from faster_whisper import WhisperModel
            
            model = WhisperModel("base", device="cuda", compute_type="float16")
            segments, info = model.transcribe(str(audio_path), language=language)
            
            text = "".join(seg.text for seg in segments).strip()
            return text
        except Exception as e:
            logger.warning(f"Transcription failed: {e}")
            return ""
    
    def _generate_filelists(self, dataset_dir: Path, metadata: List[dict]) -> None:
        """Generate filelist files for different training frameworks"""
        wav_dir = dataset_dir / "wavs"
        
        # GPT-SoVITS format
        sovits_filelist = dataset_dir / "filelist_sovits.txt"
        with open(sovits_filelist, "w", encoding="utf-8") as f:
            for entry in metadata:
                if entry["text"]:
                    f.write(f"{entry['wav_name']}|{entry['text']}\n")
        
        # Fish Speech format
        fish_filelist = dataset_dir / "filelist_fish.jsonl"
        with open(fish_filelist, "w", encoding="utf-8") as f:
            for entry in metadata:
                if entry["text"]:
                    data = {
                        "audio": entry["wav_name"],
                        "text": entry["text"],
                        "speaker": "default"
                    }
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")


# Convenience function for batch processing
def prepare_voice_dataset(
    input_dir: str,
    output_dir: str,
    transcribe: bool = True,
    language: str = "ja"
) -> Path:
    """
    One-shot function to prepare voice dataset from long audio files.
    
    Args:
        input_dir: Directory containing source audio
        output_dir: Output directory for processed dataset
        transcribe: Auto-transcribe segments
        language: Language for transcription
        
    Returns:
        Path to generated dataset
    """
    preprocessor = AudioPreprocessor(input_dir, output_dir)
    
    # Scan audio files
    audio_files = preprocessor.scan_audio_files()
    
    # Process each file
    all_segments = []
    for audio_file in audio_files:
        segments = preprocessor.split_by_silence(audio_file)
        all_segments.extend(segments)
    
    # Filter
    filtered = preprocessor.filter_segments(all_segments)
    
    # Generate dataset
    dataset_path = preprocessor.generate_dataset(
        filtered,
        output_name="voice_dataset",
        transcribe=transcribe,
        language=language
    )
    
    return dataset_path


if __name__ == "__main__":
    import click
    from tqdm import tqdm
    
    @click.group()
    def cli():
        """Audio preprocessing tools for voice cloning"""
        pass
    
    @cli.command()
    @click.option("--input", "-i", "input_dir", required=True, help="Input directory with audio files")
    @click.option("--output", "-o", "output_dir", required=True, help="Output directory")
    @click.option("--transcribe/--no-transcribe", default=True, help="Auto-transcribe segments")
    @click.option("--language", "-l", default="ja", help="Language for transcription")
    def prepare(input_dir: str, output_dir: str, transcribe: bool, language: str):
        """Prepare voice dataset from long audio files"""
        logger.info("Starting audio preprocessing...")
        dataset_path = prepare_voice_dataset(input_dir, output_dir, transcribe, language)
        logger.info(f"Done! Dataset at: {dataset_path}")
    
    @cli.command()
    @click.option("--input", "-i", "audio_file", required=True, help="Audio file to split")
    @click.option("--output", "-o", "output_dir", required=True, help="Output directory")
    def split(audio_file: str, output_dir: str):
        """Split a single audio file by silence"""
        preprocessor = AudioPreprocessor(audio_file, output_dir)
        segments = preprocessor.split_by_silence(Path(audio_file))
        logger.info(f"Split into {len(segments)} segments")
    
    cli()