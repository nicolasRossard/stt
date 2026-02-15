"""Audio file handling module for saving and loading WAV files."""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
from pydantic import BaseModel, Field


class AudioSaverConfig(BaseModel):
    """Configuration for audio file saving."""

    model_config = {"frozen": True}

    recordings_dir: str = Field(
        default="audio/recordings", description="Directory for saved recordings"
    )
    output_dir: str = Field(
        default="audio/output", description="Directory for exported transcriptions"
    )
    sample_rate: int = Field(default=24000, description="Sample rate for audio files")
    filename_prefix: str = Field(
        default="recording", description="Prefix for generated filenames"
    )


class AudioSaver:
    """
    Handles saving and loading audio files for transcription.

    Provides utilities for converting between numpy arrays and WAV files.
    """

    def __init__(self, config: AudioSaverConfig | None = None) -> None:
        """
        Initialize the audio saver.

        Args:
            config: Configuration for audio saving.
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config or AudioSaverConfig()

        # Ensure directories exist
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create output directories if they don't exist."""
        Path(self.config.recordings_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        self.logger.debug("_ensure_directories :: Directories ensured")

    def save_audio_to_wav(
        self,
        audio_data: np.ndarray,
        sample_rate: int | None = None,
        filepath: Path | str | None = None,
    ) -> Path:
        """
        Save audio numpy array to a WAV file.

        Args:
            audio_data: Audio samples as numpy array (float32, normalized to [-1, 1]).
            sample_rate: Sample rate of the audio. Uses config default if not provided.
            filepath: Output file path. Auto-generates if not provided.

        Returns:
            Path to the saved WAV file.
        """
        sample_rate = sample_rate or self.config.sample_rate

        # Generate filename if not provided
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.config.filename_prefix}_{timestamp}.wav"
            filepath = Path(self.config.recordings_dir) / filename
        else:
            filepath = Path(filepath)

        # Ensure parent directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Convert float32 to int16 for WAV format
        if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
            # Clip to valid range
            audio_clipped = np.clip(audio_data, -1.0, 1.0)
            audio_int16 = (audio_clipped * 32767).astype(np.int16)
        elif audio_data.dtype == np.int16:
            audio_int16 = audio_data
        else:
            audio_int16 = audio_data.astype(np.int16)

        # Write WAV file
        wavfile.write(filepath, sample_rate, audio_int16)

        self.logger.info(
            f"save_audio_to_wav :: Saved {len(audio_data)} samples "
            f"to {filepath} at {sample_rate}Hz"
        )

        return filepath

    def load_wav_to_audio(self, filepath: Path | str) -> tuple[np.ndarray, int]:
        """
        Load a WAV file to numpy array.

        Args:
            filepath: Path to the WAV file.

        Returns:
            Tuple of (audio_data, sample_rate) where audio_data is float32
            normalized to [-1, 1].
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Audio file not found: {filepath}")

        # Read WAV file
        sample_rate, audio_data = wavfile.read(filepath)

        # Convert to float32 normalized to [-1, 1]
        if audio_data.dtype == np.int16:
            audio_float = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_float = audio_data.astype(np.float32) / 2147483648.0
        elif audio_data.dtype == np.float32:
            audio_float = audio_data
        else:
            audio_float = audio_data.astype(np.float32)

        # Convert to mono if stereo
        if len(audio_float.shape) > 1 and audio_float.shape[1] > 1:
            audio_float = audio_float.mean(axis=1)

        audio_float = audio_float.flatten().astype(np.float32)

        self.logger.info(
            f"load_wav_to_audio :: Loaded {len(audio_float)} samples "
            f"from {filepath} at {sample_rate}Hz"
        )

        return audio_float, sample_rate

    def list_recordings(self) -> list[Path]:
        """
        List all recording files in the recordings directory.

        Returns:
            List of paths to WAV files, sorted by modification time (newest first).
        """
        recordings_dir = Path(self.config.recordings_dir)

        if not recordings_dir.exists():
            return []

        wav_files = list(recordings_dir.glob("*.wav"))
        # Sort by modification time, newest first
        wav_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        self.logger.debug(f"list_recordings :: Found {len(wav_files)} recordings")
        return wav_files

    def delete_recording(self, filepath: Path | str) -> bool:
        """
        Delete a recording file.

        Args:
            filepath: Path to the file to delete.

        Returns:
            True if file was deleted, False if it didn't exist.
        """
        filepath = Path(filepath)

        if filepath.exists():
            filepath.unlink()
            self.logger.info(f"delete_recording :: Deleted {filepath}")
            return True

        return False

    def save_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str | None = None,
    ) -> Path:
        """
        Save raw audio bytes to a WAV file.

        Args:
            audio_bytes: Raw audio bytes (WAV format from recorder).
            filename: Optional filename. Auto-generates if not provided.

        Returns:
            Path to the saved WAV file.
        """
        # Generate filename if not provided
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.config.filename_prefix}_{timestamp}.wav"

        filepath = Path(self.config.recordings_dir) / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Write raw bytes directly (already in WAV format from audio_recorder)
        filepath.write_bytes(audio_bytes)

        self.logger.info(f"save_audio_bytes :: Saved audio to {filepath}")

        return filepath

    def export_transcript(self, transcript: str, filename: str | None = None) -> Path:
        """
        Export a transcript to a text file.

        Args:
            transcript: The transcript text to export.
            filename: Optional filename. Auto-generates if not provided.

        Returns:
            Path to the exported text file.
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"transcript_{timestamp}.txt"

        filepath = Path(self.config.output_dir) / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)

        filepath.write_text(transcript, encoding="utf-8")

        self.logger.info(f"export_transcript :: Exported transcript to {filepath}")
        return filepath


def save_audio_to_wav(
    audio_data: np.ndarray, sample_rate: int, filepath: Path | str
) -> Path:
    """
    Convenience function to save audio to WAV file.

    Args:
        audio_data: Audio samples as numpy array (float32).
        sample_rate: Sample rate of the audio.
        filepath: Output file path.

    Returns:
        Path to the saved WAV file.
    """
    saver = AudioSaver()
    return saver.save_audio_to_wav(audio_data, sample_rate, filepath)


def load_wav_to_audio(filepath: Path | str) -> tuple[np.ndarray, int]:
    """
    Convenience function to load WAV file to audio.

    Args:
        filepath: Path to the WAV file.

    Returns:
        Tuple of (audio_data, sample_rate).
    """
    saver = AudioSaver()
    return saver.load_wav_to_audio(filepath)
