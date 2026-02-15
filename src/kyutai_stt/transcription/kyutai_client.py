"""Kyutai STT streaming client for real-time French transcription using Hugging Face."""

import logging
from collections import deque
from typing import Iterator

import numpy as np
import torch
from pydantic import BaseModel, Field

# Transformers imports for Kyutai STT
try:
    from transformers import (
        KyutaiSpeechToTextProcessor,
        KyutaiSpeechToTextForConditionalGeneration,
    )

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class KyutaiConfig(BaseModel):
    """Configuration for Kyutai STT client."""

    model_config = {"frozen": True}

    model_id: str = Field(
        default="kyutai/stt-1b-en_fr-trfs",
        description="Hugging Face model ID for Kyutai STT (transformers version)",
    )
    device: str = Field(
        default="auto", description="Device to run inference on (auto, cpu, cuda)"
    )
    sample_rate: int = Field(
        default=24000, description="Expected audio sample rate for the model"
    )
    max_buffer_seconds: float = Field(
        default=30.0, description="Maximum audio buffer duration in seconds"
    )
    torch_dtype: str = Field(
        default="auto",
        description="Torch data type for inference (auto, float16, float32)",
    )


class KyutaiClient:
    """
    Streaming client for Kyutai STT real-time transcription.

    Uses Hugging Face transformers for model loading and inference.
    Optimized for CPU inference with buffering for acceptable latency.
    """

    def __init__(self, config: KyutaiConfig | None = None) -> None:
        """
        Initialize the Kyutai STT client.

        Args:
            config: Configuration for the client. Uses defaults if not provided.
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config or KyutaiConfig()

        self._model = None
        self._processor = None
        self._device = None
        self._audio_buffer: deque = deque(
            maxlen=int(self.config.sample_rate * self.config.max_buffer_seconds)
        )
        self._is_loaded = False

    def load_model(self) -> None:
        """
        Load the Kyutai STT model from Hugging Face.

        Raises:
            RuntimeError: If transformers package is not available.
        """
        self.logger.info("load_model :: Loading Kyutai STT model")

        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "Transformers package not available. Install with: "
                "uv add transformers torch"
            )

        try:
            # Determine device
            if self.config.device == "auto":
                self._device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
            else:
                self._device = torch.device(self.config.device)

            self.logger.debug(
                f"load_model :: Loading from {self.config.model_id} on {self._device}"
            )

            # Load processor and model
            self._processor = KyutaiSpeechToTextProcessor.from_pretrained(
                self.config.model_id
            )
            self._model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(
                self.config.model_id, device_map="auto", torch_dtype="auto"
            )
            self._model.eval()

            self._is_loaded = True
            self.logger.info(
                f"load_model :: Model loaded successfully on {self._device}"
            )

        except Exception:
            self.logger.exception("load_model :: Failed to load model")
            raise

    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        return self._is_loaded

    def add_audio_chunk(self, audio_data: np.ndarray, sample_rate: int) -> None:
        """
        Add an audio chunk to the buffer for processing.

        Args:
            audio_data: Audio samples as numpy array (float32).
            sample_rate: Sample rate of the input audio.
        """
        self.logger.debug(
            f"add_audio_chunk :: Received {len(audio_data)} samples at {sample_rate}Hz"
        )

        # Resample if necessary
        if sample_rate != self.config.sample_rate:
            audio_data = self._resample_audio(audio_data, sample_rate)

        self._audio_buffer.extend(audio_data)

    def _resample_audio(self, audio_data: np.ndarray, source_rate: int) -> np.ndarray:
        """
        Resample audio to the model's expected sample rate.

        Args:
            audio_data: Input audio samples.
            source_rate: Source sample rate.

        Returns:
            Resampled audio data.
        """
        import scipy.signal as signal

        num_samples = int(len(audio_data) * self.config.sample_rate / source_rate)
        resampled = signal.resample(audio_data, num_samples)
        return resampled.astype(np.float32)

    def transcribe_buffer(self) -> str:
        """
        Transcribe the current audio buffer.

        Returns:
            Transcribed text string.
        """
        if not self._is_loaded:
            self.logger.warning("transcribe_buffer :: Model not loaded")
            return ""

        if len(self._audio_buffer) == 0:
            return ""

        self.logger.info("transcribe_buffer :: Starting transcription")

        try:
            # Convert buffer to numpy array
            audio_array = np.array(list(self._audio_buffer), dtype=np.float32)

            # Prepare inputs using feature_extractor (required for Kyutai models)
            inputs = self._processor.feature_extractor(
                audio_array, sampling_rate=self.config.sample_rate, return_tensors="pt"
            )

            # Move inputs to device
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Run inference
            with torch.no_grad():
                output_tokens = self._model.generate(**inputs)

            # Decode output using tokenizer
            transcript = self._processor.tokenizer.batch_decode(
                output_tokens, skip_special_tokens=True
            )[0]

            self.logger.debug(f"transcribe_buffer :: Result: {transcript}")
            return transcript.strip()

        except Exception:
            self.logger.exception("transcribe_buffer :: Transcription failed")
            return ""

    def transcribe_batch(self, audio_arrays: list[np.ndarray]) -> list[str]:
        """
        Transcribe multiple audio arrays in batch.

        Args:
            audio_arrays: List of audio arrays to transcribe.

        Returns:
            List of transcribed text strings.
        """
        if not self._is_loaded:
            self.logger.warning("transcribe_batch :: Model not loaded")
            return [""] * len(audio_arrays)

        self.logger.info(
            f"transcribe_batch :: Transcribing {len(audio_arrays)} audio samples"
        )

        try:
            # Prepare inputs using feature_extractor with padding
            inputs = self._processor.feature_extractor(
                audio_arrays,
                sampling_rate=self.config.sample_rate,
                return_tensors="pt",
                padding=True,
            )

            # Move inputs to device
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Run inference
            with torch.no_grad():
                output_tokens = self._model.generate(**inputs)

            # Decode outputs
            transcripts = self._processor.batch_decode(
                output_tokens, skip_special_tokens=True
            )

            self.logger.debug(f"transcribe_batch :: Results: {transcripts}")
            return [t.strip() for t in transcripts]

        except Exception:
            self.logger.exception("transcribe_batch :: Batch transcription failed")
            return [""] * len(audio_arrays)

    def transcribe_streaming(self, audio_stream: Iterator[np.ndarray]) -> Iterator[str]:
        """
        Stream transcription from an audio stream.

        Args:
            audio_stream: Iterator yielding audio chunks.

        Yields:
            Transcribed text segments as they become available.
        """
        self.logger.info("transcribe_streaming :: Starting streaming transcription")

        for chunk in audio_stream:
            self.add_audio_chunk(chunk, self.config.sample_rate)
            transcript = self.transcribe_buffer()
            if transcript:
                yield transcript
                # Clear buffer after yielding
                self._audio_buffer.clear()

    def transcribe_file(self, filepath: str) -> str:
        """
        Transcribe an audio file directly.

        Args:
            filepath: Path to the audio file (WAV format supported).

        Returns:
            Transcribed text string.
        """
        from pathlib import Path

        import scipy.io.wavfile as wavfile

        if not self._is_loaded:
            self.logger.warning("transcribe_file :: Model not loaded")
            return ""

        filepath = Path(filepath)
        if not filepath.exists():
            self.logger.error(f"transcribe_file :: File not found: {filepath}")
            return ""

        self.logger.info(f"transcribe_file :: Transcribing {filepath}")

        try:
            # Load audio file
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

            # Resample if necessary
            if sample_rate != self.config.sample_rate:
                audio_float = self._resample_audio(audio_float, sample_rate)

            self.logger.debug(
                f"transcribe_file :: Loaded {len(audio_float)} samples "
                f"at {self.config.sample_rate}Hz"
            )

            # Prepare inputs
            inputs = self._processor.feature_extractor(
                audio_float, sampling_rate=self.config.sample_rate, return_tensors="pt"
            )

            # Move inputs to device
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Run inference
            with torch.no_grad():
                output_tokens = self._model.generate(**inputs)

            # Decode output
            transcript = self._processor.tokenizer.batch_decode(
                output_tokens, skip_special_tokens=True
            )[0]

            self.logger.info(f"transcribe_file :: Result: {transcript}")
            return transcript.strip()

        except Exception:
            self.logger.exception("transcribe_file :: Transcription failed")
            return ""

    def reset_buffer(self) -> None:
        """Clear the audio buffer."""
        self._audio_buffer.clear()
        self.logger.debug("reset_buffer :: Audio buffer cleared")

    def close(self) -> None:
        """Release model resources."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        self._is_loaded = False
        self._audio_buffer.clear()

        # Clear GPU cache if using CUDA
        if self._device and self._device.type == "cuda":
            torch.cuda.empty_cache()

        self.logger.info("close :: Resources released")
