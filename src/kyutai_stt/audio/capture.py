"""Audio capture module using WebRTC for browser microphone access."""

import logging
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

try:
    from streamlit_webrtc import AudioProcessorBase

    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False
    AudioProcessorBase = object  # Placeholder for type hints


class AudioCaptureConfig(BaseModel):
    """Configuration for audio capture."""

    model_config = {"frozen": True}

    sample_rate: int = Field(
        default=24000, description="Target sample rate for audio output"
    )
    channels: int = Field(
        default=1, description="Number of audio channels (1 for mono)"
    )


class AudioProcessor(AudioProcessorBase):
    """
    WebRTC audio processor for microphone capture.

    Accumulates all audio during recording and outputs on stop.
    Designed for file-based recording workflow.
    """

    def __init__(
        self,
        config: AudioCaptureConfig | None = None,
        on_chunk: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """
        Initialize the audio processor.

        Args:
            config: Audio capture configuration.
            on_chunk: Callback function called with each audio chunk (optional).
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config or AudioCaptureConfig()
        self.on_chunk = on_chunk
        self._audio_data: np.ndarray | None = None
        self._is_recording = False

    async def recv_queued(self, frames: list["AudioFrame"]) -> list["AudioFrame"]:
        """
        Process multiple audio frames at once.

        Args:
            frames: List of audio frames from WebRTC.

        Returns:
            The same audio frames (pass-through).
        """
        if not self._is_recording:
            return frames

        try:
            # Process all frames
            for frame in frames:
                audio_data = self._frame_to_numpy(frame)

                if audio_data.size == 0:
                    continue

                # Accumulate audio
                if self._audio_data is None:
                    self._audio_data = audio_data
                else:
                    self._audio_data = np.concatenate([self._audio_data, audio_data])

        except Exception:
            self.logger.exception("recv_queued :: Error processing audio frames")

        return frames

    def recv(self, frame: "AudioFrame") -> "AudioFrame":
        """
        Process incoming audio frame from WebRTC (fallback).

        Args:
            frame: Audio frame from the browser.

        Returns:
            The same audio frame (pass-through).
        """
        if not self._is_recording:
            return frame

        try:
            audio_data = self._frame_to_numpy(frame)

            if audio_data.size == 0:
                return frame

            # Accumulate audio
            if self._audio_data is None:
                self._audio_data = audio_data
            else:
                self._audio_data = np.concatenate([self._audio_data, audio_data])

        except Exception:
            self.logger.exception("recv :: Error processing audio frame")

        return frame

    def _frame_to_numpy(self, frame: "AudioFrame") -> np.ndarray:
        """
        Convert an audio frame to numpy array.

        Args:
            frame: Audio frame from WebRTC.

        Returns:
            Numpy array of float32 audio samples normalized to [-1, 1].
        """
        # Get audio data as ndarray
        audio_bytes = frame.to_ndarray()

        # Handle empty frames
        if audio_bytes.size == 0:
            return np.array([], dtype=np.float32)

        # Convert to float32
        if audio_bytes.dtype == np.int16:
            audio_float = audio_bytes.astype(np.float32) / 32768.0
        elif audio_bytes.dtype == np.int32:
            audio_float = audio_bytes.astype(np.float32) / 2147483648.0
        elif audio_bytes.dtype == np.float32:
            audio_float = audio_bytes
        else:
            audio_float = audio_bytes.astype(np.float32)

        # Convert to mono if stereo
        if len(audio_float.shape) > 1 and audio_float.shape[1] > 1:
            audio_float = audio_float.mean(axis=1)

        audio_float = audio_float.flatten()

        # Resample if necessary
        source_rate = getattr(frame, "sample_rate", 0) or 0
        if (
            source_rate > 0
            and source_rate != self.config.sample_rate
            and len(audio_float) > 0
        ):
            import scipy.signal as signal

            num_samples = int(len(audio_float) * self.config.sample_rate / source_rate)
            if num_samples > 0:
                audio_float = signal.resample(audio_float, num_samples)

        return audio_float.astype(np.float32)

    def start_recording(self) -> None:
        """Start recording audio from the microphone."""
        self._is_recording = True
        self._audio_data = None
        self.logger.info("start_recording :: Recording started")

    def stop_recording(self) -> np.ndarray | None:
        """
        Stop recording audio from the microphone.

        Returns:
            The accumulated audio data as numpy array, or None if no audio.
        """
        self._is_recording = False
        result = self._audio_data
        self._audio_data = None

        if result is not None and len(result) > 0:
            duration = len(result) / self.config.sample_rate
            self.logger.info(
                f"stop_recording :: Recorded {len(result)} samples ({duration:.2f}s)"
            )
            if self.on_chunk:
                self.on_chunk(result)
        else:
            self.logger.warning("stop_recording :: No audio recorded")

        return result

    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._is_recording

    def get_audio_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        """
        Get the recorded audio (compatibility method).

        Args:
            timeout: Ignored, kept for compatibility.

        Returns:
            Audio data as numpy array, or None if no audio.
        """
        # Return the current accumulated audio if any
        if self._audio_data is not None:
            result = self._audio_data
            self._audio_data = None
            return result
        return None

    def get_full_audio(self) -> np.ndarray | None:
        """
        Get the full recorded audio.

        Returns:
            Audio data as numpy array, or None if no audio.
        """
        return self._audio_data


# Type alias for AudioFrame (imported at runtime)
try:
    from aiortc import AudioFrame
except ImportError:
    AudioFrame = None  # type: ignore
