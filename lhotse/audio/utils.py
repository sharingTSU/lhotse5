import functools
import json
import logging
import os
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from lhotse.utils import NonPositiveEnergyError, Seconds, fastcopy, suppress_and_warn


class ErrorType(Enum):
    CORRUPTED_FILE = "corrupted_file"
    UNSUPPORTED_FORMAT = "unsupported_format"
    DURATION_TOO_SHORT = "duration_too_short"
    DURATION_MISMATCH = "duration_mismatch"
    AUDIO_LOADING = "audio_loading"
    AUDIO_SAVING = "audio_saving"
    VIDEO_LOADING = "video_loading"
    NON_POSITIVE_ENERGY = "non_positive_energy"
    NETWORK_ERROR = "network_error"
    UNKNOWN = "unknown"


@dataclass
class ErrorRecord:
    error_type: str
    file_path: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    traceback: Optional[str] = None
    additional_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type,
            "file_path": self.file_path,
            "message": self.message,
            "timestamp": self.timestamp,
            "traceback": self.traceback,
            "additional_info": self.additional_info,
        }


class ErrorCollector:
    def __init__(self):
        self._errors: List[ErrorRecord] = []
        self._stats: Dict[str, int] = {}

    def record(
        self,
        error_type: str,
        file_path: str,
        message: str,
        exc_info: Optional[Exception] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        tb_str = None
        if exc_info is not None:
            tb_str = "".join(
                traceback.format_exception(type(exc_info), exc_info, exc_info.__traceback__)
            )

        record = ErrorRecord(
            error_type=error_type,
            file_path=file_path,
            message=message,
            traceback=tb_str,
            additional_info=additional_info or {},
        )
        self._errors.append(record)
        self._stats[error_type] = self._stats.get(error_type, 0) + 1

    def get_errors(self) -> List[ErrorRecord]:
        return self._errors.copy()

    def get_stats(self) -> Dict[str, int]:
        return self._stats.copy()

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_errors": len(self._errors),
            "error_counts": self._stats.copy(),
            "errors_by_file": self._group_by_file(),
        }

    def _group_by_file(self) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for err in self._errors:
            if err.file_path not in grouped:
                grouped[err.file_path] = []
            grouped[err.file_path].append(
                {
                    "error_type": err.error_type,
                    "message": err.message,
                    "timestamp": err.timestamp,
                }
            )
        return grouped

    def to_json(self, file_path: str, include_traceback: bool = True) -> None:
        output = {
            "summary": self.get_summary(),
            "errors": [
                {
                    k: v
                    for k, v in err.to_dict().items()
                    if include_traceback or k != "traceback"
                }
                for err in self._errors
            ],
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

    def clear(self) -> None:
        self._errors.clear()
        self._stats.clear()

    def __len__(self) -> int:
        return len(self._errors)

    def __bool__(self) -> bool:
        return len(self._errors) > 0

_DEFAULT_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE: Seconds = 0.5
_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE: Seconds = (
    _DEFAULT_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE
)


@dataclass
class VideoInfo:
    """
    Metadata about video content in a :class:`~lhotse.audio.Recording`.
    """

    fps: float
    """Video frame rate (frames per second). It's a float because some standard FPS are fractional (e.g. 59.94)"""

    num_frames: int
    """Number of video frames."""

    height: int
    """Height in pixels."""

    width: int
    """Width in pixels."""

    @property
    def duration(self) -> Seconds:
        return self.num_frames / self.fps

    @property
    def frame_length(self) -> Seconds:
        return 1.0 / self.fps

    def copy_with(self, **kwargs) -> "VideoInfo":
        return fastcopy(self, **kwargs)

    @classmethod
    def from_dict(cls, data: dict) -> "VideoInfo":
        return VideoInfo(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def get_audio_duration_mismatch_tolerance() -> Seconds:
    """Retrieve the current audio duration mismatch tolerance in seconds."""
    if (
        _LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE
        != _DEFAULT_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE
    ):
        return _LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE

    if "LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE" in os.environ:
        return float(os.environ["LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE"])

    return _LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE


def set_audio_duration_mismatch_tolerance(delta: Seconds) -> None:
    """
    Override Lhotse's global threshold for allowed audio duration mismatch between the
    manifest and the actual data.

    Some scenarios when a mismatch can happen:

        - the :class:`.Recording` manifest duration is rounded off too much
            (i.e., bad user input, but too inconvenient to go back and fix the manifests)

        - data augmentation changes the number of samples a bit in a difficult to predict way

    When there is a mismatch, Lhotse will either trim or replicate the diff to match
    the value found in the :class:`.Recording` manifest.

    .. note:: We don't recommend setting this lower than the default value, as it could
        break some data augmentation transforms.

    Example::

        >>> import lhotse
        >>> lhotse.set_audio_duration_mismatch_tolerance(0.01)  # 10ms tolerance

    :param delta: New tolerance in seconds.
    """
    global _LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE
    logging.info(
        "The user overrided tolerance for audio duration mismatch "
        "between the values in the manifest and the actual data. "
        f"Old threshold: {_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE}s. "
        f"New threshold: {delta}s."
    )
    if delta < _DEFAULT_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE:
        warnings.warn(
            "The audio duration mismatch tolerance has been set to a value lower than "
            f"default ({_DEFAULT_LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE}s). "
            f"We don't recommend this as it might break some data augmentation transforms."
        )
    _LHOTSE_AUDIO_DURATION_MISMATCH_TOLERANCE = delta


class VideoLoadingError(Exception):
    pass


class AudioLoadingError(Exception):
    pass


class AudioSavingError(Exception):
    pass


class DurationMismatchError(Exception):
    pass


class CorruptedFileError(AudioLoadingError):
    pass


class UnsupportedFormatError(AudioLoadingError):
    pass


class DurationTooShortError(AudioLoadingError):
    pass


def classify_error(exception: Exception) -> str:
    if isinstance(exception, CorruptedFileError):
        return ErrorType.CORRUPTED_FILE.value
    elif isinstance(exception, UnsupportedFormatError):
        return ErrorType.UNSUPPORTED_FORMAT.value
    elif isinstance(exception, DurationTooShortError):
        return ErrorType.DURATION_TOO_SHORT.value
    elif isinstance(exception, DurationMismatchError):
        return ErrorType.DURATION_MISMATCH.value
    elif isinstance(exception, AudioLoadingError):
        return ErrorType.AUDIO_LOADING.value
    elif isinstance(exception, AudioSavingError):
        return ErrorType.AUDIO_SAVING.value
    elif isinstance(exception, VideoLoadingError):
        return ErrorType.VIDEO_LOADING.value
    elif isinstance(exception, NonPositiveEnergyError):
        return ErrorType.NON_POSITIVE_ENERGY.value
    elif isinstance(exception, ConnectionResetError):
        return ErrorType.NETWORK_ERROR.value
    else:
        return ErrorType.UNKNOWN.value


@contextmanager
def suppress_audio_loading_errors(enabled: bool = True):
    """
    Context manager that suppresses errors related to audio loading.
    Emits warning to the console.
    """
    with suppress_and_warn(
        AudioLoadingError,
        DurationMismatchError,
        NonPositiveEnergyError,
        ConnectionResetError,  # when reading from object stores / network sources
        enabled=enabled,
    ):
        yield


@contextmanager
def suppress_video_loading_errors(enabled: bool = True):
    """
    Context manager that suppresses errors related to audio loading.
    Emits warning to the console.
    """
    with suppress_and_warn(
        VideoLoadingError,
        AudioLoadingError,
        DurationMismatchError,
        NonPositiveEnergyError,
        ConnectionResetError,  # when reading from object stores / network sources
        enabled=enabled,
    ):
        yield


def null_result_on_audio_loading_error(func: Callable) -> Callable:
    """
    This is a decorator that makes a function return None when reading audio with Lhotse failed.

    Example::

        >>> @null_result_on_audio_loading_error
        ... def func_loading_audio(rec):
        ...     audio = rec.load_audio()  # if this fails, will return None instead
        ...     return other_func(audio)

    Another example::

        >>> # crashes on loading audio
        >>> audio = load_audio(cut)
        >>> # does not crash on loading audio, return None instead
        >>> maybe_audio: Optional = null_result_on_audio_loading_error(load_audio)(cut)
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Optional:
        with suppress_audio_loading_errors():
            return func(*args, **kwargs)

    return wrapper


def verbose_audio_loading_exceptions() -> bool:
    return os.environ.get("LHOTSE_AUDIO_LOADING_EXCEPTION_VERBOSE") == "1"
