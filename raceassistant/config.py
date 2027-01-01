"""Shared application settings."""

from pathlib import Path

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 20777
MAX_DATAGRAM_SIZE = 65_535
PREVIEW_BYTES = 48
RECORD_DIRECTORY = Path(__file__).resolve().parent.parent / "record"
MIN_VALID_LAP_TIME_MS = 15_000
MIN_LAP_POSITION_SPAN = 0.95
RACE_ENGINEER_MODEL = "deepseek-r1:8b"
RACE_ENGINEER_SPEECH_MODEL = "phonon"
