"""Data structures shared by recording, engineering, and plotting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LapRecord:
    lap_time_ms: int | None
    telemetry: list[dict[str, Any]]
    tyre_compound: str | None = None


@dataclass
class PendingLap:
    telemetry: list[dict[str, Any]]
    started: bool
    counter_at_start: int | None
    last_time_before_wrap: int | None
    current_time_before_wrap: int | None
    expires_at: float
