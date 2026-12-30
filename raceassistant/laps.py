"""Lap lifecycle tracking and per-car/track CSV storage."""

from __future__ import annotations

from collections import deque
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import MIN_LAP_POSITION_SPAN, MIN_VALID_LAP_TIME_MS, RECORD_DIRECTORY
from .models import LapRecord, PendingLap
from .telemetry import (
    _finite_number,
    annotate_corner_numbers,
    format_lap_time,
    is_new_last_lap_time,
    parse_lap_time,
    safe_name,
)


class BestLapStore:
    """Load and save best and most recent lap telemetry per car and track."""

    def __init__(self, record_directory: Path = RECORD_DIRECTORY) -> None:
        self.record_directory = record_directory
        self.record_directory.mkdir(parents=True, exist_ok=True)
        self.records: dict[tuple[str, str], LapRecord | None] = {}
        self.last_records: dict[tuple[str, str], LapRecord | None] = {}

    def path_for(self, car: str, track: str) -> Path:
        filename = f"{safe_name(car)}__{safe_name(track)}_best.csv"
        return self.record_directory / filename

    def last_path_for(self, car: str, track: str) -> Path:
        filename = f"{safe_name(car)}__{safe_name(track)}_last.csv"
        return self.record_directory / filename

    def best_lap(self, car: str, track: str) -> LapRecord | None:
        key = (car, track)
        if key not in self.records:
            record: LapRecord | None = None
            path = self.path_for(car, track)
            try:
                with path.open("r", newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                if rows:
                    best_time = parse_lap_time(rows[0].get("completed_lap_time_ms"))
                    telemetry = [
                        {
                            key: value
                            for key, value in row.items()
                            if key != "completed_lap_time_ms"
                        }
                        for row in rows
                    ]
                    positions = self._positions(telemetry)
                    if (
                        best_time is None
                        or best_time < MIN_VALID_LAP_TIME_MS
                        or len(positions) < 2
                        or max(positions) - min(positions) < MIN_LAP_POSITION_SPAN
                    ):
                        print(
                            f"Best time loaded from {path}, but its telemetry trace "
                            f"has only {len(positions)} position samples or incomplete "
                            "lap coverage. It cannot be plotted until matching or "
                            "faster telemetry is recorded.",
                            flush=True,
                        )
                        telemetry = []
                    else:
                        telemetry = annotate_corner_numbers(telemetry)
                    record = LapRecord(best_time, telemetry)
            except (OSError, csv.Error):
                record = None
            self.records[key] = record
        return self.records[key]

    def last_lap(self, car: str, track: str) -> LapRecord | None:
        """Load the most recently completed lap for plotting and analysis."""
        key = (car, track)
        if key not in self.last_records:
            record: LapRecord | None = None
            path = self.last_path_for(car, track)
            try:
                with path.open("r", newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                if rows:
                    lap_time = parse_lap_time(rows[0].get("completed_lap_time_ms"))
                    telemetry = [
                        {
                            field: value
                            for field, value in row.items()
                            if field != "completed_lap_time_ms"
                        }
                        for row in rows
                    ]
                    positions = self._positions(telemetry)
                    if (
                        lap_time is None
                        or lap_time < MIN_VALID_LAP_TIME_MS
                        or len(positions) < 2
                        or max(positions) - min(positions) < MIN_LAP_POSITION_SPAN
                    ):
                        telemetry = []
                    else:
                        telemetry = annotate_corner_numbers(telemetry)
                    record = LapRecord(lap_time, telemetry)
            except (OSError, csv.Error):
                record = None
            self.last_records[key] = record
        return self.last_records[key]

    def save_last_lap(
        self,
        car: str,
        track: str,
        lap_time: int,
        telemetry: list[dict[str, Any]],
    ) -> Path | None:
        """Overwrite the per-car/track CSV with the latest valid completed lap."""
        positions = self._positions(telemetry)
        if (
            lap_time < MIN_VALID_LAP_TIME_MS
            or len(positions) < 2
            or max(positions) - min(positions) < MIN_LAP_POSITION_SPAN
        ):
            return None
        path = self.last_path_for(car, track)
        self._write_lap_csv(path, lap_time, telemetry)
        self.last_records[(car, track)] = LapRecord(
            lap_time, [dict(sample) for sample in telemetry]
        )
        return path

    def save_if_better(
        self,
        car: str,
        track: str,
        lap_time: int,
        telemetry: list[dict[str, Any]],
    ) -> tuple[LapRecord | None, Path | None]:
        """Save all samples only when this valid lap beats the stored best."""
        previous_best = self.best_lap(car, track)
        if lap_time < MIN_VALID_LAP_TIME_MS:
            return previous_best, None
        previous_time = previous_best.lap_time_ms if previous_best else None
        faster = previous_time is None or lap_time < previous_time
        if not faster:
            return previous_best, None
        positions = self._positions(telemetry)
        if len(positions) < 2 or max(positions) - min(positions) < MIN_LAP_POSITION_SPAN:
            return previous_best, None

        path = self.path_for(car, track)
        self._write_lap_csv(path, lap_time, telemetry)

        best_record = LapRecord(lap_time, [dict(sample) for sample in telemetry])
        self.records[(car, track)] = best_record
        return best_record, path

    @staticmethod
    def _write_lap_csv(
        path: Path,
        lap_time: int,
        telemetry: list[dict[str, Any]],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        telemetry_fields = list(
            dict.fromkeys(key for sample in telemetry for key in sample)
        )
        fieldnames = ["completed_lap_time_ms", *telemetry_fields]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for sample in telemetry:
                writer.writerow(
                    {"completed_lap_time_ms": lap_time, **sample}
                )

    @staticmethod
    def _positions(telemetry: list[dict[str, Any]]) -> list[float]:
        positions: list[float] = []
        for sample in telemetry:
            try:
                position = float(sample["car_position"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(position):
                positions.append(position)
        return positions

class LapSamples:
    """Current and last lap samples plus the loaded best lap."""

    def __init__(
        self,
        on_valid_lap: Callable[[str, str, LapRecord, LapRecord | None], None]
        | None = None,
    ) -> None:
        self.current_telemetry: list[dict[str, Any]] = []
        self.current_map_trace: deque[tuple[float, float, float, float, float]] = deque()
        self.last_lap: LapRecord | None = None
        self.best_lap: LapRecord | None = None
        self.last_position: float | None = None
        self.completed_laps: int | None = None
        self.lap_counter_at_start: int | None = None
        self.current_lap_time: int | None = None
        self.last_lap_time: int | None = None
        self.observed_last_lap_time: int | None = None
        self.pending_lap: PendingLap | None = None
        self.lap_started = False
        self.car = ""
        self.track = ""
        self.on_valid_lap = on_valid_lap

    def recent_map_trace(
        self,
        seconds: float = 10.0,
    ) -> list[tuple[float, float, float, float, float]]:
        """Return current-lap X/Z controls received within the time window."""
        cutoff = time.monotonic() - seconds
        while self.current_map_trace and self.current_map_trace[0][0] < cutoff:
            self.current_map_trace.popleft()
        return list(self.current_map_trace)

    def _finish_lap(
        self,
        lap_time: int | None,
        store: BestLapStore,
        telemetry: list[dict[str, Any]] | None = None,
        lap_started: bool | None = None,
    ) -> None:
        """Keep a completed lap and save it if it is a new best."""
        rows = self.current_telemetry if telemetry is None else telemetry
        started = self.lap_started if lap_started is None else lap_started
        positions = store._positions(rows)
        if (
            not started
            or lap_time is None
            or lap_time < MIN_VALID_LAP_TIME_MS
            or len(positions) < 2
            or max(positions) - min(positions) < MIN_LAP_POSITION_SPAN
        ):
            return

        rows = annotate_corner_numbers(rows)
        last_path = store.save_last_lap(
            self.car,
            self.track,
            lap_time,
            rows,
        )
        self.last_lap = LapRecord(lap_time, [dict(row) for row in rows])
        self.last_lap_time = lap_time
        if last_path is not None:
            print(
                f"Last completed lap saved: {last_path}",
                flush=True,
            )

        self.best_lap, saved_path = store.save_if_better(
            self.car,
            self.track,
            lap_time,
            rows,
        )
        if saved_path is not None:
            print(
                f"New best lap: {format_lap_time(lap_time)}; saved {saved_path}",
                flush=True,
            )
        if self.on_valid_lap is not None:
            self.on_valid_lap(
                self.car,
                self.track,
                self.last_lap,
                self.best_lap,
            )

    def add_packet(self, packet: bytes, store: BestLapStore) -> bool:
        """Consume a packet and update the current, last, and best lap data."""
        try:
            value: Any = json.loads(packet)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(value, dict):
            return False

        try:
            position = float(value["car_position"])
            speed = float(value["speed_kmh"])
        except (KeyError, TypeError, ValueError):
            return False
        if not math.isfinite(position) or not math.isfinite(speed):
            return False
        if not 0.0 <= position <= 1.0 or speed < 0.0:
            return False

        lap_value = value.get("completed_laps")
        try:
            completed_laps = int(lap_value) if lap_value is not None else None
        except (TypeError, ValueError, OverflowError):
            completed_laps = None

        car = str(value.get("car", self.car))
        track = str(value.get("track", self.track))
        if self.car and (car != self.car or track != self.track):
            self.current_telemetry.clear()
            self.current_map_trace.clear()
            self.last_lap = None
            self.lap_started = False
            self.last_position = None
            self.completed_laps = None
            self.lap_counter_at_start = None
            self.pending_lap = None
            self.last_lap_time = None
            self.observed_last_lap_time = None
        self.car = car
        self.track = track
        self.best_lap = store.best_lap(self.car, self.track)
        if self.last_lap is None:
            self.last_lap = store.last_lap(self.car, self.track)
            if self.last_lap is not None:
                self.last_lap_time = self.last_lap.lap_time_ms

        previous_current_lap_time = self.current_lap_time
        previous_observed_last_time = self.observed_last_lap_time
        self.current_lap_time = (
            parse_lap_time(value.get("current_lap_time"))
            or parse_lap_time(value.get("current_lap_time_text"))
        )
        observed_last_time = (
            parse_lap_time(value.get("last_lap_time"))
            or parse_lap_time(value.get("last_lap_time_text"))
        )
        self.observed_last_lap_time = observed_last_time
        if (
            self.last_lap_time is None
            and observed_last_time is not None
            and observed_last_time >= MIN_VALID_LAP_TIME_MS
        ):
            self.last_lap_time = observed_last_time

        def append_sample() -> None:
            sample = {
                "received_at_utc": datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                ),
                **value,
            }
            self.current_telemetry.append(sample)
            x = _finite_number(value.get("x"))
            z = _finite_number(value.get("z"))
            if x is not None and z is not None:
                throttle = _finite_number(value.get("throttle")) or 0.0
                brake = _finite_number(value.get("brake")) or 0.0
                self.current_map_trace.append(
                    (
                        time.monotonic(),
                        x,
                        z,
                        min(1.0, max(0.0, throttle)),
                        min(1.0, max(0.0, brake)),
                    )
                )
            self.recent_map_trace()
            if position <= 0.05:
                self.lap_started = True

        # AC lowers completed_laps when a session is restarted. Discard the
        # in-progress trace and seed a fresh buffer without touching valid laps.
        if (
            self.completed_laps is not None
            and completed_laps is not None
            and completed_laps < self.completed_laps
        ):
            self.current_telemetry.clear()
            self.current_map_trace.clear()
            self.pending_lap = None
            self.lap_started = False
            self.completed_laps = completed_laps
            self.lap_counter_at_start = completed_laps
            self.last_position = position
            append_sample()
            return True

        if self.completed_laps is None and completed_laps is not None:
            self.completed_laps = completed_laps
        if self.lap_counter_at_start is None:
            self.lap_counter_at_start = completed_laps

        # A normalized wrap starts a completion candidate. Confirm it with AC's
        # lap counter or last-lap time before promoting it to last/best.
        if self.pending_lap is not None:
            pending = self.pending_lap
            counter_confirms = (
                completed_laps is not None
                and pending.counter_at_start is not None
                and completed_laps > pending.counter_at_start
            )
            last_time_confirms = is_new_last_lap_time(
                observed_last_time,
                pending.last_time_before_wrap,
                pending.current_time_before_wrap,
            )
            if counter_confirms or last_time_confirms:
                completed_time = (
                    observed_last_time
                    if last_time_confirms
                    else pending.current_time_before_wrap or observed_last_time
                )
                self._finish_lap(
                    completed_time,
                    store,
                    pending.telemetry,
                    pending.started,
                )
                self.pending_lap = None
                if completed_laps is not None:
                    self.lap_counter_at_start = completed_laps
            elif time.monotonic() >= pending.expires_at:
                self.pending_lap = None

        wrapped = (
            self.last_position is not None
            and self.last_position - position > 0.5
        )
        if wrapped:
            candidate = PendingLap(
                telemetry=self.current_telemetry,
                started=self.lap_started,
                counter_at_start=self.lap_counter_at_start,
                last_time_before_wrap=previous_observed_last_time,
                current_time_before_wrap=previous_current_lap_time,
                expires_at=time.monotonic() + 0.75,
            )
            self.current_telemetry = []
            self.current_map_trace.clear()
            self.lap_started = False
            counter_confirms = (
                completed_laps is not None
                and candidate.counter_at_start is not None
                and completed_laps > candidate.counter_at_start
            )
            last_time_confirms = is_new_last_lap_time(
                observed_last_time,
                previous_observed_last_time,
                previous_current_lap_time,
            )
            if counter_confirms or last_time_confirms:
                completed_time = (
                    observed_last_time
                    if last_time_confirms
                    else previous_current_lap_time or observed_last_time
                )
                self._finish_lap(
                    completed_time,
                    store,
                    candidate.telemetry,
                    candidate.started,
                )
            else:
                self.pending_lap = candidate
            self.lap_counter_at_start = completed_laps

        self.last_position = position
        if completed_laps is not None:
            self.completed_laps = completed_laps
        append_sample()
        return True
