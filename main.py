"""Receive and display Assetto Corsa telemetry."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import deque
import csv
import json
import math
import queue
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import ollama
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.animation import FuncAnimation


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 20777
MAX_DATAGRAM_SIZE = 65_535
PREVIEW_BYTES = 48
RECORD_DIRECTORY = Path(__file__).resolve().parent / "record"
MIN_VALID_LAP_TIME_MS = 15_000
MIN_LAP_POSITION_SPAN = 0.95
RACE_ENGINEER_MODEL = "qwen3.5:4b"
RACE_ENGINEER_SPEECH_MODEL = "phonon"


def format_packet(packet: bytes) -> str:
    """Show JSON/text packets as text and binary packets as a short hex preview."""
    try:
        text = packet.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        text = ""

    if text:
        try:
            value: Any = json.loads(text)
        except json.JSONDecodeError:
            if text.isprintable():
                return text[:1000] + ("…" if len(text) > 1000 else "")
        else:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    preview = packet[:PREVIEW_BYTES].hex(" ")
    if len(packet) > PREVIEW_BYTES:
        preview += " …"
    return f"<binary packet: {len(packet)} bytes; hex: {preview}>"


def parse_lap_time(value: Any) -> int | None:
    """Convert an AC millisecond time to an optional positive integer."""
    try:
        if isinstance(value, str) and ":" in value:
            parts = value.strip().split(":")
            if len(parts) == 3:
                minutes, seconds, millis = (int(part) for part in parts)
                milliseconds = (minutes * 60 + seconds) * 1000 + millis
            elif len(parts) == 2:
                minutes, seconds = parts
                milliseconds = round((int(minutes) * 60 + float(seconds)) * 1000)
            else:
                return None
        else:
            milliseconds = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return milliseconds if milliseconds > 0 else None


def format_lap_time(milliseconds: int | None) -> str:
    """Format an integer millisecond lap time as M:SS.mmm."""
    if milliseconds is None:
        return "--:--.---"
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{minutes}:{seconds:02d}.{millis:03d}"


def is_new_last_lap_time(
    last_time: int | None,
    previous_last_time: int | None,
    current_time_before_wrap: int | None,
) -> bool:
    """Recognize an updated last-lap field without accepting stale reset data."""
    if last_time is None or last_time == previous_last_time:
        return False
    if previous_last_time is not None:
        return True
    return (
        current_time_before_wrap is not None
        and current_time_before_wrap >= MIN_VALID_LAP_TIME_MS
        and abs(last_time - current_time_before_wrap) <= 3_000
    )


def safe_name(value: str) -> str:
    """Make a car or track identifier safe for a filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return cleaned or "unknown"


@dataclass
class LapRecord:
    lap_time_ms: int | None
    telemetry: list[dict[str, Any]]


@dataclass
class PendingLap:
    telemetry: list[dict[str, Any]]
    started: bool
    counter_at_start: int | None
    last_time_before_wrap: int | None
    current_time_before_wrap: int | None
    expires_at: float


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


def summarize_lap_for_engineer(
    telemetry: list[dict[str, Any]],
    bin_count: int = 50,
) -> list[dict[str, Any]]:
    """Reduce a completed telemetry trace to small normalized-position bins."""
    buckets: list[dict[str, list[float]]] = [dict() for _ in range(bin_count)]
    for sample in telemetry:
        try:
            position = float(sample["car_position"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(position) or not 0.0 <= position <= 1.0:
            continue
        index = min(bin_count - 1, int(position * bin_count))
        bucket = buckets[index]
        for field in ("speed_kmh", "throttle", "brake", "steer"):
            try:
                number = float(sample[field])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(number):
                bucket.setdefault(field, []).append(number)

        lap_time = parse_lap_time(
            sample.get("current_lap_time")
            or sample.get("current_lap_time_text")
        )
        if lap_time is not None:
            bucket.setdefault("lap_time_ms", []).append(float(lap_time))
        try:
            gear = float(sample["gear"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(gear):
            # AC encodes reverse=0, neutral=1, first=2.
            bucket.setdefault("gear", []).append(gear - 1)

    summarized: list[dict[str, Any]] = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        row: dict[str, Any] = {
            "position": f"{index / bin_count:.2f}-{(index + 1) / bin_count:.2f}"
        }
        for field, values in bucket.items():
            if field == "gear":
                row["gear_mode"] = max(set(values), key=values.count)
            else:
                row[f"{field}_mean"] = round(sum(values) / len(values), 1)
        if bucket.get("throttle"):
            values = bucket["throttle"]
            row["full_throttle_pct"] = round(
                sum(value >= 0.95 for value in values) * 100 / len(values)
            )
        if bucket.get("brake"):
            values = bucket["brake"]
            row["braking_pct"] = round(
                sum(value > 0.05 for value in values) * 100 / len(values)
            )
        summarized.append(row)
    return summarized


def race_engineer_payload(
    car: str,
    track: str,
    last_lap: LapRecord,
    best_lap: LapRecord | None,
) -> dict[str, Any]:
    """Build a compact last-versus-best comparison for the local model."""
    last_trace = summarize_lap_for_engineer(last_lap.telemetry)
    best_trace = (
        summarize_lap_for_engineer(best_lap.telemetry)
        if best_lap is not None and best_lap.telemetry
        else []
    )
    if best_trace:
        best_by_position = {row["position"]: row for row in best_trace}
        for row in last_trace:
            best_row = best_by_position.get(row["position"])
            last_time = row.get("lap_time_ms_mean")
            best_time = best_row.get("lap_time_ms_mean") if best_row else None
            if last_time is not None and best_time is not None:
                row["elapsed_delta_vs_best_ms"] = round(last_time - best_time)
    return {
        "car": car,
        "track": track,
        "last_lap_time_ms": last_lap.lap_time_ms,
        "best_lap_time_ms": best_lap.lap_time_ms if best_lap else None,
        "best_trace_available": bool(best_trace),
        "bin_width": round(1 / 50, 2),
        "last_lap": last_trace,
        "best_lap": best_trace,
    }


class LocalRaceEngineer:
    """Ask local Ollama for lap advice and speak it without blocking telemetry."""

    def __init__(self) -> None:
        self.requests: queue.Queue[
            tuple[str, str, LapRecord, LapRecord | None]
        ] = queue.Queue()
        self.speech_requests: queue.Queue[str] = queue.Queue()
        worker = threading.Thread(target=self._work, daemon=True)
        worker.start()
        speech_worker = threading.Thread(target=self._speak_work, daemon=True)
        speech_worker.start()

    def submit(
        self,
        car: str,
        track: str,
        last_lap: LapRecord,
        best_lap: LapRecord | None,
    ) -> None:
        """Queue one completed-lap analysis without blocking the plot loop."""
        self.requests.put((car, track, last_lap, best_lap))
        print(
            "Race engineer: analyzing the completed lap for "
            f"{car} at {track} ({format_lap_time(last_lap.lap_time_ms)})...",
            flush=True,
        )

    def _work(self) -> None:
        while True:
            car, track, last_lap, best_lap = self.requests.get()
            try:
                payload = race_engineer_payload(car, track, last_lap, best_lap)
                feedback = self._analyze(payload)
                print(feedback, flush=True)
                spoken_advice = self._spoken_advice(feedback)
                if spoken_advice:
                    self.speech_requests.put(spoken_advice)
            except Exception as error:
                print(f"Race engineer error: {error}", flush=True)
            finally:
                self.requests.task_done()

    def _speak_work(self) -> None:
        while True:
            advice = self.speech_requests.get()
            try:
                result = subprocess.run(
                    ["ollama", "run", RACE_ENGINEER_SPEECH_MODEL, advice],
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if result.returncode != 0:
                    detail = result.stderr.strip() or f"exit code {result.returncode}"
                    print(f"Race engineer speech error: {detail}", flush=True)
            except OSError as error:
                print(f"Race engineer speech error: {error}", flush=True)
            finally:
                self.speech_requests.task_done()

    @staticmethod
    def _spoken_advice(feedback: str) -> str | None:
        """Return only successful advice, without the terminal metadata line."""
        _prefix, separator, advice = feedback.partition("\n")
        if separator and advice.startswith("Focus "):
            return advice
        return None

    @staticmethod
    def _analyze(payload: dict[str, Any]) -> str:
        system_prompt = (
            "You are a thoughtful sim-racing race engineer. Compare the driver's "
            "last completed lap with their best lap for this exact car and track. "
            "Use lap time, elapsed delta by normalized position, speed, throttle, "
            "brake, gear, and steering evidence. Reason carefully, but do not show "
            "private chain-of-thought. Give just the single most useful, testable "
            "focus for the lap that has just started. Name the location by track "
            "turn number (for example, Turn 4 or T4) when the track and telemetry "
            "support that mapping. Never output normalized-position decimals. If "
            "you cannot confidently map it to a turn, describe the braking or "
            "acceleration zone without guessing a number. Give the telemetry "
            "evidence and one specific experiment. Do not "
            "invent corner names, braking markers, track layout, or guaranteed gains. "
            "Only claim time loss where the elapsed delta supports it. Identical "
            "traces or a 0 ms delta mean no measured loss, not proof of optimal "
            "driving. Do not label a gear or line optimal from these signals alone. "
            "If the best trace is unavailable, say so briefly and keep the advice "
            "cautious. Return JSON with string fields: location, evidence, experiment."
        )
        try:
            response = ollama.chat(
                model=RACE_ENGINEER_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(payload, separators=(",", ":")),
                    },
                ],
                stream=False,
                format="json",
                think=False,
                options={"temperature": 0.2},
                keep_alive="10m",
            )
        except ollama.ResponseError as error:
            return (
                f"Race engineer Ollama error ({error.status_code}): {error.error}"
            )
        except ConnectionError as error:
            return f"Race engineer could not connect to local Ollama: {error}"

        content = response.message.content.strip()
        prefix = (
            f"Race engineer | {payload['car']} — {payload['track']} | "
            f"Last {format_lap_time(payload['last_lap_time_ms'])}"
        )
        if not content:
            return f"{prefix}\nQwen returned no final answer."
        try:
            advice = json.loads(content)
        except json.JSONDecodeError:
            return f"{prefix}\n{content}"
        if not isinstance(advice, dict):
            return f"{prefix}\nQwen returned an unexpected response format: {content}"
        location = (
            advice.get("location")
            or advice.get("turn")
            or advice.get("position")
            or advice.get("position_range")
            or "location unclear"
        )
        evidence = (
            advice.get("evidence")
            or advice.get("observation")
            or "No telemetry evidence returned."
        )
        experiment = (
            advice.get("experiment")
            or advice.get("recommendation")
            or "Review the traces before changing technique."
        )
        return f"{prefix}\nFocus {location}: {evidence} Try: {experiment}"


def receive(host: str, port: int) -> None:
    """Listen for datagrams and print them for diagnostics."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        print(f"Listening for UDP telemetry on {host}:{port} (Ctrl+C to stop)")
        try:
            while True:
                packet, sender = sock.recvfrom(MAX_DATAGRAM_SIZE)
                timestamp = datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                )
                print(
                    f"{timestamp}  {sender[0]}:{sender[1]}  {format_packet(packet)}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\nStopped listening.")


def suppress_isolated_spikes(
    values: list[float],
    *,
    minimum_jump: float = 0.25,
    neighbor_tolerance: float = 0.1,
) -> list[float]:
    """Replace a one-sample spike when both neighboring values agree."""
    filtered = values.copy()
    for index in range(1, len(values) - 1):
        previous = values[index - 1]
        current = values[index]
        following = values[index + 1]
        if (
            abs(previous - following) <= neighbor_tolerance
            and abs(current - previous) >= minimum_jump
            and abs(current - following) >= minimum_jump
        ):
            filtered[index] = (previous + following) / 2
    return filtered


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _sample_lateral_g(sample: dict[str, Any]) -> float | None:
    """Read lateral acceleration from the explicit field or AC's acc_g vector."""
    direct = _finite_number(sample.get("lateral_g", sample.get("acc_g_x")))
    if direct is not None:
        return direct
    vector: Any = sample.get("acc_g")
    if isinstance(vector, str):
        try:
            vector = json.loads(vector)
        except json.JSONDecodeError:
            return None
    if isinstance(vector, (list, tuple)) and vector:
        return _finite_number(vector[0])
    return None


def _smooth_signal(values: list[float | None]) -> list[float | None]:
    """Smooth one-sample noise while retaining missing values."""
    result: list[float | None] = []
    for index, value in enumerate(values):
        neighbors = [
            candidate
            for candidate in values[max(0, index - 1) : min(len(values), index + 2)]
            if candidate is not None
        ]
        result.append(sum(neighbors) / len(neighbors) if neighbors else value)
    return result


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def annotate_corner_numbers(
    telemetry: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect sustained X/Z turns, then number their apexes by lap position.

    Steering and lateral G support the geometry signal. G by itself never
    creates a corner, which filters short lateral-G spikes during corrections.
    """
    annotated = [
        {**sample, "corner_number": None, "corner_apex": False}
        for sample in telemetry
    ]
    positions_by_row = [
        _finite_number(sample.get("car_position")) for sample in telemetry
    ]
    ordered_rows = sorted(
        (
            (position, row_index)
            for row_index, position in enumerate(positions_by_row)
            if position is not None and 0.0 <= position <= 1.0
        ),
        key=lambda item: (item[0], item[1]),
    )
    count = len(ordered_rows)
    if count < 8:
        return annotated

    positions = [position for position, _row_index in ordered_rows]
    row_indices = [row_index for _position, row_index in ordered_rows]
    steer = _smooth_signal(
        [_finite_number(telemetry[row_index].get("steer")) for row_index in row_indices]
    )
    lateral_g = _smooth_signal(
        [_sample_lateral_g(telemetry[row_index]) for row_index in row_indices]
    )
    xz: list[tuple[float, float] | None] = []
    for row_index in row_indices:
        sample = telemetry[row_index]
        x = _finite_number(sample.get("x"))
        z = _finite_number(sample.get("z"))
        xz.append((x, z) if x is not None and z is not None else None)

    # Compare headings on either side of each position. Wrapping the lookup
    # keeps a corner at the start/finish line continuous.
    geometry: list[float | None] = [None] * count
    position_window = 0.004
    for index, position in enumerate(positions):
        before_position = position - position_window
        after_position = position + position_window
        if before_position < 0.0:
            before_index = bisect_right(positions, before_position + 1.0) - 1
        else:
            before_index = bisect_right(positions, before_position) - 1
        if after_position > 1.0:
            after_index = bisect_left(positions, after_position - 1.0)
        else:
            after_index = bisect_left(positions, after_position)
        if before_index < 0:
            before_index = count - 1
        if after_index >= count:
            after_index = 0

        before = xz[before_index]
        pivot = xz[index]
        after = xz[after_index]
        if before is None or pivot is None or after is None:
            continue
        first = (pivot[0] - before[0], pivot[1] - before[1])
        second = (after[0] - pivot[0], after[1] - pivot[1])
        if math.hypot(*first) < 0.15 or math.hypot(*second) < 0.15:
            continue
        cross = first[0] * second[1] - first[1] * second[0]
        dot = first[0] * second[0] + first[1] * second[1]
        geometry[index] = math.atan2(cross, dot)
    geometry = _smooth_signal(geometry)

    steer_values = [abs(value) for value in steer if value is not None]
    g_values = [abs(value) for value in lateral_g if value is not None]
    steer_reference = _percentile(steer_values, 0.90)
    # AC normally reports steering in degrees; accept radians too.
    steer_floor = 0.04 if steer_reference <= 1.5 else 2.5
    steer_threshold = max(steer_floor, steer_reference * 0.18)
    lateral_threshold = max(0.12, _percentile(g_values, 0.90) * 0.10)
    geometry_threshold = math.radians(3.5)
    active: list[bool] = []
    direction: list[int] = []
    score: list[float] = []
    for steer_value, g_value, curve_value in zip(steer, lateral_g, geometry):
        steer_ratio = abs(steer_value or 0.0) / steer_threshold
        g_ratio = abs(g_value or 0.0) / lateral_threshold
        curve_ratio = abs(curve_value or 0.0) / geometry_threshold
        steering_active = steer_ratio >= 1.0
        g_active = g_ratio >= 1.0
        curve_active = curve_ratio >= 1.0
        # Geometry is required; steering or lateral G can support the turn.
        # G alone cannot create a corner on a straight or set its apex.
        active.append(curve_active and (steering_active or g_active))
        direction.append(
            1 if curve_value is not None and curve_value > 0 else -1
        )
        score.append(
            curve_ratio
            + 0.25 * min(steer_ratio, 4.0)
        )

    # Group nearby active samples unless X/Z curvature reverses direction.
    max_gap = 0.005
    groups: list[list[int]] = []
    for index, is_active in enumerate(active):
        if not is_active:
            continue
        if groups:
            previous = groups[-1][-1]
            gap = positions[index] - positions[previous]
            if gap <= max_gap and direction[index] == direction[previous]:
                groups[-1].append(index)
                continue
        groups.append([index])

    # A turn crossing the start/finish line is one corner, not two.
    if len(groups) >= 2:
        first_group, last_group = groups[0], groups[-1]
        wrap_gap = positions[first_group[0]] + 1.0 - positions[last_group[-1]]
        if (
            wrap_gap <= max_gap
            and direction[first_group[0]] == direction[last_group[-1]]
        ):
            groups[0] = last_group + first_group
            groups.pop()

    valid_groups = [group for group in groups if len(group) >= 4]
    numbered_groups: list[tuple[float, int, list[int]]] = []
    for group in valid_groups:
        apex = max(group, key=lambda index: score[index])
        numbered_groups.append((positions[apex], apex, group))
    numbered_groups.sort(key=lambda item: (item[0], item[1]))

    for corner_number, (_apex_position, _apex, group) in enumerate(
        numbered_groups, start=1
    ):
        for ordered_index in group:
            row_index = row_indices[ordered_index]
            annotated[row_index]["corner_number"] = corner_number
        apex_index = max(group, key=lambda index: score[index])
        annotated[row_indices[apex_index]]["corner_apex"] = True
    return annotated


def telemetry_series(
    telemetry: list[dict[str, Any]],
    field: str,
    *,
    ac_gear: bool = False,
) -> tuple[list[float], list[float]]:
    """Get x/y values from a lap's telemetry rows."""
    positions: list[float] = []
    values: list[float] = []
    speeds: list[float | None] = []
    for sample in telemetry:
        try:
            position = float(sample["car_position"])
            value = float(sample[field])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(position) or not math.isfinite(value):
            continue
        try:
            speed = float(sample["speed_kmh"])
        except (KeyError, TypeError, ValueError):
            speed = None
        if speed is not None and not math.isfinite(speed):
            speed = None
        if ac_gear:
            # AC encodes reverse=0, neutral=1, first=2, so show R=-1/N=0.
            value -= 1
        positions.append(position)
        values.append(value)
        speeds.append(speed)

    if field == "throttle":
        values = suppress_isolated_spikes(values)

    if ac_gear:
        index = 0
        while index < len(values):
            if values[index] != 0:
                index += 1
                continue
            run_end = index + 1
            while run_end < len(values) and values[run_end] == 0:
                run_end += 1
            moving = any(
                speed is not None and speed > 8.0
                for speed in speeds[index:run_end]
            )
            if moving and run_end - index < 3:
                previous_gear = values[index - 1] if index > 0 else math.nan
                next_gear = values[run_end] if run_end < len(values) else math.nan
                replacement = (
                    previous_gear
                    if math.isfinite(previous_gear) and previous_gear != 0
                    else next_gear
                )
                for neutral_index in range(index, run_end):
                    values[neutral_index] = replacement
            index = run_end

    valid_rows = [
        (position, value)
        for position, value in zip(positions, values)
        if math.isfinite(position) and math.isfinite(value)
    ]
    return [row[0] for row in valid_rows], [row[1] for row in valid_rows]


def track_map_series(
    telemetry: list[dict[str, Any]],
) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    """Return a flat X/Z track trace and its throttle and brake inputs."""
    coordinates: list[tuple[float, float]] = []
    throttles: list[float] = []
    brakes: list[float] = []
    for sample in telemetry:
        try:
            x, z = (float(sample[field]) for field in ("x", "z"))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (x, z)):
            continue

        controls: list[float] = []
        for field in ("throttle", "brake"):
            try:
                amount = float(sample.get(field, 0.0))
            except (TypeError, ValueError):
                amount = 0.0
            controls.append(
                min(1.0, max(0.0, amount)) if math.isfinite(amount) else 0.0
            )

        coordinates.append((x, z))
        throttles.append(controls[0])
        brakes.append(controls[1])
    if len(coordinates) < 2:
        return [], [], []
    return coordinates, suppress_isolated_spikes(throttles), brakes


def track_map_corner_labels(
    telemetry: list[dict[str, Any]],
) -> list[tuple[int, float, float, float]]:
    """Return turn number, normalized position, and offset X/Z label point."""
    coordinate_rows: list[tuple[int, float, float]] = []
    coordinate_index_by_row: dict[int, int] = {}
    samples_by_corner: dict[
        int, list[tuple[bool, float, int, float, float, float]]
    ] = {}
    for row_index, sample in enumerate(telemetry):
        try:
            x, z = float(sample["x"]), float(sample["z"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) for value in (x, z)):
            continue
        coordinate_index_by_row[row_index] = len(coordinate_rows)
        coordinate_rows.append((row_index, x, z))
        try:
            corner_number = int(sample["corner_number"])
            car_position = float(sample["car_position"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(car_position):
            continue
        lateral_g = _sample_lateral_g(sample)
        steer = _finite_number(sample.get("steer"))
        strength = abs(lateral_g or 0.0) + 0.1 * abs(steer or 0.0)
        samples_by_corner.setdefault(corner_number, []).append(
            (
                sample.get("corner_apex") is True,
                strength,
                row_index,
                x,
                z,
                car_position,
            )
        )
    if not coordinate_rows:
        return []

    x_values = [row[1] for row in coordinate_rows]
    z_values = [row[2] for row in coordinate_rows]
    center_x = sum(x_values) / len(x_values)
    center_z = sum(z_values) / len(z_values)
    offset_distance = max(
        max(x_values) - min(x_values), max(z_values) - min(z_values)
    )
    offset_distance = max(4.0, offset_distance * 0.04)

    labels: list[tuple[int, float, float, float]] = []
    for corner_number in sorted(samples_by_corner):
        corner_samples = samples_by_corner[corner_number]
        apex_samples = [sample for sample in corner_samples if sample[0]]
        _apex, _strength, row_index, x, z, car_position = max(
            apex_samples or corner_samples
        )
        map_index = coordinate_index_by_row[row_index]
        point_count = len(coordinate_rows)
        before = coordinate_rows[(map_index - 4) % point_count]
        after = coordinate_rows[(map_index + 4) % point_count]
        tangent_x = after[1] - before[1]
        tangent_z = after[2] - before[2]
        tangent_length = math.hypot(tangent_x, tangent_z)
        if tangent_length < 0.1:
            tangent_x = coordinate_rows[(map_index + 1) % point_count][1] - x
            tangent_z = coordinate_rows[(map_index + 1) % point_count][2] - z
            tangent_length = math.hypot(tangent_x, tangent_z)
        if tangent_length < 0.1:
            labels.append((corner_number, car_position, x, z))
            continue

        normal_x = -tangent_z / tangent_length
        normal_z = tangent_x / tangent_length
        if (x - center_x) * normal_x + (z - center_z) * normal_z < 0:
            normal_x = -normal_x
            normal_z = -normal_z
        labels.append(
            (
                corner_number,
                car_position,
                x + normal_x * offset_distance,
                z + normal_z * offset_distance,
            )
        )
    return labels


def plot_live(host: str, port: int) -> None:
    """Plot lap telemetry and a numbered X/Z map from the best lap."""
    store = BestLapStore()
    coach = LocalRaceEngineer()
    samples = LapSamples(on_valid_lap=coach.submit)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        sock.setblocking(False)
        print(f"Plotting live telemetry on {host}:{port} (close the window to stop)")

        figure_color = "#0B1118"
        axes_color = "#141E29"
        grid_color = "#30404F"
        text_color = "#E2EAF2"
        spine_color = "#455667"
        throttle_cmap = LinearSegmentedColormap.from_list(
            "dark_throttle", ["#173B5A", "#27B5FF"]
        )
        brake_cmap = LinearSegmentedColormap.from_list(
            "dark_brake", ["#512832", "#FF5964"]
        )
        last_throttle_cmap = LinearSegmentedColormap.from_list(
            "last_throttle", ["#AEBBC7", "#000000"]
        )
        last_brake_cmap = LinearSegmentedColormap.from_list(
            "last_brake", ["#9B8400", "#FFF000"]
        )
        current_throttle_cmap = LinearSegmentedColormap.from_list(
            "current_throttle", ["#24482A", "#8CFF54"]
        )
        current_brake_cmap = LinearSegmentedColormap.from_list(
            "current_brake", ["#48204F", "#F36BFF"]
        )

        figure = plt.figure(figsize=(16, 9.5))
        figure.set_facecolor(figure_color)
        grid = figure.add_gridspec(
            4,
            2,
            height_ratios=[0.28, 1, 1, 1],
            width_ratios=[1.15, 1.6],
            hspace=0.48,
            wspace=0.28,
        )
        header_axis = figure.add_subplot(grid[0, :])
        speed_axis = figure.add_subplot(grid[1, 0])
        controls_axis = figure.add_subplot(grid[2, 0], sharex=speed_axis)
        gear_axis = figure.add_subplot(grid[3, 0], sharex=speed_axis)
        track_axis = figure.add_subplot(grid[1:, 1])
        track_axis.grid(False)
        track_axis.set_axis_off()
        track_axis.set_facecolor(axes_color)
        header_axis.set_axis_off()
        title = header_axis.text(
            0.0,
            0.72,
            "Waiting for telemetry",
            fontsize=12,
            color=text_color,
            transform=header_axis.transAxes,
        )
        lap_times = header_axis.text(
            0.0,
            0.15,
            "",
            fontsize=11,
            color=text_color,
            transform=header_axis.transAxes,
        )
        speed_axis.set_ylabel("Speed (km/h)")
        # speed_axis.set_title("Speed")
        speed_axis.set_ylim(0.0, 350.0)
        controls_axis.set_ylabel("Throttle / Brake")
        # controls_axis.set_title("Throttle / Brake")
        controls_axis.set_ylim(-0.05, 1.05)
        gear_axis.set_ylabel("Gear (R=-1, N=0)")
        # gear_axis.set_title("Gear")
        gear_axis.set_ylim(-1.5, 6.5)
        gear_axis.set_yticks(range(-1, 7), ["R", "N", "1", "2", "3", "4", "5", "6"])

        lap_styles = (
            ("Current", "#55C8FF", "-"),
            ("Last", "#FFB45C", "--"),
            ("Best", "#65E6B7", ":"),
        )
        speed_lines: dict[str, Any] = {}
        throttle_lines: dict[str, Any] = {}
        brake_lines: dict[str, Any] = {}
        gear_lines: dict[str, Any] = {}
        for label, color, linestyle in lap_styles:
            marker = "." if label == "Current" else None
            (speed_lines[label],) = speed_axis.plot(
                [], [], color=color, linestyle=linestyle, marker=marker,
                linewidth=1.2, markersize=3.5, label=label
            )
            (throttle_lines[label],) = controls_axis.plot(
                [], [], color=color, linestyle="-", marker=marker,
                linewidth=1.2, markersize=3.5, label=f"{label} throttle"
            )
            (brake_lines[label],) = controls_axis.plot(
                [], [], color=color, linestyle="--", marker=marker,
                linewidth=1.2, markersize=3.5, label=f"{label} brake"
            )
            (gear_lines[label],) = gear_axis.plot(
                [], [], color=color, linestyle=linestyle, marker=marker,
                linewidth=1.2, markersize=3.5, drawstyle="steps-post", label=label
            )
        (track_line,) = track_axis.plot([], [], color="#B8C5D3", linewidth=13.0)
        current_throttle_overlay = LineCollection([], linewidths=3.2, zorder=8)
        current_brake_overlay = LineCollection([], linewidths=3.2, zorder=8)
        track_axis.add_collection(current_throttle_overlay)
        track_axis.add_collection(current_brake_overlay)
        (current_position_marker,) = track_axis.plot(
            [],
            [],
            linestyle="None",
            marker="o",
            markersize=8,
            markerfacecolor="#FFFFFF",
            markeredgecolor="#101820",
            markeredgewidth=1.5,
            zorder=12,
        )

        for axis in (speed_axis, controls_axis, gear_axis):
            axis.set_facecolor(axes_color)
            axis.set_xlim(0.0, 1.0)
            axis.set_xticks([i / 10 for i in range(11)])
            axis.grid(True, color=grid_color, alpha=0.75, linewidth=0.7)
            axis.tick_params(colors=text_color, labelcolor=text_color)
            show_x_ticks = axis is gear_axis
            axis.tick_params(
                axis="x",
                which="both",
                bottom=show_x_ticks,
                top=False,
                labelbottom=show_x_ticks,
            )
            axis.xaxis.label.set_color(text_color)
            axis.yaxis.label.set_color(text_color)
            for spine in axis.spines.values():
                spine.set_color(spine_color)
        legend_options = {
            "loc": "lower left",
            "bbox_to_anchor": (0.0, 1.02),
            "borderaxespad": 0.0,
            "ncols": 3,
            "fontsize": 8,
        }
        for axis in (speed_axis, controls_axis, gear_axis):
            legend = axis.legend(**legend_options)
            legend.get_frame().set_facecolor(axes_color)
            legend.get_frame().set_edgecolor(spine_color)
            for legend_text in legend.get_texts():
                legend_text.set_color(text_color)
        figure.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.07)
        speed_limit = 350.0
        gear_min, gear_max = -1, 6
        plotted_best: LapRecord | None = None
        plotted_last: LapRecord | None = None
        track_overlays: list[LineCollection] = []
        last_track_overlays: list[LineCollection] = []
        track_corner_texts: list[Any] = []

        def update(_frame: int) -> tuple[Any, ...]:
            nonlocal speed_limit, gear_min, gear_max, plotted_best, plotted_last
            while True:
                try:
                    packet, _sender = sock.recvfrom(MAX_DATAGRAM_SIZE)
                except BlockingIOError:
                    break
                samples.add_packet(packet, store)

            laps = {
                "Current": samples.current_telemetry,
                "Last": samples.last_lap.telemetry if samples.last_lap else [],
                "Best": samples.best_lap.telemetry if samples.best_lap else [],
            }
            all_speeds: list[float] = []
            all_gears: list[float] = []
            artists: list[Any] = [
                title,
                lap_times,
                track_line,
                current_throttle_overlay,
                current_brake_overlay,
                current_position_marker,
                *track_corner_texts,
            ]
            for label, telemetry in laps.items():
                x, y = telemetry_series(telemetry, "speed_kmh")
                speed_lines[label].set_data(x, y)
                all_speeds.extend(y)
                artists.append(speed_lines[label])

                x, y = telemetry_series(telemetry, "throttle")
                throttle_lines[label].set_data(x, y)
                artists.append(throttle_lines[label])
                x, y = telemetry_series(telemetry, "brake")
                brake_lines[label].set_data(x, y)
                artists.append(brake_lines[label])

                x, y = telemetry_series(telemetry, "gear", ac_gear=True)
                gear_lines[label].set_data(x, y)
                all_gears.extend(y)
                artists.append(gear_lines[label])

            if samples.best_lap is not plotted_best:
                plotted_best = samples.best_lap
                for overlay in track_overlays:
                    overlay.remove()
                track_overlays.clear()
                for overlay in last_track_overlays:
                    overlay.remove()
                last_track_overlays.clear()
                plotted_last = None
                for corner_text in track_corner_texts:
                    corner_text.remove()
                track_corner_texts.clear()

                best_telemetry = (
                    plotted_best.telemetry if plotted_best is not None else []
                )
                coordinates, throttles, brakes = track_map_series(best_telemetry)
                if coordinates:
                    track_line.set_data(
                        [point[0] for point in coordinates],
                        [point[1] for point in coordinates],
                    )
                    bounds = [
                        (
                            min(point[axis] for point in coordinates),
                            max(point[axis] for point in coordinates),
                        )
                        for axis in range(2)
                    ]
                    spans = [max(high - low, 1.0) for low, high in bounds]
                    margin = max(spans) * 0.04
                    for setter, (low, high) in zip(
                        (track_axis.set_xlim, track_axis.set_ylim), bounds
                    ):
                        setter(low - margin, high + margin)
                    track_axis.invert_yaxis()
                    track_axis.set_aspect("equal", adjustable="box")

                    segments = [
                        (coordinates[index], coordinates[index + 1])
                        for index in range(len(coordinates) - 1)
                    ]
                    for amounts, color_map in (
                        (throttles, throttle_cmap),
                        (brakes, brake_cmap),
                    ):
                        active_segments = []
                        colors = []
                        for index, segment in enumerate(segments):
                            amount = (amounts[index] + amounts[index + 1]) / 2
                            if amount > 0.01:
                                active_segments.append(segment)
                                color = color_map(amount)
                                colors.append(
                                    (color[0], color[1], color[2], amount)
                                )
                        if active_segments:
                            overlay = LineCollection(
                                active_segments,
                                colors=colors,
                                linewidths=13.0,
                            )
                            track_axis.add_collection(overlay)
                            track_overlays.append(overlay)
                    for corner_number, car_position, x, z in track_map_corner_labels(
                        best_telemetry
                    ):
                        corner_text = track_axis.annotate(
                            f"T{corner_number}\n{car_position:.3f}",
                            (x, z),
                            color="#FFFFFF",
                            fontsize=9,
                            fontweight="bold",
                            linespacing=0.9,
                            ha="center",
                            va="center",
                            bbox={
                                "boxstyle": "round,pad=0.35",
                                "facecolor": "#101820",
                                "edgecolor": "#FFD166",
                                "linewidth": 1.4,
                            },
                            zorder=10,
                        )
                        track_corner_texts.append(corner_text)
                else:
                    track_line.set_data([], [])
                    track_axis.set_axis_off()
                artists.extend(track_corner_texts)

            if samples.last_lap is not plotted_last:
                plotted_last = samples.last_lap
                for overlay in last_track_overlays:
                    overlay.remove()
                last_track_overlays.clear()
                best_coordinates = (
                    track_map_series(plotted_best.telemetry)[0]
                    if plotted_best is not None
                    else []
                )
                last_coordinates, last_throttles, last_brakes = track_map_series(
                    plotted_last.telemetry if plotted_last is not None else []
                )
                if best_coordinates and last_coordinates:
                    last_segments = [
                        (last_coordinates[index], last_coordinates[index + 1])
                        for index in range(len(last_coordinates) - 1)
                    ]
                    for amounts, color_map in (
                        (last_throttles, last_throttle_cmap),
                        (last_brakes, last_brake_cmap),
                    ):
                        active_segments = []
                        active_amounts = []
                        for index, segment in enumerate(last_segments):
                            amount = (amounts[index] + amounts[index + 1]) / 2
                            if amount > 0.01:
                                active_segments.append(segment)
                                active_amounts.append(amount)
                        if active_segments:
                            colors = [
                                (*color_map(amount)[:3], amount)
                                for amount in active_amounts
                            ]
                            if color_map is last_throttle_cmap:
                                outline = LineCollection(
                                    active_segments,
                                    colors=[
                                        (0.82, 0.87, 0.92, amount)
                                        for amount in active_amounts
                                    ],
                                    linewidths=4.2,
                                    zorder=4,
                                )
                                track_axis.add_collection(outline)
                                last_track_overlays.append(outline)
                            overlay = LineCollection(
                                active_segments,
                                colors=colors,
                                linewidths=2.0,
                                zorder=5 if color_map is last_throttle_cmap else 6,
                            )
                            track_axis.add_collection(overlay)
                            last_track_overlays.append(overlay)

            recent_trace = samples.recent_map_trace(10.0)
            current_coordinates = [(row[1], row[2]) for row in recent_trace]
            current_segments = [
                (current_coordinates[index], current_coordinates[index + 1])
                for index in range(len(current_coordinates) - 1)
            ]
            for values, color_map, overlay in (
                (
                    [row[3] for row in recent_trace],
                    current_throttle_cmap,
                    current_throttle_overlay,
                ),
                (
                    [row[4] for row in recent_trace],
                    current_brake_cmap,
                    current_brake_overlay,
                ),
            ):
                active_segments = []
                colors = []
                for index, segment in enumerate(current_segments):
                    amount = (values[index] + values[index + 1]) / 2
                    if amount > 0.01:
                        active_segments.append(segment)
                        color = color_map(amount)
                        colors.append((color[0], color[1], color[2], amount))
                overlay.set_segments(active_segments)
                overlay.set_color(colors if colors else "none")
            if current_coordinates:
                current_position_marker.set_data(
                    [current_coordinates[-1][0]],
                    [current_coordinates[-1][1]],
                )
            else:
                current_position_marker.set_data([], [])

            if all_speeds:
                needed_limit = max(
                    50.0,
                    math.ceil(max(all_speeds) * 1.1 / 25.0) * 25.0,
                )
                if needed_limit > speed_limit:
                    speed_limit = needed_limit
                    speed_axis.set_ylim(0.0, speed_limit)
            if all_gears:
                needed_min = min(-1, math.floor(min(all_gears)))
                needed_max = max(6, math.ceil(max(all_gears)))
                if needed_min != gear_min or needed_max != gear_max:
                    gear_min, gear_max = needed_min, needed_max
                    gear_axis.set_ylim(gear_min - 0.5, gear_max + 0.5)
                    ticks = list(range(gear_min, gear_max + 1))
                    labels = ["R" if tick == -1 else "N" if tick == 0 else str(tick) for tick in ticks]
                    gear_axis.set_yticks(ticks, labels)

            if samples.car or samples.track:
                title.set_text(f"{samples.car}  {samples.track}")
            last_time = samples.last_lap_time
            if last_time is None and samples.last_lap is not None:
                last_time = samples.last_lap.lap_time_ms
            best_time = samples.best_lap.lap_time_ms if samples.best_lap else None
            best_trace_note = (
                " (trace unavailable)"
                if samples.best_lap is not None and not samples.best_lap.telemetry
                else ""
            )
            lap_times.set_text(
                f"Last: {format_lap_time(last_time)}  |  "
                f"Current: {format_lap_time(samples.current_lap_time)}  |  "
                f"Best: {format_lap_time(best_time)}{best_trace_note}"
            )
            return tuple(artists)

        animation = FuncAnimation(
            figure,
            update,
            interval=50,
            blit=False,
            cache_frame_data=False,
        )
        # Keep a reference for Matplotlib's animation lifetime.
        _animation = animation
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Assetto Corsa telemetry or print packets for diagnostics."
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"local interface to listen on (default: {DEFAULT_HOST}, all IPv4 interfaces)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"UDP port to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="print received datagrams instead of opening the live graph",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        parser.error("--port must be between 1 and 65535")
    return args


def main() -> None:
    args = parse_args()
    if args.diagnostic:
        receive(args.host, args.port)
    else:
        plot_live(args.host, args.port)


if __name__ == "__main__":
    main()
