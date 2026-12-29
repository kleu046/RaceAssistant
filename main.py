"""Receive and display Assetto Corsa telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 20777
MAX_DATAGRAM_SIZE = 65_535
PREVIEW_BYTES = 48
RECORD_DIRECTORY = Path(__file__).resolve().parent / "record"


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
            minutes, seconds = value.strip().split(":", maxsplit=1)
            milliseconds = round((int(minutes) * 60 + float(seconds)) * 1000)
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


def safe_name(value: str) -> str:
    """Make a car or track identifier safe for a filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return cleaned or "unknown"


@dataclass
class LapRecord:
    lap_time_ms: int | None
    telemetry: list[dict[str, Any]]


class BestLapStore:
    """Load and save each car/track combination's best lap telemetry."""

    def __init__(self, record_directory: Path = RECORD_DIRECTORY) -> None:
        self.record_directory = record_directory
        self.record_directory.mkdir(parents=True, exist_ok=True)
        self.records: dict[tuple[str, str], LapRecord | None] = {}

    def path_for(self, car: str, track: str) -> Path:
        filename = f"{safe_name(car)}__{safe_name(track)}_best.csv"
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
                    record = LapRecord(best_time, telemetry)
            except (OSError, csv.Error):
                record = None
            self.records[key] = record
        return self.records[key]

    def save_if_better(
        self,
        car: str,
        track: str,
        lap_time: int,
        telemetry: list[dict[str, Any]],
    ) -> tuple[LapRecord | None, Path | None]:
        """Save all samples if this completed lap beats the stored best."""
        previous_best = self.best_lap(car, track)
        if (
            previous_best is not None
            and previous_best.lap_time_ms is not None
            and lap_time >= previous_best.lap_time_ms
        ):
            return previous_best, None
        if not telemetry:
            return previous_best, None

        path = self.path_for(car, track)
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

        best_record = LapRecord(lap_time, [dict(sample) for sample in telemetry])
        self.records[(car, track)] = best_record
        return best_record, path


class LapSamples:
    """Current and last lap samples plus the loaded best lap."""

    def __init__(self) -> None:
        self.current_telemetry: list[dict[str, Any]] = []
        self.last_lap: LapRecord | None = None
        self.best_lap: LapRecord | None = None
        self.last_position: float | None = None
        self.completed_laps: int | None = None
        self.current_lap_time: int | None = None
        self.last_lap_time: int | None = None
        self.lap_started = False
        self.pending_position_wrap = False
        self.pending_telemetry: list[dict[str, Any]] | None = None
        self.pending_lap_started = False
        self.car = ""
        self.track = ""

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
        if not started or not rows:
            return

        record = LapRecord(lap_time, [dict(row) for row in rows])
        self.last_lap = record
        if lap_time is None:
            return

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

        car = str(value.get("car", self.car))
        track = str(value.get("track", self.track))
        if self.car and (car != self.car or track != self.track):
            self.current_telemetry.clear()
            self.last_lap = None
            self.pending_telemetry = None
            self.pending_lap_started = False
            self.pending_position_wrap = False
            self.lap_started = False
            self.last_position = None
            self.completed_laps = None
        self.car = car
        self.track = track
        self.best_lap = store.best_lap(self.car, self.track)
        self.current_lap_time = (
            parse_lap_time(value.get("current_lap_time"))
            or parse_lap_time(value.get("current_lap_time_text"))
        )
        self.last_lap_time = (
            parse_lap_time(value.get("last_lap_time"))
            or parse_lap_time(value.get("last_lap_time_text"))
        )

        lap_value = value.get("completed_laps")
        try:
            completed_laps = int(lap_value) if lap_value is not None else None
        except (TypeError, ValueError, OverflowError):
            completed_laps = None

        wrapped = (
            self.last_position is not None
            and self.last_position > 0.5
            and position < 0.2
        )
        counter_changed = (
            self.completed_laps is not None
            and completed_laps is not None
            and completed_laps != self.completed_laps
        )

        if (
            counter_changed
            and not wrapped
            and position > 0.5
            and not self.pending_position_wrap
        ):
            # Keep finished-lap rows until the position wraps, since AC may
            # publish the new last-lap time on that next packet.
            self.pending_telemetry = self.current_telemetry
            self.pending_lap_started = self.lap_started
            self.current_telemetry = []
            self.lap_started = False
            self.pending_position_wrap = True
            self.last_position = position
            if completed_laps is not None:
                self.completed_laps = completed_laps
            return True

        if self.pending_position_wrap and not wrapped:
            self.last_position = position
            if completed_laps is not None:
                self.completed_laps = completed_laps
            return True

        if wrapped and self.pending_position_wrap:
            self._finish_lap(
                self.last_lap_time,
                store,
                self.pending_telemetry or [],
                self.pending_lap_started,
            )
            self.pending_telemetry = None
            self.pending_lap_started = False
            self.current_telemetry.clear()
            self.lap_started = False
            self.pending_position_wrap = False
        elif counter_changed or wrapped:
            self._finish_lap(self.last_lap_time, store)
            self.current_telemetry.clear()
            self.lap_started = False

        self.last_position = position
        if completed_laps is not None:
            self.completed_laps = completed_laps

        sample = {
            "received_at_utc": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            **value,
        }
        self.current_telemetry.append(sample)
        if position <= 0.05:
            self.lap_started = True
        return True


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


def telemetry_series(
    telemetry: list[dict[str, Any]],
    field: str,
    *,
    ac_gear: bool = False,
) -> tuple[list[float], list[float]]:
    """Get x/y values from a lap's telemetry rows."""
    positions: list[float] = []
    values: list[float] = []
    for sample in telemetry:
        try:
            position = float(sample["car_position"])
            value = float(sample[field])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(position) or not math.isfinite(value):
            continue
        if ac_gear:
            # AC encodes reverse=0, neutral=1, first=2, so show R=-1/N=0.
            value -= 1
        positions.append(position)
        values.append(value)
    return positions, values


def plot_live(host: str, port: int) -> None:
    """Plot speed, throttle/brake, and gear for current, last, and best laps."""
    samples = LapSamples()
    store = BestLapStore()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        sock.setblocking(False)
        print(f"Plotting live telemetry on {host}:{port} (close the window to stop)")

        figure = plt.figure(figsize=(11, 9))
        grid = figure.add_gridspec(
            4,
            1,
            height_ratios=[0.28, 1, 1, 1],
            hspace=0.48,
        )
        header_axis = figure.add_subplot(grid[0])
        speed_axis = figure.add_subplot(grid[1])
        controls_axis = figure.add_subplot(grid[2], sharex=speed_axis)
        gear_axis = figure.add_subplot(grid[3], sharex=speed_axis)
        header_axis.set_axis_off()
        title = header_axis.text(
            0.0, 0.72, "Waiting for telemetry", fontsize=12, transform=header_axis.transAxes
        )
        lap_times = header_axis.text(
            0.0, 0.15, "", fontsize=11, transform=header_axis.transAxes
        )
        speed_axis.set_ylabel("Speed (km/h)")
        # speed_axis.set_title("Speed")
        speed_axis.set_ylim(0.0, 350.0)
        controls_axis.set_ylabel("Throttle / Brake")
        # controls_axis.set_title("Throttle / Brake")
        controls_axis.set_ylim(-0.05, 1.05)
        gear_axis.set_ylabel("Gear (R=-1, N=0)")
        # gear_axis.set_title("Gear")
        gear_axis.set_xlabel("Normalized Position")
        gear_axis.set_ylim(-1.5, 6.5)
        gear_axis.set_yticks(range(-1, 7), ["R", "N", "1", "2", "3", "4", "5", "6"])

        lap_styles = (
            ("Current", "tab:blue", "-"),
            ("Last", "tab:orange", "--"),
            ("Best", "tab:green", ":"),
        )
        speed_lines: dict[str, Any] = {}
        throttle_lines: dict[str, Any] = {}
        brake_lines: dict[str, Any] = {}
        gear_lines: dict[str, Any] = {}
        for label, color, linestyle in lap_styles:
            (speed_lines[label],) = speed_axis.plot(
                [], [], color=color, linestyle=linestyle, label=label
            )
            (throttle_lines[label],) = controls_axis.plot(
                [], [], color=color, linestyle="-", label=f"{label} throttle"
            )
            (brake_lines[label],) = controls_axis.plot(
                [], [], color=color, linestyle="--", label=f"{label} brake"
            )
            (gear_lines[label],) = gear_axis.plot(
                [], [], color=color, linestyle=linestyle, drawstyle="steps-post", label=label
            )

        for axis in (speed_axis, controls_axis, gear_axis):
            axis.set_xlim(0.0, 1.0)
            axis.set_xticks([i / 10 for i in range(11)])
            axis.grid(True, alpha=0.3)
        legend_options = {
            "loc": "lower left",
            "bbox_to_anchor": (0.0, 1.02),
            "borderaxespad": 0.0,
            "ncols": 3,
            "fontsize": 8,
        }
        speed_axis.legend(**legend_options)
        controls_axis.legend(**legend_options)
        gear_axis.legend(**legend_options)
        figure.subplots_adjust(left=0.1, right=0.97, top=0.98, bottom=0.07)
        speed_limit = 350.0
        gear_min, gear_max = -1, 6

        def update(_frame: int) -> tuple[Any, ...]:
            nonlocal speed_limit, gear_min, gear_max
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
            artists: list[Any] = [title, lap_times]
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
            lap_times.set_text(
                f"Last: {format_lap_time(last_time)}  |  "
                f"Current: {format_lap_time(samples.current_lap_time)}  |  "
                f"Best: {format_lap_time(best_time)}"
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
        plt.tight_layout()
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
