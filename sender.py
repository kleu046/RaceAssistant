"""Read Assetto Corsa shared memory on Windows and send it over UDP."""

from __future__ import annotations

import argparse
import json
import socket
import time
from typing import Any

from ac import ACSharedMemory


DEFAULT_PORT = 20777
DEFAULT_RATE = 20.0
STATUS_INTERVAL_SECONDS = 2.0
RECONNECT_INTERVAL_SECONDS = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send Assetto Corsa telemetry to a RaceAssistant UDP receiver."
    )
    parser.add_argument(
        "--target-ip",
        required=True,
        help="LAN IP address of the computer running main.py",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="receiver UDP port"
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_RATE,
        help=f"send rate in packets per second (default: {DEFAULT_RATE:g})",
    )
    args = parser.parse_args()
    if args.port < 1 or args.port > 65535:
        parser.error("--port must be between 1 and 65535")
    if args.rate <= 0:
        parser.error("--rate must be greater than zero")
    return args


def make_payload(static: Any, physics: Any, graphics: Any) -> dict[str, Any]:
    """Select useful fields from the AC shared-memory snapshot."""
    acc_g = [float(component) for component in physics.acc_g]
    return {
        "car": static.car_model,
        "track": static.track,
        "tyre_compound": graphics.tyre_compound,
        "car_position": graphics.normalized_car_position,
        "x": float(graphics.car_coordinates[0]),
        "y": float(graphics.car_coordinates[1]),
        "z": float(graphics.car_coordinates[2]),
        "completed_laps": graphics.completed_laps,
        "current_lap_time": graphics.i_current_time,
        "current_lap_time_text": graphics.current_time,
        "last_lap_time": graphics.i_last_time,
        "last_lap_time_text": graphics.last_time,
        "speed_kmh": physics.speed_kmh,
        "gear": physics.gear,
        "throttle": physics.gas,
        "brake": physics.brake,
        "steer": physics.steer_angle,
        "acc_g": acc_g,
        # Assetto Corsa's first acceleration component is the car's lateral axis.
        "lateral_g": acc_g[0],
    }


def report_status(physics: Any, last_status: float) -> float:
    """Print a short telemetry status every two seconds."""
    now = time.monotonic()
    if now - last_status >= STATUS_INTERVAL_SECONDS:
        print(
            f"Sent: {physics.speed_kmh:.1f} km/h, "
            f"{physics.rpms} rpm, gear {physics.gear}",
            flush=True,
        )
        return now
    return last_status


def main(show_status: bool = False) -> None:
    args = parse_args()
    destination = (args.target_ip, args.port)
    interval = 1.0 / args.rate

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        print(f"Sending AC telemetry to {destination[0]}:{destination[1]}")
        last_status = 0.0

        while True:
            try:
                with ACSharedMemory() as memory:
                    print("Connected to Assetto Corsa shared memory.")
                    while True:
                        started_at = time.monotonic()
                        static, physics, graphics = memory.read_snapshot()
                        payload = json.dumps(
                            make_payload(static, physics, graphics),
                            separators=(",", ":"),
                        ).encode("utf-8")
                        sock.sendto(payload, destination)

                        if show_status:
                            last_status = report_status(physics, last_status)

                        time.sleep(max(0.0, interval - (time.monotonic() - started_at)))
            except FileNotFoundError:
                print(
                    "Assetto Corsa shared memory is not available; "
                    "waiting for an active driving session...",
                    flush=True,
                )
                time.sleep(RECONNECT_INTERVAL_SECONDS)
            except KeyboardInterrupt:
                print("\nStopped sending telemetry.")
                return


if __name__ == "__main__":
    main(show_status=False)
