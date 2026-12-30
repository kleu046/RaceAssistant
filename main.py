"""Run the RaceAssistant UDP receiver and live telemetry display."""

from __future__ import annotations

import argparse

# Keep the previous single-file imports available for callers and scripts.
from raceassistant.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_DATAGRAM_SIZE,
    MIN_LAP_POSITION_SPAN,
    MIN_VALID_LAP_TIME_MS,
    PREVIEW_BYTES,
    RECORD_DIRECTORY,
    RACE_ENGINEER_MODEL,
    RACE_ENGINEER_SPEECH_MODEL,
)
from raceassistant.engineer import (
    LocalRaceEngineer,
    race_engineer_payload,
    summarize_lap_for_engineer,
)
from raceassistant.laps import BestLapStore, LapSamples
from raceassistant.models import LapRecord, PendingLap
from raceassistant.plotting import plot_live
from raceassistant.receiver import receive
from raceassistant.telemetry import (
    _finite_number,
    _percentile,
    _sample_lateral_g,
    _smooth_signal,
    annotate_corner_numbers,
    format_lap_time,
    format_packet,
    is_new_last_lap_time,
    parse_lap_time,
    safe_name,
    suppress_isolated_spikes,
    telemetry_series,
    track_map_corner_labels,
    track_map_series,
)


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
