"""Live telemetry charts and the best/last/current track-map overlays."""

from __future__ import annotations

import math
import socket
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from .config import MAX_DATAGRAM_SIZE
from .engineer import LocalRaceEngineer
from .laps import BestLapStore, LapSamples
from .models import LapRecord
from .telemetry import (
    format_lap_time,
    telemetry_series,
    track_map_corner_labels,
    track_map_series,
)


def _record_matches_compound(
    record: LapRecord | None,
    tyre_compound: str,
) -> bool:
    """Only compare records with a known, matching live tyre compound."""
    if record is None or not tyre_compound or not record.tyre_compound:
        return False
    return (
        record.tyre_compound.strip().casefold()
        == tyre_compound.strip().casefold()
    )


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

            matching_last = (
                samples.last_lap
                if _record_matches_compound(samples.last_lap, samples.tyre_compound)
                else None
            )
            matching_best = (
                samples.best_lap
                if _record_matches_compound(samples.best_lap, samples.tyre_compound)
                else None
            )
            laps = {
                "Current": samples.current_telemetry,
                "Last": matching_last.telemetry if matching_last else [],
                "Best": matching_best.telemetry if matching_best else [],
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

            if matching_best is not plotted_best:
                plotted_best = matching_best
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
                    track_axis.set_axis_on()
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

            if matching_last is not plotted_last:
                plotted_last = matching_last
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

            if samples.car or samples.track or samples.tyre_compound:
                compound_label = (
                    f" [{samples.tyre_compound}]" if samples.tyre_compound else ""
                )
                title.set_text(f"{samples.car}{compound_label}  {samples.track}")
            last_time = matching_last.lap_time_ms if matching_last else None
            best_time = matching_best.lap_time_ms if matching_best else None
            best_trace_note = (
                " (trace unavailable)"
                if matching_best is not None and not matching_best.telemetry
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
