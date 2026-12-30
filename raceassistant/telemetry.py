"""Telemetry parsing, lap-position analysis, and track-map helpers."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import math
import re
from typing import Any

from .config import MIN_VALID_LAP_TIME_MS, PREVIEW_BYTES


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
