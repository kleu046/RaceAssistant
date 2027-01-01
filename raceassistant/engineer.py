"""Race-engineer telemetry summaries and asynchronous speech workflow."""

from __future__ import annotations

import json
import math
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
from typing import Any

import ollama

from .config import RACE_ENGINEER_MODEL, RACE_ENGINEER_SPEECH_MODEL
from .models import LapRecord
from .telemetry import format_lap_time, parse_lap_time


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


def summarize_corners_for_engineer(
    telemetry: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize detected corners with telemetry around each apex."""
    grouped: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    positioned_rows: list[tuple[float, dict[str, Any]]] = []
    for sample in telemetry:
        try:
            position = float(sample["car_position"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(position) or not 0.0 <= position <= 1.0:
            continue
        positioned_rows.append((position, sample))
        try:
            corner_value = float(sample["corner_number"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(corner_value) or not corner_value.is_integer():
            continue
        grouped.setdefault(int(corner_value), []).append((position, sample))

    apexes: dict[int, tuple[float, dict[str, Any]]] = {}
    for corner_number, rows in grouped.items():
        apex_rows = [
            (position, sample)
            for position, sample in rows
            if sample.get("corner_apex") is True
        ]
        if apex_rows:
            apexes[corner_number] = apex_rows[0]

    corners: list[dict[str, Any]] = []
    for corner_number, rows in sorted(grouped.items()):
        if corner_number not in apexes:
            continue
        apex_position, apex_sample = apexes[corner_number]

        def offset(position: float) -> float:
            return (position - apex_position + 0.5) % 1.0 - 0.5

        around_apex = sorted(rows, key=lambda row: offset(row[0]))

        def value(sample: dict[str, Any], field: str) -> float | None:
            try:
                number = float(sample[field])
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
            return number if math.isfinite(number) else None

        corner_offsets = [offset(position) for position, _sample in around_apex]
        previous_offsets = [
            offset(other_position)
            for other_number, (other_position, _sample) in apexes.items()
            if other_number != corner_number and offset(other_position) < 0.0
        ]
        following_offsets = [
            offset(other_position)
            for other_number, (other_position, _sample) in apexes.items()
            if other_number != corner_number and offset(other_position) > 0.0
        ]
        previous_apex = max(previous_offsets, default=-0.5)
        following_apex = min(following_offsets, default=0.5)
        context_start = max(-0.12, min(corner_offsets) - 0.04, previous_apex / 2)
        context_end = min(0.12, max(corner_offsets) + 0.04, following_apex / 2)
        context_rows = sorted(
            (
                (offset(position), sample)
                for position, sample in positioned_rows
                if context_start <= offset(position) <= context_end
            ),
            key=lambda row: row[0],
        )

        brakes = [
            brake
            for _position, sample in around_apex
            if (brake := value(sample, "brake")) is not None
        ]
        throttles = [
            throttle
            for _position, sample in around_apex
            if (throttle := value(sample, "throttle")) is not None
        ]
        braking_rows = [
            (relative_position, sample)
            for relative_position, sample in context_rows
            if relative_position <= 0.0
            and (brake := value(sample, "brake")) is not None
            and brake > 0.05
        ]
        throttle_rows = [
            (relative_position, sample)
            for relative_position, sample in context_rows
            if relative_position >= 0.0
            and (throttle := value(sample, "throttle")) is not None
            and throttle >= 0.95
        ]
        apex_speed = value(apex_sample, "speed_kmh")
        entry_position = around_apex[0][0]
        exit_position = around_apex[-1][0]
        brake_start_position = (
            (apex_position + braking_rows[0][0]) % 1.0 if braking_rows else None
        )
        throttle_pickup_position = (
            (apex_position + throttle_rows[0][0]) % 1.0 if throttle_rows else None
        )
        entry_speed = value(around_apex[0][1], "speed_kmh")
        exit_speed = value(around_apex[-1][1], "speed_kmh")
        corner: dict[str, Any] = {
            "turn_index": corner_number,
            "apex_position": round(apex_position, 4),
            "entry_position": round(entry_position, 4),
            "exit_position": round(exit_position, 4),
            "brake_start_position": (
                round(brake_start_position, 4)
                if brake_start_position is not None
                else None
            ),
            "throttle_pickup_position": (
                round(throttle_pickup_position, 4)
                if throttle_pickup_position is not None
                else None
            ),
            "entry_speed_kmh": (
                round(entry_speed, 1) if entry_speed is not None else None
            ),
            "apex_speed_kmh": round(apex_speed, 1) if apex_speed is not None else None,
            "exit_speed_kmh": (
                round(exit_speed, 1) if exit_speed is not None else None
            ),
            "braking_pct": (
                round(sum(brake > 0.05 for brake in brakes) * 100 / len(brakes))
                if brakes
                else None
            ),
            "full_throttle_pct": (
                round(
                    sum(throttle >= 0.95 for throttle in throttles)
                    * 100
                    / len(throttles)
                )
                if throttles
                else None
            ),
        }
        corners.append(corner)
    return corners


def _lap_position_distance(first: float, second: float) -> float:
    distance = abs(first - second)
    return min(distance, 1.0 - distance)


def _delta_near_position(
    trace: list[dict[str, Any]],
    position: float,
) -> int | None:
    candidates: list[tuple[float, int]] = []
    for row in trace:
        delta = row.get("elapsed_delta_vs_best_ms")
        if delta is None:
            continue
        try:
            start_text, end_text = row["position"].split("-", 1)
            start, end = float(start_text), float(end_text)
            delta_value = int(delta)
        except (KeyError, TypeError, ValueError):
            continue
        center = (start + end) / 2.0
        candidates.append((_lap_position_distance(center, position), delta_value))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _compare_corners(
    last_corners: list[dict[str, Any]],
    best_corners: list[dict[str, Any]],
    *,
    apex_tolerance: float = 0.025,
) -> list[dict[str, Any]]:
    """Match corners by apex position, and trust turn labels only if indices agree."""
    possible_matches: list[tuple[float, int, int]] = []
    for last_index, last in enumerate(last_corners):
        for best_index, best in enumerate(best_corners):
            distance = _lap_position_distance(
                last["apex_position"], best["apex_position"]
            )
            if distance <= apex_tolerance:
                possible_matches.append((distance, last_index, best_index))

    matched: dict[int, int] = {}
    used_best: set[int] = set()
    for _distance, last_index, best_index in sorted(possible_matches):
        if last_index not in matched and best_index not in used_best:
            matched[last_index] = best_index
            used_best.add(best_index)

    comparisons: list[dict[str, Any]] = []
    for last_index, last in enumerate(last_corners):
        best_index = matched.get(last_index)
        best = best_corners[best_index] if best_index is not None else None
        same_turn_index = best is not None and last["turn_index"] == best["turn_index"]
        comparison: dict[str, Any] = {
            "inferred_turn_number": last["turn_index"] if same_turn_index else None,
            "last_turn_index": last["turn_index"],
            "best_turn_index": best["turn_index"] if best is not None else None,
            "apex_position": last["apex_position"],
            "apex_match_distance": (
                round(
                    _lap_position_distance(
                        last["apex_position"], best["apex_position"]
                    ),
                    4,
                )
                if best is not None
                else None
            ),
            "last": last,
            "best": best,
        }
        comparisons.append(comparison)
    return comparisons


def _rank_focus_candidates(
    last_trace: list[dict[str, Any]],
    corners: list[dict[str, Any]],
    *,
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Find short zones where elapsed time falls further behind the best lap."""
    parsed: list[tuple[float, float, dict[str, Any]]] = []
    for row in last_trace:
        try:
            start_text, end_text = row["position"].split("-", 1)
            start, end = float(start_text), float(end_text)
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("elapsed_delta_vs_best_ms") is not None:
            parsed.append((start, end, row))

    ranked: list[dict[str, Any]] = []
    for index in range(len(parsed) - 2):
        window = parsed[index : index + 3]
        if any(
            abs(window[offset][1] - window[offset + 1][0]) > 1e-6
            for offset in range(2)
        ):
            continue
        start, _first_end, first_row = window[0]
        _last_start, end, last_row = window[-1]
        start_delta = first_row["elapsed_delta_vs_best_ms"]
        end_delta = last_row["elapsed_delta_vs_best_ms"]
        time_lost = end_delta - start_delta
        if time_lost < 5:
            continue

        def mean_field(field: str) -> float | None:
            values = [
                row[field]
                for _start, _end, row in window
                if row.get(field) is not None
            ]
            return round(sum(values) / len(values), 1) if values else None

        candidate: dict[str, Any] = {
            "zone_start_position": round(start, 3),
            "zone_end_position": round(end, 3),
            "elapsed_delta_at_start_ms": start_delta,
            "elapsed_delta_at_end_ms": end_delta,
            "time_lost_ms": time_lost,
            "speed_kmh_mean": mean_field("speed_kmh_mean"),
            "braking_pct": mean_field("braking_pct"),
            "full_throttle_pct": mean_field("full_throttle_pct"),
        }
        nearby_corners = [
            corner
            for corner in corners
            if corner.get("inferred_turn_number") is not None
            and start - 0.015 <= corner["apex_position"] <= end + 0.015
        ]
        if len(nearby_corners) == 1:
            candidate["inferred_turn_number"] = nearby_corners[0][
                "inferred_turn_number"
            ]
        ranked.append(candidate)

    selected: list[dict[str, Any]] = []
    for candidate in sorted(ranked, key=lambda item: item["time_lost_ms"], reverse=True):
        overlaps = any(
            candidate["zone_start_position"] < chosen["zone_end_position"]
            and chosen["zone_start_position"] < candidate["zone_end_position"]
            for chosen in selected
        )
        if not overlaps:
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break
    return selected


def _compact_corners_for_engineer(
    corners: list[dict[str, Any]],
    focus_candidates: list[dict[str, Any]],
    *,
    max_corners: int = 5,
) -> list[dict[str, Any]]:
    """Keep the corners relevant to ranked loss zones in the model request."""
    focus_turns = {
        candidate["inferred_turn_number"]
        for candidate in focus_candidates
        if candidate.get("inferred_turn_number") is not None
    }

    def priority(corner: dict[str, Any]) -> tuple[int, float, float]:
        turn_number = corner.get("inferred_turn_number")
        change = corner.get("time_change_through_corner_ms")
        positive_loss = max(change, 0) if change is not None else 0
        absolute_change = abs(change) if change is not None else 0
        return (
            0 if turn_number in focus_turns else 1,
            -positive_loss,
            -absolute_change,
        )

    metric_fields = (
        "entry_speed_kmh",
        "apex_speed_kmh",
        "exit_speed_kmh",
        "brake_start_position",
        "throttle_pickup_position",
        "braking_pct",
        "full_throttle_pct",
    )
    compact: list[dict[str, Any]] = []
    for corner in sorted(corners, key=priority)[:max_corners]:
        compact_corner: dict[str, Any] = {
            "inferred_turn_number": corner.get("inferred_turn_number"),
            "time_change_through_corner_ms": corner.get(
                "time_change_through_corner_ms"
            ),
        }
        for label in ("last", "best"):
            values = corner.get(label)
            compact_corner[label] = (
                {field: values.get(field) for field in metric_fields}
                if values is not None
                else None
            )
        compact.append(compact_corner)
    return compact


def race_engineer_payload(
    car: str,
    track: str,
    last_lap: LapRecord,
    best_lap: LapRecord | None,
) -> dict[str, Any]:
    """Build a compact last-versus-best comparison for the local model."""
    last_trace = summarize_lap_for_engineer(last_lap.telemetry)
    last_compound = _clean_compound(last_lap.tyre_compound)
    best_compound = _clean_compound(best_lap.tyre_compound) if best_lap else None
    same_compound = bool(
        last_compound
        and best_compound
        and last_compound.casefold() == best_compound.casefold()
    )
    best_trace = (
        summarize_lap_for_engineer(best_lap.telemetry)
        if same_compound and best_lap is not None and best_lap.telemetry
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

    if best_lap is None:
        reference_status = "best_lap_unavailable"
    elif not last_compound or not best_compound:
        reference_status = "compound_unknown"
    elif not same_compound:
        reference_status = "compound_mismatch"
    elif not best_trace:
        reference_status = "matching_compound_trace_unavailable"
    else:
        reference_status = "comparable"

    last_corners = summarize_corners_for_engineer(last_lap.telemetry)
    best_corners = (
        summarize_corners_for_engineer(best_lap.telemetry)
        if best_trace and best_lap
        else []
    )
    corners = _compare_corners(last_corners, best_corners)
    if best_trace:
        for corner in corners:
            last_corner = corner["last"]
            entry_position = last_corner["entry_position"]
            exit_position = last_corner["exit_position"]
            if entry_position > exit_position:
                continue
            entry_delta = _delta_near_position(last_trace, entry_position)
            exit_delta = _delta_near_position(last_trace, exit_position)
            if entry_delta is not None and exit_delta is not None:
                corner["time_change_through_corner_ms"] = exit_delta - entry_delta
    focus_candidates = (
        _rank_focus_candidates(last_trace, corners) if best_trace else []
    )
    compact_corners = _compact_corners_for_engineer(corners, focus_candidates)
    return {
        "car": car,
        "track": track,
        "last_lap_time_ms": last_lap.lap_time_ms,
        "last_tyre_compound": last_compound,
        "best_tyre_compound": best_compound,
        "reference_status": reference_status,
        "best_lap_time_ms": (
            best_lap.lap_time_ms if best_lap and same_compound else None
        ),
        "total_lap_delta_vs_best_ms": (
            last_lap.lap_time_ms - best_lap.lap_time_ms
            if (
                best_lap is not None
                and same_compound
                and last_lap.lap_time_ms is not None
                and best_lap.lap_time_ms is not None
            )
            else None
        ),
        "best_trace_available": bool(best_trace),
        "corner_numbering_note": (
            "Corner indices are inferred from telemetry apex order, not verified "
            "against an official circuit map."
        ),
        "corners": compact_corners,
        "focus_candidates": focus_candidates,
    }


def _clean_compound(value: str | None) -> str | None:
    if value is None:
        return None
    compound = "".join(
        character for character in str(value) if character.isprintable()
    ).strip()
    return compound or None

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
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                if result.returncode != 0:
                    detail = (
                        result.stderr.decode("utf-8", errors="replace").strip()
                        or f"exit code {result.returncode}"
                    )
                    print(f"Race engineer speech error: {detail}", flush=True)
                elif result.stdout:
                    self._play_speech(result.stdout)
                else:
                    print(
                        "Race engineer speech error: Phonon returned no audio.",
                        flush=True,
                    )
            except OSError as error:
                print(f"Race engineer speech error: {error}", flush=True)
            finally:
                self.speech_requests.task_done()

    @staticmethod
    def _play_speech(audio: bytes) -> None:
        """Play Phonon's WAV output without writing binary audio to the terminal."""
        if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            print(
                "Race engineer speech error: Phonon returned an invalid WAV file.",
                flush=True,
            )
            return

        if platform.system() == "Windows":
            try:
                import winsound

                winsound.PlaySound(audio, winsound.SND_MEMORY)
            except (OSError, RuntimeError) as error:
                print(f"Race engineer speech error: {error}", flush=True)
            return

        if platform.system() == "Darwin":
            player = shutil.which("afplay")
            command: list[str] | None = [player] if player else None
        else:
            paplay = shutil.which("paplay")
            aplay = shutil.which("aplay")
            ffplay = shutil.which("ffplay")
            command = (
                [paplay]
                if paplay
                else [aplay]
                if aplay
                else [ffplay, "-nodisp", "-autoexit", "-loglevel", "error"]
                if ffplay
                else None
            )
        if command is None:
            print(
                "Race engineer speech error: no WAV playback command is available.",
                flush=True,
            )
            return

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
                audio_file.write(audio)
                audio_file.flush()
                playback = subprocess.run(
                    [*command, audio_file.name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
            if playback.returncode != 0:
                detail = playback.stderr.strip() or f"exit code {playback.returncode}"
                print(f"Race engineer speech error: {detail}", flush=True)
        except OSError as error:
            print(f"Race engineer speech error: {error}", flush=True)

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
            "last completed lap with a comparable best lap for the same car, track, "
            "and tyre compound. Only make lap-to-lap or time-loss claims when "
            "reference_status is comparable and best_trace_available is true. If "
            "the compound is unknown or different, say there is no comparable "
            "baseline and do not use the best lap as evidence. Use "
            "total_lap_delta_vs_best_ms for the overall result when available; "
            "positive means slower, negative means faster. Use "
            "the first item in "
            "focus_candidates first: candidates are ranked by measured time lost in "
            "a short zone where elapsed delta grew "
            "against the best lap. If no candidates exist, do not invent a measured "
            "loss. Use the corner summaries for entry speed, apex speed, exit speed, "
            "braking onset, throttle pickup, and time-change evidence. A corner's "
            "inferred_turn_number is usable only when present, and only as an official "
            "Turn N label when the known circuit layout supports that mapping. "
            "Otherwise describe the detected corner's braking or acceleration phase "
            "without guessing a turn number. Give just the single "
            "most useful, testable focus for the lap that has just started. Never "
            "output normalized-position decimals. Do not invent corner names, "
            "braking markers, track layout, or guaranteed gains. Identical traces "
            "or a 0 ms delta mean no measured loss, not proof of optimal driving. "
            "Do not label a gear or line optimal from these signals alone. If the "
            "best trace is unavailable, say so briefly and keep the advice cautious. "
            "Return JSON with string fields: location, evidence, experiment."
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
