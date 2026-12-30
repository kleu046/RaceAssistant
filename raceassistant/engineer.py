"""Race-engineer telemetry summaries and asynchronous speech workflow."""

from __future__ import annotations

import json
import math
import queue
import subprocess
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
