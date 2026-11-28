"""Stateful rules over a chronological patrol.

Call ``evaluate`` once per frame, in timestamp order. ``reset`` starts a new
patrol. Three rules are implemented:

1. Midnight loitering. A person at the main gate or the perimeter between
   00:00 and 05:00, persisting for at least two consecutive frames, raises
   CRITICAL. Example: "Person loitering at main gate, 00:01".
2. Repeat vehicle entry. The same vehicle description seen in visits separated
   by more than 30 minutes raises an insight. Example: "Blue Ford F150 entered
   twice today". Two sightings is INFO; three or more is WARNING.
3. Low altitude. A person at the perimeter while the drone is below 10 m
   raises WARNING once per continuous sighting.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict

from src.telemetry import ZONE_LABELS, TelemetryFrame
from src.vlm_analyzer import FrameAnalysis

NIGHT_ZONES = frozenset({"main_gate", "perimeter"})
VISIT_GAP = timedelta(minutes=30)
LOW_ALTITUDE_M = 10.0
_WHITESPACE = re.compile(r"\s+")
_COUNT_WORDS = {
    2: "twice",
    3: "three times",
    4: "four times",
    5: "five times",
}


class Alert(BaseModel):
    """One rule firing attached to the frame that caused it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    severity: str
    rule: str
    message: str
    frame_id: int
    timestamp: datetime
    zone: str
    recommendation: str = ""


class _Visit:
    __slots__ = ("start", "end")

    def __init__(self, start: datetime, end: datetime) -> None:
        self.start = start
        self.end = end


class AlertEngine:
    """Remember loitering streaks and vehicle visits across the patrol."""

    def __init__(self, visit_gap: timedelta = VISIT_GAP) -> None:
        self.visit_gap = visit_gap
        self._loiter_streak = 0
        self._loiter_fired = False
        self._low_alt_active = False
        self._visits: dict[str, list[_Visit]] = {}
        self._display_names: dict[str, str] = {}

    def reset(self) -> None:
        self._loiter_streak = 0
        self._loiter_fired = False
        self._low_alt_active = False
        self._visits.clear()
        self._display_names.clear()

    def evaluate(self, telemetry: TelemetryFrame, analysis: FrameAnalysis) -> list[Alert]:
        """Score one frame against the rules and update history."""

        alerts: list[Alert] = []
        alerts.extend(self._loitering(telemetry, analysis))
        vehicle_alert = self._repeat_vehicle(telemetry, analysis)
        if vehicle_alert is not None:
            alerts.append(vehicle_alert)
        low_altitude = self._low_altitude(telemetry, analysis)
        if low_altitude is not None:
            alerts.append(low_altitude)
        return alerts

    def _loitering(self, telemetry: TelemetryFrame, analysis: FrameAnalysis) -> list[Alert]:
        if not _is_night_loiter(telemetry, analysis):
            self._loiter_streak = 0
            self._loiter_fired = False
            return []
        self._loiter_streak += 1
        if self._loiter_streak >= 2 and not self._loiter_fired:
            self._loiter_fired = True
            label = ZONE_LABELS.get(telemetry.zone, telemetry.zone.replace("_", " "))
            clock = telemetry.timestamp.strftime("%H:%M")
            return [
                Alert(
                    severity="CRITICAL",
                    rule="midnight_loitering",
                    message=f"Person loitering at {label}, {clock}",
                    frame_id=telemetry.frame_id,
                    timestamp=telemetry.timestamp,
                    zone=telemetry.zone,
                    recommendation=(
                        "Trigger main-gate floodlight, dispatch on-duty security guard, "
                        "and maintain optical tracking on subject."
                    ),
                )
            ]
        return []

    def _repeat_vehicle(
        self,
        telemetry: TelemetryFrame,
        analysis: FrameAnalysis,
    ) -> Alert | None:
        description = analysis.vehicle_details
        if not description:
            return None
        key = _WHITESPACE.sub(" ", description.strip().lower())
        if not key:
            return None
        self._display_names.setdefault(key, description.strip())
        visits = self._visits.setdefault(key, [])
        if not _start_new_visit(visits, telemetry.timestamp, self.visit_gap):
            return None
        today = [visit for visit in visits if visit.start.date() == telemetry.timestamp.date()]
        if len(today) < 2:
            return None
        name = self._display_names[key]
        count = len(today)
        phrase = _COUNT_WORDS.get(count, f"{count} times")
        severity = "INFO" if count == 2 else "WARNING"
        return Alert(
            severity=severity,
            rule="repeat_vehicle",
            message=f"{name} entered {phrase} today",
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            recommendation=(
                f"Cross-reference {name} with authorized visitor/contractor registry "
                "and log entry frequency at security checkpoint."
            ),
        )

    def _low_altitude(
        self,
        telemetry: TelemetryFrame,
        analysis: FrameAnalysis,
    ) -> Alert | None:
        restricted = (
            analysis.person_detected
            and telemetry.zone == "perimeter"
            and telemetry.altitude_m < LOW_ALTITUDE_M
        )
        if not restricted:
            self._low_alt_active = False
            return None
        if self._low_alt_active:
            return None
        self._low_alt_active = True
        return Alert(
            severity="WARNING",
            rule="low_altitude_perimeter",
            message=(
                "Person detected at perimeter at "
                f"{telemetry.altitude_m:.1f}m altitude"
            ),
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
             recommendation=(
                "Command drone to climb above 12.0m minimum safe standoff altitude "
                "while maintaining perimeter observation."
            ),
        )


def _is_night_loiter(telemetry: TelemetryFrame, analysis: FrameAnalysis) -> bool:
    """Person at the gate or perimeter from 00:00 inclusive to 05:00 exclusive."""

    return (
        analysis.person_detected
        and telemetry.zone in NIGHT_ZONES
        and telemetry.timestamp.hour < 5
    )


def _start_new_visit(visits: list[_Visit], timestamp: datetime, gap: timedelta) -> bool:
    """Record ``timestamp``. Return True when it opens a new visit window."""

    for visit in visits:
        if visit.start - gap <= timestamp <= visit.end + gap:
            visit.start = min(visit.start, timestamp)
            visit.end = max(visit.end, timestamp)
            return False
    visits.append(_Visit(timestamp, timestamp))
    visits.sort(key=lambda visit: visit.start)
    return True
