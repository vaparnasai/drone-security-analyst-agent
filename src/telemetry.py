"""Drone telemetry for a fixed-property patrol.

The simulator emits one reading per analyzed frame (about one per second).
``assignment_scenario()`` is the scripted patrol used by the dashboard and the
unit tests. It includes the two assignment examples:

- "Blue Ford F150 spotted at garage, 12:00"
- "Person loitering at main gate, 00:01"

Times are naive local times at the property. Frames are chronological so the
alert engine can treat successive items as consecutive sightings.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DRONE_ID = "FLYT-DOCK-01"
ZONES: tuple[str, ...] = ("main_gate", "garage", "perimeter")
ZoneName = Literal["main_gate", "garage", "perimeter"]

# Short labels used in alerts ("main gate") and captions.
ZONE_LABELS: dict[str, str] = {
    "main_gate": "main gate",
    "garage": "garage",
    "perimeter": "perimeter",
}

# Stable synthetic site for the docked drone. These coordinates only keep the
# telemetry internally consistent; they are not a live tasking location.
PROPERTY_LAT = 30.267200
PROPERTY_LON = -97.743100
ZONE_OFFSETS: dict[str, tuple[float, float]] = {
    "main_gate": (0.0, 0.0),
    "garage": (0.000120, 0.000180),
    "perimeter": (-0.000210, 0.000260),
}

# Named instants in the scripted patrol. Tests import these so the scenario
# and the assertions stay on the same clock.
LOITER_START = datetime(2026, 11, 28, 0, 0, 0)
LOITER_ALERT_AT = datetime(2026, 11, 28, 0, 1, 0)
LOW_ALTITUDE_AT = datetime(2026, 11, 28, 9, 40, 0)
TRUCK_FIRST_AT = datetime(2026, 11, 28, 12, 0, 0)
TRUCK_SAME_VISIT_AT = datetime(2026, 11, 28, 12, 0, 20)
TRUCK_SECOND_AT = datetime(2026, 11, 28, 16, 10, 0)

EXAMPLE_TRUCK_CAPTION = "Blue Ford F150 spotted at garage, 12:00"
EXAMPLE_LOITER_CAPTION = "Person loitering at main gate, 00:01"
EXAMPLE_REPEAT_ALERT = "Blue Ford F150 entered twice today"


class TelemetryFrame(BaseModel):
    """One second of drone state aligned with a video frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=1)
    timestamp: datetime
    drone_id: str = DRONE_ID
    zone: ZoneName
    lat: float
    lon: float
    altitude_m: float = Field(ge=0)
    battery_pct: float = Field(ge=0, le=100)


class ScenarioEvent(BaseModel):
    """A scripted frame: telemetry plus the scene the simulated analyzer should see."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int = Field(ge=1)
    timestamp: datetime
    zone: ZoneName
    altitude_m: float = Field(ge=0)
    battery_pct: float = Field(ge=0, le=100)
    lat: float
    lon: float
    caption: str
    objects: list[str]
    vehicle_details: str | None = None
    person_detected: bool
    activity: str

    def to_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            drone_id=DRONE_ID,
            zone=self.zone,
            lat=self.lat,
            lon=self.lon,
            altitude_m=self.altitude_m,
            battery_pct=self.battery_pct,
        )


def zone_coordinates(zone: str) -> tuple[float, float]:
    """Return the latitude and longitude used for a patrol zone."""

    try:
        delta_lat, delta_lon = ZONE_OFFSETS[zone]
    except KeyError as exc:
        raise ValueError(f"Unknown zone: {zone}") from exc
    return round(PROPERTY_LAT + delta_lat, 6), round(PROPERTY_LON + delta_lon, 6)


def _event(
    frame_id: int,
    timestamp: datetime,
    zone: ZoneName,
    altitude_m: float,
    battery_pct: float,
    caption: str,
    objects: list[str],
    vehicle_details: str | None,
    person_detected: bool,
    activity: str,
) -> ScenarioEvent:
    lat, lon = zone_coordinates(zone)
    return ScenarioEvent(
        frame_id=frame_id,
        timestamp=timestamp,
        zone=zone,
        altitude_m=altitude_m,
        battery_pct=battery_pct,
        lat=lat,
        lon=lon,
        caption=caption,
        objects=objects,
        vehicle_details=vehicle_details,
        person_detected=person_detected,
        activity=activity,
    )


def assignment_scenario() -> list[ScenarioEvent]:
    """Return the scripted patrol in chronological order.

    The day is several dock sorties, not one continuous flight:

    1. 00:00 and 00:01 — a person remains at the main gate (loitering rule).
    2. 09:40 — a person at the perimeter while the drone is below 10 m.
    3. 12:00 and 12:00:20 — one Blue Ford F150 visit at the garage.
    4. 16:10 — the same truck returns, a second visit that day.
    """

    return [
        _event(
            1,
            LOITER_START,
            "main_gate",
            16.5,
            94.0,
            "Person standing at main gate, 00:00",
            ["person", "main gate"],
            None,
            True,
            "standing at the gate",
        ),
        _event(
            2,
            LOITER_ALERT_AT,
            "main_gate",
            16.0,
            93.0,
            EXAMPLE_LOITER_CAPTION,
            ["person", "main gate"],
            None,
            True,
            "loitering",
        ),
        _event(
            3,
            LOW_ALTITUDE_AT,
            "perimeter",
            8.2,
            90.0,
            "Person detected near the perimeter fence",
            ["person", "fence", "perimeter"],
            None,
            True,
            "walking the fence line",
        ),
        _event(
            4,
            TRUCK_FIRST_AT,
            "garage",
            24.0,
            86.0,
            EXAMPLE_TRUCK_CAPTION,
            ["truck", "Blue Ford F150", "garage"],
            "Blue Ford F150",
            False,
            "vehicle arrival",
        ),
        _event(
            5,
            TRUCK_SAME_VISIT_AT,
            "garage",
            23.5,
            85.0,
            "Blue Ford F150 still parked at garage, 12:00",
            ["truck", "Blue Ford F150", "garage"],
            "Blue Ford F150",
            False,
            "vehicle idle",
        ),
        _event(
            6,
            TRUCK_SECOND_AT,
            "garage",
            22.0,
            82.0,
            "Blue Ford F150 spotted at garage, 16:10",
            ["truck", "Blue Ford F150", "garage"],
            "Blue Ford F150",
            False,
            "vehicle return",
        ),
    ]


class TelemetrySimulator:
    """Build per-frame telemetry for scripted, video, and bulk patrols."""

    def assignment_scenario(self) -> list[ScenarioEvent]:
        return assignment_scenario()

    def generate_bulk(
        self,
        count: int = 1000,
        start: datetime | None = None,
        seed: int = 7,
    ) -> list[TelemetryFrame]:
        """Generate ``count`` chronological frames for the scalability benchmark.

        Zones are patrolled in 50-second blocks. Altitude, battery, and a small
        position jitter vary smoothly. The clock starts at 08:00 so this stream
        does not trip the midnight rule.
        """

        if count < 1:
            raise ValueError("count must be at least 1")
        start = start or datetime(2026, 11, 28, 8, 0, 0)
        rng = random.Random(seed)
        frames: list[TelemetryFrame] = []
        for index in range(count):
            zone: ZoneName = ZONES[(index // 50) % len(ZONES)]  # type: ignore[assignment]
            lat, lon = zone_coordinates(zone)
            lat += (rng.random() - 0.5) * 0.00002
            lon += (rng.random() - 0.5) * 0.00002
            altitude = 22.0 + 3.0 * math.sin(index / 15.0)
            if zone == "perimeter" and index % 50 == 40:
                altitude = 7.5
            frames.append(
                TelemetryFrame(
                    frame_id=index + 1,
                    timestamp=start + timedelta(seconds=index),
                    zone=zone,
                    lat=round(lat, 6),
                    lon=round(lon, 6),
                    altitude_m=round(max(0.0, altitude), 2),
                    battery_pct=round(max(12.0, 98.0 - index * 0.03), 2),
                )
            )
        return frames

    def frame_at(
        self,
        frame_id: int,
        timestamp: datetime,
        zone: str,
        altitude_m: float,
        battery_pct: float,
    ) -> TelemetryFrame:
        """Build one reading, looking up the zone's coordinates."""

        lat, lon = zone_coordinates(zone)
        return TelemetryFrame(
            frame_id=frame_id,
            timestamp=timestamp,
            zone=zone,  # type: ignore[arg-type]
            lat=lat,
            lon=lon,
            altitude_m=altitude_m,
            battery_pct=battery_pct,
        )


if __name__ == "__main__":
    for event in assignment_scenario():
        print(
            event.timestamp.isoformat(sep=" "),
            event.zone,
            event.caption,
        )
