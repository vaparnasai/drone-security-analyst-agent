"""Offline tests for indexing, alert rules, follow-up tools, and bulk latency."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.agent import SecurityAnalystAgent
from src.indexer import FrameIndexer
from src.telemetry import (
    DRONE_ID,
    EXAMPLE_LOITER_CAPTION,
    EXAMPLE_REPEAT_ALERT,
    EXAMPLE_TRUCK_CAPTION,
    LOITER_START,
    TelemetrySimulator,
    assignment_scenario,
)
from src.video_ingest import VideoIngestor, load_scene_script
from src.vlm_analyzer import VLMAnalyzer


@pytest.fixture
def analyst(tmp_path: Path) -> Iterator[SecurityAnalystAgent]:
    indexer = FrameIndexer(
        db_path=tmp_path / "frames.db",
        chroma_path=tmp_path / "chroma",
        embedding_backend="simple",
    )
    agent = SecurityAnalystAgent(indexer=indexer, vlm_mode="simulated")
    try:
        yield agent
    finally:
        agent.close()


def test_package_imports() -> None:
    captions = [event.caption for event in assignment_scenario()]
    assert EXAMPLE_TRUCK_CAPTION in captions
    assert EXAMPLE_LOITER_CAPTION in captions
    frames = TelemetrySimulator().generate_bulk(5)
    assert len(frames) == 5
    assert all(frame.drone_id == DRONE_ID for frame in frames)
    assert {frame.zone for frame in frames} <= {"main_gate", "garage", "perimeter"}
    assert VLMAnalyzer(mode="simulated").mode == "simulated"


def test_truck_logged_and_queryable(analyst: SecurityAnalystAgent) -> None:
    analyst.run_assignment_scenario()
    rows = analyst.indexer.query_by_object("truck")
    assert analyst.indexer.count_entity_appearances("truck") == 3
    assert any(row["caption"] == EXAMPLE_TRUCK_CAPTION for row in rows)
    assert all(row["vehicle_details"] == "Blue Ford F150" for row in rows)
    assert {
        "search_frames_by_object",
        "search_frames_by_time",
        "semantic_search_events",
        "get_all_alerts",
    } <= set(analyst.tool_names)

    trucks = analyst.ask_followup("Show all truck events")
    assert "ford" in trucks.lower()
    assert "12:00:00" in trucks
    assert "Blue Ford F150" in trucks

    objects = analyst.ask_followup("What objects were in the video?")
    assert "truck" in objects.lower()
    assert "person" in objects.lower()

    hits = analyst.indexer.semantic_search("blue truck at the garage", k=3)
    assert hits
    assert any((hit.get("vehicle_details") or "") == "Blue Ford F150" for hit in hits)


def test_midnight_loitering_alert(analyst: SecurityAnalystAgent) -> None:
    result = analyst.run_assignment_scenario()
    messages = [alert.message for alert in result.alerts]
    assert messages.count(EXAMPLE_LOITER_CAPTION) == 1
    critical = [alert for alert in result.alerts if alert.message == EXAMPLE_LOITER_CAPTION]
    assert critical[0].severity == "CRITICAL"
    assert critical[0].timestamp.strftime("%H:%M") == "00:01"

    early = analyst.indexer.query_by_time(LOITER_START, LOITER_START)
    assert len(early) == 1
    assert not any("loitering" in alert["message"] for alert in early[0]["alerts"])

    summary = analyst.generate_video_summary()
    assert summary.startswith("Patrol summary:")
    assert EXAMPLE_LOITER_CAPTION in summary
    assert "\n" not in summary


def test_repeat_vehicle_entered_twice(analyst: SecurityAnalystAgent) -> None:
    result = analyst.run_assignment_scenario()
    repeat = [alert for alert in result.alerts if alert.rule == "repeat_vehicle"]
    assert len(repeat) == 1
    assert repeat[0].message == EXAMPLE_REPEAT_ALERT
    assert repeat[0].severity == "INFO"
    assert repeat[0].timestamp.strftime("%H:%M") == "16:10"

    same_visit = analyst.indexer.query_by_time(
        "2026-11-28T12:00:20",
        "2026-11-28T12:00:20",
    )
    assert same_visit
    assert not any("entered twice" in alert["message"] for alert in same_visit[0]["alerts"])
    assert EXAMPLE_REPEAT_ALERT in analyst.generate_video_summary()


def test_low_altitude_perimeter_alert(analyst: SecurityAnalystAgent) -> None:
    result = analyst.run_assignment_scenario()
    low = [alert for alert in result.alerts if alert.rule == "low_altitude_perimeter"]
    assert len(low) == 1
    assert low[0].severity == "WARNING"
    assert low[0].message == "Person detected at perimeter at 8.2m altitude"
    assert low[0].zone == "perimeter"


def test_scalability_index_1000_frames(analyst: SecurityAnalystAgent) -> None:
    started = time.perf_counter()
    stats = analyst.run_bulk_simulated(1000)
    query_started = time.perf_counter()
    rows = analyst.indexer.query_by_object("truck")
    zone_rows = analyst.indexer.query_by_zone("garage")
    hits = analyst.indexer.semantic_search("truck at the garage", k=5)
    appearances = analyst.indexer.count_entity_appearances("truck")
    query_s = time.perf_counter() - query_started
    elapsed = time.perf_counter() - started
    print(
        "scalability "
        f"frames=1000 "
        f"analyze_s={stats['analyze_s']:.3f} "
        f"index_s={stats['index_s']:.3f} "
        f"query_s={query_s:.3f} "
        f"total_s={elapsed:.3f} "
        f"truck_hits={len(rows)} "
        f"semantic_hits={len(hits)}"
    )
    assert analyst.indexer.count_frames() == 1000
    assert appearances == len(rows) == 100
    assert zone_rows
    assert hits
    assert elapsed < 5.0, (
        f"indexed and queried 1000 frames in {elapsed:.3f}s "
        f"(analyze={stats['analyze_s']:.3f}s index={stats['index_s']:.3f}s "
        f"query={query_s:.3f}s)"
    )


def test_synthetic_video_flags_static_frame(tmp_path: Path) -> None:
    ingestor = VideoIngestor()
    video = ingestor.generate_synthetic_video(tmp_path / "sample.mp4")
    script = load_scene_script(video)
    assert script is not None and len(script) == 8
    frames = ingestor.extract_frames(video)
    scores = [(frame.frame_id, round(frame.motion_score, 2), frame.skipped) for frame in frames]
    assert frames[0].skipped is False
    assert any(frame.skipped for frame in frames[1:]), scores
    assert max(frame.motion_score for frame in frames) > ingestor.motion_threshold
