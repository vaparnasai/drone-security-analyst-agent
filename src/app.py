"""Streamlit dashboard for the drone security analyst.

Run from the project root:

    streamlit run src/app.py

Simulated Scenario replays the scripted patrol (noon Ford F-150, midnight
loitering, low-altitude perimeter). Upload or Sample MP4 samples a video at
1 FPS. Analyzer mode follows ``VLM_MODE`` and can be overridden in the sidebar.
Gemini is used only when ``GOOGLE_API_KEY`` is a real key.
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import date, datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import pandas as pd
import streamlit as st

from src.agent import PatrolResult, ProcessedFrame, SecurityAnalystAgent
from src.telemetry import DRONE_ID
from src.video_ingest import VideoIngestError, VideoIngestor
from src.vlm_analyzer import VLMError, gemini_key_configured

st.set_page_config(page_title="Drone Security Analyst", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1200px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    st.title("Drone Security Analyst")
    st.caption(f"Fixed-property patrol · {DRONE_ID}")

    source, vlm_mode, drop_static, max_frames, start = render_sidebar()
    if st.button("Run Drone Patrol Analysis", type="primary"):
        run_patrol(source, vlm_mode, drop_static, max_frames, start)

    result: PatrolResult | None = st.session_state.get("result")
    if result is None:
        st.info(
            "Choose a source and run the patrol. The simulated scenario includes "
            "\"Blue Ford F150 spotted at garage, 12:00\" and "
            "\"Person loitering at main gate, 00:01\"."
        )
        return
    render_results(result)
    render_explorer()
    render_chat()


def render_sidebar() -> tuple[str, str, bool, int, datetime]:
    env_mode = os.getenv("VLM_MODE", "simulated").strip().lower()
    if env_mode not in {"simulated", "gemini"}:
        env_mode = "simulated"
    with st.sidebar:
        st.header("Patrol")
        source = st.radio(
            "Source",
            ["Simulated Scenario", "Upload or Sample MP4 Video"],
        )
        uploaded = None
        drop_static = True
        max_frames = 12
        start = datetime(2026, 11, 28, 12, 0, 0)
        if source == "Upload or Sample MP4 Video":
            uploaded = st.file_uploader("MP4 video", type=["mp4"])
            st.caption("Leave this empty to generate a synthetic sample clip.")
            patrol_date = st.date_input("Telemetry date", value=date(2026, 11, 28))
            patrol_time = st.time_input("Telemetry clock for frame 0", value=time(12, 0))
            start = datetime.combine(patrol_date, patrol_time)
            drop_static = st.checkbox("Skip static frames", value=True)
            max_frames = int(st.slider("Max sampled frames", min_value=1, max_value=60, value=12))
        st.session_state["uploaded_video"] = uploaded
        vlm_mode = st.selectbox(
            "Analyzer",
            ["simulated", "gemini"],
            index=0 if env_mode != "gemini" else 1,
        )
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        st.caption(f"Model: {model}")
        st.caption(f"Embeddings: {os.getenv('EMBEDDING_BACKEND', 'simple')}")
        if vlm_mode == "gemini" and not gemini_key_configured():
            st.warning("No real GOOGLE_API_KEY. Video analysis will stay on the simulated analyzer.")
        st.markdown("**Alert rules**")
        st.caption("Midnight loitering at the main gate or perimeter, 00:00–05:00, two consecutive frames.")
        st.caption("Repeat vehicle entries separated by more than 30 minutes.")
        st.caption("Person at the perimeter below 10 m altitude.")
    return source, vlm_mode, drop_static, max_frames, start


def run_patrol(
    source: str,
    vlm_mode: str,
    drop_static: bool,
    max_frames: int,
    start: datetime,
) -> None:
    effective_mode = vlm_mode
    if vlm_mode == "gemini" and not gemini_key_configured():
        effective_mode = "simulated"
    previous = st.session_state.get("agent")
    if previous is not None:
        previous.close()
    agent = SecurityAnalystAgent(vlm_mode=effective_mode)
    st.session_state["agent"] = agent
    st.session_state["messages"] = []
    try:
        with st.status("Running drone patrol analysis", expanded=True) as status:
            if source == "Simulated Scenario":
                result = agent.run_assignment_scenario(
                    with_images=True,
                    on_frame=lambda frame: _write_frame_status(status, frame),
                )
            else:
                video_path = _resolve_video_path()
                status.write(f"Sampling {video_path.name} at 1 FPS.")
                result = agent.run_video(
                    video_path,
                    start=start,
                    drop_static=drop_static,
                    max_frames=max_frames,
                    on_frame=lambda frame: _write_frame_status(status, frame),
                )
            status.update(label="Patrol analysis complete", state="complete")
    except (VLMError, VideoIngestError, ValueError) as exc:
        st.error(str(exc))
        return
    st.session_state["result"] = result


def _resolve_video_path() -> Path:
    uploaded = st.session_state.get("uploaded_video")
    if uploaded is not None:
        destination = Path(tempfile.gettempdir()) / Path(uploaded.name).name
        destination.write_bytes(uploaded.getvalue())
        return destination
    destination = ROOT / "data" / "sample_patrol.mp4"
    VideoIngestor().generate_synthetic_video(destination)
    return destination


def _write_frame_status(status, frame: ProcessedFrame) -> None:
    clock = frame.telemetry.timestamp.strftime("%H:%M:%S")
    if frame.alerts:
        for alert in frame.alerts:
            status.write(f"{alert.severity}: {alert.message}")
    else:
        status.write(f"{clock} {frame.telemetry.zone} — {frame.analysis.caption}")


def render_results(result: PatrolResult) -> None:
    critical = sum(1 for alert in result.alerts if alert.severity == "CRITICAL")
    warnings = sum(1 for alert in result.alerts if alert.severity == "WARNING")
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Frames indexed", len(result.frames))
    metric_b.metric("Static frames skipped", result.skipped_static)
    metric_c.metric("Critical alerts", critical)
    metric_d.metric("Warnings", warnings)

    with st.container(border=True):
        st.subheader("Video summary")
        st.write(result.summary)

    st.subheader("Alerts")
    if not result.alerts:
        st.success("No alerts for this patrol.")
    else:
        for alert in result.alerts:
            line = f"{alert.severity} · {alert.message}"
            if alert.severity == "CRITICAL":
                st.error(line)
            elif alert.severity == "WARNING":
                st.warning(line)
            else:
                st.info(line)
            if alert.recommendation:
                st.caption(f"**Recommended Action:** {alert.recommendation}")
        st.dataframe(alerts_table(result), use_container_width=True, hide_index=True)

    st.subheader("Telemetry")
    st.dataframe(telemetry_table(result.frames), use_container_width=True, hide_index=True)

    images = [frame for frame in result.frames if frame.image_jpeg]
    if images:
        st.subheader("Frames")
        columns = st.columns(4)
        for index, frame in enumerate(images):
            column = columns[index % 4]
            caption = (
                f"{frame.telemetry.timestamp:%H:%M:%S} · {frame.telemetry.zone}\n"
                f"{frame.analysis.caption}"
            )
            column.image(frame.image_jpeg, caption=caption, use_container_width=True)


def render_explorer() -> None:
    agent: SecurityAnalystAgent = st.session_state["agent"]
    st.subheader("Indexed frame explorer")
    keyword_col, zone_col = st.columns([2, 1])
    keyword = keyword_col.text_input("Object keyword", placeholder="truck")
    zone = zone_col.selectbox("Zone", ["any", "main_gate", "garage", "perimeter"])
    rows = _filter_index(agent, keyword.strip(), zone)
    if keyword.strip():
        st.caption(
            f"Appearances of '{keyword.strip()}': "
            f"{agent.indexer.count_entity_appearances(keyword.strip())}"
        )
    if not rows:
        st.caption("No indexed frames matched this filter.")
        return
    st.dataframe(pd.DataFrame(rows)[
        ["frame_id", "timestamp", "zone", "altitude_m", "caption", "vehicle_details", "activity"]
    ], use_container_width=True, hide_index=True)


def render_chat() -> None:
    agent: SecurityAnalystAgent = st.session_state["agent"]
    st.subheader("Follow-up")
    st.caption('Try "What objects were in the video?" or "Show all truck events".')
    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    example_a, example_b = st.columns(2)
    pending = None
    if example_a.button("What objects were in the video?"):
        pending = "What objects were in the video?"
    if example_b.button("Show all truck events"):
        pending = "Show all truck events"
    typed = st.chat_input("Ask about the patrol")
    question = pending or typed
    if not question:
        return
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Checking the index..."):
            answer = agent.ask_followup(question)
        st.write(answer)
    messages.append({"role": "assistant", "content": answer})


def _filter_index(agent: SecurityAnalystAgent, keyword: str, zone: str) -> list[dict]:
    if keyword and zone != "any":
        return [row for row in agent.indexer.query_by_object(keyword) if row["zone"] == zone]
    if keyword:
        return agent.indexer.query_by_object(keyword)
    if zone != "any":
        return agent.indexer.query_by_zone(zone)
    return agent.indexer.all_frames()


def telemetry_table(frames: list[ProcessedFrame]) -> pd.DataFrame:
    rows = []
    for frame in frames:
        telemetry = frame.telemetry
        rows.append(
            {
                "frame_id": telemetry.frame_id,
                "timestamp": telemetry.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "drone_id": telemetry.drone_id,
                "zone": telemetry.zone,
                "lat": telemetry.lat,
                "lon": telemetry.lon,
                "altitude_m": telemetry.altitude_m,
                "battery_pct": telemetry.battery_pct,
                "motion": frame.motion_score,
                "person_detected": frame.analysis.person_detected,
                "vehicle_details": frame.analysis.vehicle_details or "",
                "activity": frame.analysis.activity,
                "caption": frame.analysis.caption,
            }
        )
    return pd.DataFrame(rows)


def alerts_table(result: PatrolResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "severity": alert.severity,
                "time": alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "zone": alert.zone,
                "rule": alert.rule,
                "message": alert.message,
                "recommendation": alert.recommendation,
            }
            for alert in result.alerts
        ]
    )


main()
