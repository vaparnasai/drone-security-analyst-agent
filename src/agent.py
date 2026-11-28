"""Security analyst agent.

The agent runs a patrol into the hybrid index, scores the alert rules, and
answers follow-up questions. Follow-ups are LangChain tools over the index:

- ``search_frames_by_object``
- ``search_frames_by_time``
- ``semantic_search_events``
- ``get_all_alerts``

With ``VLM_MODE=gemini`` and a real API key, ``ask_followup`` lets
``ChatGoogleGenerativeAI`` call those tools. Otherwise a local router calls
the same tools so the dashboard and unit tests work offline.

``generate_video_summary`` always builds one sentence from the indexed alerts.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

from src.alert_engine import Alert, AlertEngine
from src.indexer import FrameIndexer, FrameRecord
from src.telemetry import DRONE_ID, ZONE_LABELS, ScenarioEvent, TelemetryFrame, TelemetrySimulator, assignment_scenario
from src.vlm_analyzer import FrameAnalysis, VLMAnalyzer, _message_text

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
_ISO_IN_QUESTION = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?")

_SYSTEM_PROMPT = (
    "You are the drone security analyst for a fixed property monitored by "
    f"drone {DRONE_ID}. Answer only from the indexed patrol. Use the tools "
    "to look up frames, objects, time ranges, and alerts. If a tool returns "
    "no records, say so. Do not invent events. Keep the answer concise."
)


@dataclass
class ProcessedFrame:
    """One frame after analysis and alert scoring."""

    telemetry: TelemetryFrame
    analysis: FrameAnalysis
    alerts: list[Alert]
    image_jpeg: bytes | None = None
    motion_score: float | None = None
    skipped: bool = False


@dataclass
class PatrolResult:
    """Everything the dashboard renders after a run."""

    frames: list[ProcessedFrame]
    alerts: list[Alert]
    summary: str
    skipped_static: int
    elapsed_s: float
    source: str
    tool_trace: list[str] = field(default_factory=list)


class SecurityAnalystAgent:
    """Index a patrol and answer questions about it."""

    def __init__(
        self,
        indexer: FrameIndexer | None = None,
        vlm_mode: str | None = None,
        embedding_backend: str | None = None,
    ) -> None:
        load_dotenv(ENV_PATH)
        self.indexer = indexer or FrameIndexer(embedding_backend=embedding_backend)
        self.vlm = VLMAnalyzer(mode=vlm_mode)
        self.alert_engine = AlertEngine()
        self.simulator = TelemetrySimulator()
        self._ingestor = None
        self._tools = self._build_tools()
        self._tool_map = {tool.name: tool for tool in self._tools}

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self._tools]

    def close(self) -> None:
        self.indexer.close()

    def reset(self) -> None:
        self.alert_engine.reset()
        self.indexer.reset()

    def run_assignment_scenario(
        self,
        with_images: bool = False,
        on_frame: Callable[[ProcessedFrame], None] | None = None,
    ) -> PatrolResult:
        """Index the scripted patrol. Detections stay scripted so the sample alerts reproduce."""

        started = time.perf_counter()
        self.reset()
        frames: list[ProcessedFrame] = []
        for event in assignment_scenario():
            processed = self._consume_scenario(event, with_images=with_images)
            frames.append(processed)
            if on_frame is not None:
                on_frame(processed)
        return self._pack(frames, started, source="simulated scenario", skipped_static=0)

    def iter_assignment_scenario(self, with_images: bool = False) -> Iterator[ProcessedFrame]:
        """Yield scripted frames. The caller must not use the index from an older patrol."""

        self.reset()
        for event in assignment_scenario():
            yield self._consume_scenario(event, with_images=with_images)

    def run_video(
        self,
        path: str | Path,
        start: datetime,
        drop_static: bool = True,
        max_frames: int = 20,
        on_frame: Callable[[ProcessedFrame], None] | None = None,
    ) -> PatrolResult:
        """Sample an MP4 at 1 FPS, analyze each kept frame, and index it."""

        started = time.perf_counter()
        self.reset()
        ingestor = self._video_ingestor()
        from src.video_ingest import load_scene_script

        sampled = ingestor.extract_frames(path, sample_fps=1.0, max_frames=max_frames)
        script = load_scene_script(path)
        skipped = sum(1 for frame in sampled if frame.skipped)
        kept = [frame for frame in sampled if not (drop_static and frame.skipped)]
        frames: list[ProcessedFrame] = []
        for index, sampled_frame in enumerate(kept, start=1):
            second = int(round(sampled_frame.offset_s))
            hint = None
            if script is not None and 0 <= second < len(script):
                hint = script[second]
            zone = str(hint.get("zone")) if hint and hint.get("zone") else ("main_gate", "garage", "perimeter")[index % 3]
            altitude = float(hint["altitude_m"]) if hint and hint.get("altitude_m") is not None else 22.0
            timestamp = start + timedelta(seconds=second)
            battery = round(max(10.0, 96.0 - index * 1.5), 1)
            telemetry = self.simulator.frame_at(
                frame_id=index,
                timestamp=timestamp,
                zone=zone,
                altitude_m=altitude,
                battery_pct=battery,
            )
            if self.vlm.mode == "gemini":
                analysis = self.vlm.analyze(telemetry, image_bgr=sampled_frame.image_bgr)
            else:
                analysis = self.vlm.analyze(
                    telemetry,
                    hint=hint,
                    motion_score=sampled_frame.motion_score,
                    populate=False,
                    force_simulated=True,
                )
            alerts = self.alert_engine.evaluate(telemetry, analysis)
            self.indexer.index_frame(
                self._record(telemetry, analysis, alerts, sampled_frame.motion_score)
            )
            from src.video_ingest import jpeg_bytes

            processed = ProcessedFrame(
                telemetry=telemetry,
                analysis=analysis,
                alerts=alerts,
                image_jpeg=jpeg_bytes(sampled_frame.image_bgr),
                motion_score=sampled_frame.motion_score,
            )
            frames.append(processed)
            if on_frame is not None:
                on_frame(processed)
        return self._pack(frames, started, source=str(path), skipped_static=skipped)

    def run_bulk_simulated(self, count: int = 1000, seed: int = 7) -> dict[str, float]:
        """Analyze and index ``count`` offline frames. Returns timing stats."""

        self.reset()
        started = time.perf_counter()
        telemetry_frames = self.simulator.generate_bulk(count, seed=seed)
        records: list[FrameRecord] = []
        for telemetry in telemetry_frames:
            analysis = self.vlm.analyze(telemetry, populate=True, force_simulated=True)
            alerts = self.alert_engine.evaluate(telemetry, analysis)
            records.append(self._record(telemetry, analysis, alerts))
        analyze_s = time.perf_counter() - started
        index_started = time.perf_counter()
        self.indexer.index_many(records)
        index_s = time.perf_counter() - index_started
        return {
            "frames": float(count),
            "analyze_s": analyze_s,
            "index_s": index_s,
        }

    def generate_video_summary(self) -> str:
        """One sentence covering the indexed patrol and its distinct alerts."""

        total = self.indexer.count_frames()
        if total == 0:
            return "No patrol frames have been indexed yet."
        seen: list[str] = []
        for alert in self.indexer.all_alerts():
            message = str(alert.get("message", "")).strip()
            if message and message not in seen:
                seen.append(message)
        if not seen:
            return f"Patrol reviewed {total} frames and recorded no security alerts."
        if len(seen) > 4:
            head = "; ".join(seen[:4])
            return f"Patrol summary: {head}; plus {len(seen) - 4} more alerts."
        return f"Patrol summary: {'; '.join(seen)}."

    def ask_followup(self, question: str) -> str:
        """Answer a question about the indexed patrol.

        Gemini tool-calling is used when that mode is selected and a real API
        key is configured. The offline router calls the same four tools.
        """

        question = question.strip()
        if not question:
            return "Ask a question about the indexed patrol."
        if self.indexer.count_frames() == 0:
            return "No patrol is indexed yet. Run an analysis first."
        if self.vlm.mode == "gemini" and self.vlm.gemini_configured():
            try:
                return self._ask_gemini(question)
            except Exception as exc:
                detail = str(exc).splitlines()[0][:200]
                local = self._ask_local(question)
                return (
                    f"{local}\n\nGemini follow-up was unavailable ({detail}). "
                    "Answered from the local index."
                )
        return self._ask_local(question)

    def search_frames_by_object(self, keyword: str) -> str:
        rows = self.indexer.query_by_object(keyword)
        return _format_rows(rows, f"'{keyword.strip()}'")

    def search_frames_by_time(self, start: str, end: str) -> str:
        try:
            rows = self.indexer.query_by_time(start, end)
        except ValueError as exc:
            return str(exc)
        return _format_rows(rows, f"{start} to {end}")

    def semantic_search_events(self, query: str, k: int = 5) -> str:
        try:
            limit = int(k)
        except (TypeError, ValueError):
            limit = 5
        rows = self.indexer.semantic_search(query, k=limit)
        if not rows:
            return f"No indexed events were close to '{query}'."
        lines = [_format_frame_row(row) for row in rows]
        return f"Nearest indexed events for '{query}':\n" + "\n".join(lines)

    def get_all_alerts(self) -> str:
        alerts = self.indexer.all_alerts()
        if not alerts:
            return "No alerts."
        lines = [
            f"{alert.get('severity', '')} | {alert.get('timestamp', '')} | {alert.get('message', '')}"
            for alert in alerts
        ]
        return "\n".join(lines)

    def list_objects_text(self, zone: str | None = None) -> str:
        rows = self.indexer.query_by_zone(zone) if zone else self.indexer.all_frames()
        seen: list[str] = []
        for row in rows:
            for obj in row["objects"]:
                if obj not in seen:
                    seen.append(obj)
        if not seen:
            where = f" in {ZONE_LABELS.get(zone, zone)}" if zone else ""
            return f"No objects were indexed{where}."
        where = f" in the {ZONE_LABELS.get(zone, zone)}" if zone else ""
        return "Objects in the video" + where + ": " + ", ".join(seen) + "."

    def _consume_scenario(self, event: ScenarioEvent, with_images: bool) -> ProcessedFrame:
        telemetry = event.to_telemetry()
        analysis = self.vlm.analyze(telemetry, hint=event, force_simulated=True)
        alerts = self.alert_engine.evaluate(telemetry, analysis)
        self.indexer.index_frame(self._record(telemetry, analysis, alerts))
        image = None
        if with_images:
            from src.video_ingest import render_scene_card

            image = render_scene_card(
                title=analysis.caption,
                subtitle=analysis.activity,
                zone=telemetry.zone,
                footer=(
                    f"{telemetry.drone_id}  {ZONE_LABELS[telemetry.zone]}  "
                    f"{telemetry.altitude_m:.1f}m  {telemetry.timestamp:%H:%M:%S}"
                ),
            )
        return ProcessedFrame(
            telemetry=telemetry,
            analysis=analysis,
            alerts=alerts,
            image_jpeg=image,
        )

    def _record(
        self,
        telemetry: TelemetryFrame,
        analysis: FrameAnalysis,
        alerts: list[Alert],
        motion_score: float | None = None,
    ) -> FrameRecord:
        return FrameRecord(
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            altitude_m=telemetry.altitude_m,
            caption=analysis.caption,
            objects=list(analysis.objects),
            vehicle_details=analysis.vehicle_details,
            activity=analysis.activity,
            alerts=[alert.model_dump(mode="json") for alert in alerts],
            person_detected=analysis.person_detected,
            drone_id=telemetry.drone_id,
            lat=telemetry.lat,
            lon=telemetry.lon,
            battery_pct=telemetry.battery_pct,
            motion_score=motion_score,
        )

    def _pack(
        self,
        frames: list[ProcessedFrame],
        started: float,
        source: str,
        skipped_static: int,
    ) -> PatrolResult:
        alerts: list[Alert] = []
        for frame in frames:
            alerts.extend(frame.alerts)
        return PatrolResult(
            frames=frames,
            alerts=alerts,
            summary=self.generate_video_summary(),
            skipped_static=skipped_static,
            elapsed_s=time.perf_counter() - started,
            source=source,
        )

    def _video_ingestor(self):
        if self._ingestor is None:
            from src.video_ingest import VideoIngestor

            self._ingestor = VideoIngestor()
        return self._ingestor

    def _build_tools(self) -> list:
        from langchain_core.tools import tool

        agent = self

        @tool
        def search_frames_by_object(keyword: str) -> str:
            """Find indexed frames whose caption, objects, vehicle, or activity match a keyword such as truck or person."""

            return agent.search_frames_by_object(keyword)

        @tool
        def search_frames_by_time(start: str, end: str) -> str:
            """Find frames in an inclusive ISO-8601 range. Example start: 2026-11-28T12:00:00."""

            return agent.search_frames_by_time(start, end)

        @tool
        def semantic_search_events(query: str, k: int = 5) -> str:
            """Semantically search frame captions. Use this for fuzzy questions that are not an exact keyword."""

            return agent.semantic_search_events(query, k)

        @tool
        def get_all_alerts() -> str:
            """Return every security alert raised for the current patrol."""

            return agent.get_all_alerts()

        return [
            search_frames_by_object,
            search_frames_by_time,
            semantic_search_events,
            get_all_alerts,
        ]

    def _ask_local(self, question: str) -> str:
        text = question.lower()
        if any(word in text for word in ("alert", "alarm", "critical", "warning")):
            return self.get_all_alerts()
        if any(word in text for word in ("truck", "f150", "f-150", "ford")):
            keyword = "truck" if "truck" in text else "ford"
            return self.search_frames_by_object(keyword)
        if "vehicle" in text:
            return self.search_frames_by_object("vehicle")
        if "object" in text:
            return self.list_objects_text(self._mentioned_zone(text))
        zone = self._mentioned_zone(text)
        if zone is not None and any(word in text for word in ("what", "show", "event", "happen", "seen")):
            rows = self.indexer.query_by_zone(zone)
            return _format_rows(rows, ZONE_LABELS[zone])
        if any(word in text for word in ("person", "loiter", "someone")):
            return self.search_frames_by_object("person")
        stamps = _ISO_IN_QUESTION.findall(question)
        if len(stamps) >= 2:
            return self.search_frames_by_time(stamps[0], stamps[1])
        return self.semantic_search_events(question, k=3)

    def _ask_gemini(self, question: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        llm = self.vlm.build_chat_model().bind_tools(self._tools)
        messages: list = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
        for _step in range(4):
            ai_message = llm.invoke(messages)
            messages.append(ai_message)
            tool_calls = getattr(ai_message, "tool_calls", None) or []
            if not tool_calls:
                text = _message_text(ai_message)
                return text or "The model returned an empty answer."
            for call in tool_calls:
                name = call.get("name", "")
                args = call.get("args") or {}
                selected = self._tool_map.get(name)
                if selected is None:
                    output = f"Unknown tool {name}."
                else:
                    try:
                        output = selected.invoke(args)
                    except Exception as exc:
                        output = f"Tool {name} failed: {exc}"
                messages.append(
                    ToolMessage(content=str(output), tool_call_id=call.get("id", name))
                )
        return _message_text(messages[-1]) or self._ask_local(question)

    @staticmethod
    def _mentioned_zone(question: str) -> str | None:
        for zone, label in ZONE_LABELS.items():
            if label in question or zone in question:
                return zone
        return None


def _format_rows(rows: list[dict], label: str) -> str:
    if not rows:
        return f"No frames matched {label}."
    shown = rows[:20]
    lines = [_format_frame_row(row) for row in shown]
    header = f"{len(rows)} frame(s) matched {label}."
    if len(rows) > len(shown):
        header += f" Showing 20 of {len(rows)}."
    return header + "\n" + "\n".join(lines)


def _format_frame_row(row: dict) -> str:
    objects = ", ".join(row.get("objects") or []) or "-"
    vehicle = row.get("vehicle_details") or "-"
    return (
        f"[{row['timestamp']}] frame {row['frame_id']} zone={row['zone']} "
        f"alt={row['altitude_m']}m objects={objects} vehicle={vehicle} "
        f"activity={row['activity']} caption={row['caption']}"
    )
