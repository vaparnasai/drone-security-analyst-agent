"""Vision-language analysis of one drone frame.

``VLM_MODE`` selects the backend:

- ``gemini`` sends a base64 JPEG plus telemetry context to
  ``ChatGoogleGenerativeAI`` and parses a structured JSON object.
- ``simulated`` is deterministic and offline. Scripted hints, a bulk-population
  rule, or a motion-only caption are used so unit tests and the 1,000-frame
  benchmark never call the network.

The model name comes from ``GEMINI_MODEL`` and defaults to
``gemini-3.5-flash-lite``.
"""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.telemetry import ZONE_LABELS, ScenarioEvent, TelemetryFrame

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class VLMError(RuntimeError):
    """Gemini was selected but the frame could not be analyzed."""


class FrameAnalysis(BaseModel):
    """Structured description of a single frame."""

    model_config = ConfigDict(extra="ignore")

    caption: str
    objects: list[str] = Field(default_factory=list)
    vehicle_details: str | None = None
    person_detected: bool = False
    activity: str

    @field_validator("objects", mode="before")
    @classmethod
    def _coerce_objects(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value)]

    @field_validator("person_detected", mode="before")
    @classmethod
    def _coerce_person(cls, value: object) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)

    @field_validator("vehicle_details", mode="before")
    @classmethod
    def _coerce_vehicle(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in {"", "none", "null", "n/a", "unknown", "no vehicle"}:
            return None
        return text


def gemini_key_configured() -> bool:
    """True when ``GOOGLE_API_KEY`` is present and not a placeholder."""

    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        return False
    lowered = key.lower()
    placeholders = ("paste_your", "your_key", "your-api-key", "changeme", "todo")
    return not any(token in lowered for token in placeholders)


class VLMAnalyzer:
    """Analyze one frame with Gemini or with the offline rule backend."""

    def __init__(self, mode: str | None = None) -> None:
        load_dotenv(ENV_PATH)
        selected = (mode or os.getenv("VLM_MODE", "simulated")).strip().lower()
        if selected not in {"gemini", "simulated"}:
            raise ValueError("VLM_MODE must be 'gemini' or 'simulated'.")
        self.mode = selected
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._chat = None

    def gemini_configured(self) -> bool:
        return gemini_key_configured()

    def analyze(
        self,
        telemetry: TelemetryFrame,
        image_bgr: np.ndarray | None = None,
        hint: ScenarioEvent | dict | None = None,
        motion_score: float | None = None,
        populate: bool = False,
        force_simulated: bool = False,
    ) -> FrameAnalysis:
        """Return a structured description of this frame.

        ``force_simulated`` keeps the scripted scenario and the bulk benchmark
        offline even when the process default is Gemini. Video analysis leaves
        it false so ``VLM_MODE=gemini`` reads the image.
        """

        offline = force_simulated or self.mode == "simulated"
        if offline:
            if hint is not None:
                return self._from_hint(hint)
            if populate:
                return self._populate(telemetry)
            return self._motion_only(telemetry, motion_score)
        if image_bgr is None:
            raise VLMError("Gemini mode needs a frame image.")
        return self._analyze_gemini(telemetry, image_bgr)

    def build_chat_model(self):
        """Construct the shared Gemini chat model and enable a local response cache."""

        if not self.gemini_configured():
            raise VLMError(
                "GOOGLE_API_KEY is missing or still a placeholder. "
                "Switch the analyzer to simulated mode, or set a real key in .env."
            )
        self._enable_response_cache()
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )

    def _enable_response_cache(self) -> None:
        try:
            from langchain_community.cache import SQLiteCache
            from langchain_core.globals import set_llm_cache
        except ImportError:
            return
        cache_path = ENV_PATH.parent / "data" / "llm_cache.db"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        set_llm_cache(SQLiteCache(database_path=str(cache_path)))

    def _from_hint(self, hint: ScenarioEvent | dict) -> FrameAnalysis:
        if isinstance(hint, ScenarioEvent):
            return FrameAnalysis(
                caption=hint.caption,
                objects=list(hint.objects),
                vehicle_details=hint.vehicle_details,
                person_detected=hint.person_detected,
                activity=hint.activity,
            )
        return FrameAnalysis(
            caption=str(hint.get("caption") or "Frame"),
            objects=list(hint.get("objects") or []),
            vehicle_details=hint.get("vehicle_details"),
            person_detected=bool(hint.get("person_detected", False)),
            activity=str(hint.get("activity") or "unknown"),
        )

    def _populate(self, telemetry: TelemetryFrame) -> FrameAnalysis:
        """Deterministic labels for the 1,000-frame benchmark.

        Every 10th frame is a Blue Ford F150. Every remaining 15th frame
        contains a person. Everything else is a quiet scan of the current zone.
        """

        zone_label = ZONE_LABELS[telemetry.zone]
        if telemetry.frame_id % 10 == 0:
            return FrameAnalysis(
                caption=f"Blue Ford F150 spotted at {zone_label}",
                objects=["truck", "Blue Ford F150", zone_label],
                vehicle_details="Blue Ford F150",
                person_detected=False,
                activity="vehicle present",
            )
        if telemetry.frame_id % 15 == 0:
            return FrameAnalysis(
                caption=f"Person spotted at {zone_label}",
                objects=["person", zone_label],
                vehicle_details=None,
                person_detected=True,
                activity="person present",
            )
        return FrameAnalysis(
            caption=f"Quiet {zone_label} scan",
            objects=[zone_label],
            vehicle_details=None,
            person_detected=False,
            activity="patrol scan",
        )

    def _motion_only(
        self,
        telemetry: TelemetryFrame,
        motion_score: float | None,
    ) -> FrameAnalysis:
        """Conservative fallback for an uploaded video with no scene script.

        This path does not invent people or vehicles, so a missing model cannot
        raise a false security alert.
        """

        zone_label = ZONE_LABELS[telemetry.zone]
        moving = motion_score is not None and motion_score >= DEFAULT_MOTION_FOR_CAPTION
        if motion_score is None:
            caption = f"Patrol view of the {zone_label}"
        elif moving:
            caption = f"Motion at the {zone_label}"
        else:
            caption = f"Static scene at the {zone_label}"
        return FrameAnalysis(
            caption=caption,
            objects=["motion"] if moving else [],
            vehicle_details=None,
            person_detected=False,
            activity="motion detected" if moving else "static",
        )

    def _analyze_gemini(
        self,
        telemetry: TelemetryFrame,
        image_bgr: np.ndarray,
    ) -> FrameAnalysis:
        from langchain_core.messages import HumanMessage

        if self._chat is None:
            self._chat = self.build_chat_model()
        prompt = _gemini_prompt(telemetry)
        encoded = _jpeg_base64(image_bgr)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                },
            ]
        )
        try:
            response = self._chat.invoke([message])
        except Exception as exc:
            raise VLMError(f"Gemini request failed: {exc}") from exc
        return _parse_analysis(_message_text(response))


# Shared with the motion caption. Kept here so vlm does not import video_ingest.
DEFAULT_MOTION_FOR_CAPTION = 8.0


def _gemini_prompt(telemetry: TelemetryFrame) -> str:
    clock = telemetry.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    return (
        "You are a fixed-property security camera analyst. "
        "Describe only what is visible in the image. Telemetry is context and "
        "must not be used to invent a person or a vehicle.\n"
        "Return one JSON object and no markdown, with exactly these keys:\n"
        "caption (string), objects (array of short strings), "
        "vehicle_details (string such as 'blue Ford F150', or null), "
        "person_detected (boolean), activity (short string).\n\n"
        "Telemetry:\n"
        f"- drone_id: {telemetry.drone_id}\n"
        f"- timestamp: {clock}\n"
        f"- zone: {telemetry.zone}\n"
        f"- altitude_m: {telemetry.altitude_m}\n"
        f"- battery_pct: {telemetry.battery_pct}\n"
        f"- lat: {telemetry.lat}\n"
        f"- lon: {telemetry.lon}\n"
    )


def _jpeg_base64(image_bgr: np.ndarray) -> str:
    if image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        raise VLMError("Gemini input must be a 3-channel BGR image.")
    rgb = np.ascontiguousarray(image_bgr[:, :, :3][:, :, ::-1])
    image = Image.fromarray(rgb)
    image.thumbnail((768, 768))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=70)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _message_text(message: object) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _parse_analysis(text: str) -> FrameAnalysis:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(raw)
        if match is None:
            snippet = raw[:180].replace("\n", " ")
            raise VLMError(f"Gemini did not return JSON. Response started: {snippet}")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise VLMError(f"Gemini returned malformed JSON: {exc}") from exc
    if isinstance(payload, list):
        payload = next((item for item in payload if isinstance(item, dict)), None)
    if not isinstance(payload, dict):
        raise VLMError("Gemini JSON was not an object.")
    payload.setdefault("caption", "No caption returned")
    payload.setdefault("activity", "unknown")
    payload.setdefault("objects", [])
    payload.setdefault("person_detected", False)
    return FrameAnalysis.model_validate(payload)
