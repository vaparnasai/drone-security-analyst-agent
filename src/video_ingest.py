"""OpenCV ingest for fixed-camera drone video.

Frames are sampled at 1 FPS. A cheap frame-difference score flags static
seconds so the analyst can skip redundant images. When no MP4 is available,
``generate_synthetic_video`` writes a short clip of labeled, moving rectangles
plus a JSON scene script the simulated analyzer can read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Mean absolute grayscale difference, on a 0-255 scale, below which a sampled
# frame is treated as redundant. Scene changes in the sample clip sit well
# above this; a repeated raw frame stays near codec noise.
DEFAULT_MOTION_THRESHOLD = 8.0

SAMPLE_SCRIPT: list[dict] = [
    {
        "zone": "main_gate",
        "label": "MAIN GATE",
        "caption": "Person standing at the main gate",
        "objects": ["person", "main gate"],
        "vehicle_details": None,
        "person_detected": True,
        "activity": "standing at the gate",
        "altitude_m": 18.0,
        "marker": "person",
    },
    {
        "zone": "main_gate",
        "label": "MAIN GATE",
        "caption": "Person still at the main gate",
        "objects": ["person", "main gate"],
        "vehicle_details": None,
        "person_detected": True,
        "activity": "remaining at the gate",
        "altitude_m": 17.5,
        "marker": "person",
    },
    {
        "zone": "garage",
        "label": "GARAGE",
        "caption": "Blue Ford F150 spotted at the garage",
        "objects": ["truck", "Blue Ford F150", "garage"],
        "vehicle_details": "Blue Ford F150",
        "person_detected": False,
        "activity": "vehicle arrival",
        "altitude_m": 24.0,
        "marker": "truck",
    },
    {
        "zone": "garage",
        "label": "GARAGE",
        "caption": "Blue Ford F150 parked at the garage",
        "objects": ["truck", "Blue Ford F150", "garage"],
        "vehicle_details": "Blue Ford F150",
        "person_detected": False,
        "activity": "vehicle idle",
        "altitude_m": 23.5,
        "marker": "truck",
    },
    {
        "zone": "garage",
        "label": "GARAGE",
        "caption": "Blue Ford F150 parked at the garage",
        "objects": ["truck", "Blue Ford F150", "garage"],
        "vehicle_details": "Blue Ford F150",
        "person_detected": False,
        "activity": "vehicle idle",
        "altitude_m": 23.5,
        "marker": "truck",
    },
    {
        "zone": "perimeter",
        "label": "PERIMETER",
        "caption": "Person near the perimeter fence",
        "objects": ["person", "fence", "perimeter"],
        "vehicle_details": None,
        "person_detected": True,
        "activity": "walking the fence line",
        "altitude_m": 8.0,
        "marker": "person",
    },
    {
        "zone": "garage",
        "label": "GARAGE",
        "caption": "Blue Ford F150 back at the garage",
        "objects": ["truck", "Blue Ford F150", "garage"],
        "vehicle_details": "Blue Ford F150",
        "person_detected": False,
        "activity": "vehicle present",
        "altitude_m": 22.0,
        "marker": "truck",
    },
    {
        "zone": "perimeter",
        "label": "PERIMETER",
        "caption": "Perimeter fence clear",
        "objects": ["fence", "perimeter"],
        "vehicle_details": None,
        "person_detected": False,
        "activity": "clear",
        "altitude_m": 24.0,
        "marker": "clear",
    },
]

# Sampled second 4 is a pixel copy of second 3 so the motion score can flag it.
FREEZE_SECOND = 4

ZONE_BGR = {
    "main_gate": (64, 48, 40),
    "garage": (36, 46, 52),
    "perimeter": (42, 52, 36),
}


class VideoIngestError(RuntimeError):
    """The MP4 could not be opened or contained no readable frames."""


@dataclass(frozen=True)
class IngestedFrame:
    """One frame sampled from the source video."""

    frame_id: int
    offset_s: float
    image_bgr: np.ndarray
    motion_score: float
    skipped: bool


def scene_script_path(video_path: str | Path) -> Path:
    return Path(video_path).with_suffix(".json")


def load_scene_script(video_path: str | Path) -> list[dict] | None:
    """Load the synthetic clip's scene hints, if the sidecar exists."""

    path = scene_script_path(video_path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise VideoIngestError(f"Scene script {path} has no frames list.")
    return frames


def jpeg_bytes(image_bgr: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR image as JPEG bytes for the dashboard gallery."""

    ok, buffer = cv2.imencode(
        ".jpg",
        image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise VideoIngestError("Could not encode a JPEG frame.")
    return buffer.tobytes()


def render_scene_card(title: str, subtitle: str, zone: str, footer: str) -> bytes:
    """Draw a small briefing card for a scripted frame that has no camera image."""

    image = np.full((360, 640, 3), ZONE_BGR.get(zone, (32, 32, 32)), dtype=np.uint8)
    accent = {"main_gate": (70, 90, 210), "garage": (190, 120, 50), "perimeter": (80, 170, 90)}
    cv2.rectangle(image, (0, 0), (640, 10), accent.get(zone, (120, 120, 120)), thickness=-1)
    cv2.putText(
        image,
        zone.replace("_", " ").upper(),
        (24, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    y = 110
    for line in _wrap(title, 42)[:3]:
        cv2.putText(
            image,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        y += 32
    cv2.putText(
        image,
        subtitle[:64],
        (24, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        footer[:70],
        (24, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )
    return jpeg_bytes(image)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if len(trial) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


class VideoIngestor:
    """Sample an MP4 at 1 FPS and score motion against the previous sample."""

    def __init__(self, motion_threshold: float = DEFAULT_MOTION_THRESHOLD) -> None:
        if motion_threshold < 0:
            raise ValueError("motion_threshold must be >= 0")
        self.motion_threshold = float(motion_threshold)

    def extract_frames(
        self,
        path: str | Path,
        sample_fps: float = 1.0,
        max_frames: int | None = None,
    ) -> list[IngestedFrame]:
        """Read ``path`` and return frames sampled at ``sample_fps``.

        ``motion_score`` is the mean absolute difference from the previous
        kept sample. The first sample is never skipped. Later samples with a
        score below ``motion_threshold`` are flagged ``skipped`` so callers
        can drop static seconds.
        """

        if sample_fps <= 0:
            raise ValueError("sample_fps must be positive")
        video_path = Path(path)
        if not video_path.exists():
            raise VideoIngestError(f"Video not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise VideoIngestError(f"OpenCV could not open {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps < 1.0:
            fps = 1.0
        step = max(int(round(fps / sample_fps)), 1)
        frames: list[IngestedFrame] = []
        previous_gray: np.ndarray | None = None
        frame_index = 0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if frame_index % step == 0:
                    # OpenCV may reuse the decode buffer on the next read.
                    image = image.copy()
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    if previous_gray is None:
                        score = 0.0
                        skipped = False
                    else:
                        score = float(cv2.absdiff(previous_gray, gray).mean())
                        skipped = score < self.motion_threshold
                    previous_gray = gray
                    frames.append(
                        IngestedFrame(
                            frame_id=len(frames) + 1,
                            offset_s=frame_index / fps,
                            image_bgr=image,
                            motion_score=score,
                            skipped=skipped,
                        )
                    )
                    if max_frames is not None and len(frames) >= max_frames:
                        break
                frame_index += 1
        finally:
            capture.release()

        if not frames:
            raise VideoIngestError(f"No frames could be read from {video_path}")
        return frames

    def generate_synthetic_video(
        self,
        path: str | Path,
        duration_s: int | None = None,
        fps: int = 10,
        size: tuple[int, int] = (640, 360),
    ) -> Path:
        """Write a sample MP4 and a JSON sidecar of per-second scene hints.

        Second 4 repeats second 3 exactly so ingest can flag a static frame.
        Other seconds move a colored rectangle and change the zone label.
        """

        if fps < 1:
            raise ValueError("fps must be at least 1")
        width, height = size
        if width < 64 or height < 64:
            raise ValueError("frame size is too small")
        duration = duration_s or len(SAMPLE_SCRIPT)
        if duration < 1:
            raise ValueError("duration_s must be at least 1")

        video_path = Path(path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = _open_writer(video_path, fps, (width, height))
        freeze_second = FREEZE_SECOND if duration > FREEZE_SECOND else None
        try:
            for second in range(duration):
                visual_second = second - 1 if second == freeze_second else second
                frame = _draw_script_frame(visual_second, width, height)
                for _tick in range(fps):
                    writer.write(frame)
        finally:
            writer.release()

        if not video_path.exists() or video_path.stat().st_size == 0:
            raise VideoIngestError(f"Failed to write {video_path}")

        hints = []
        for second in range(duration):
            script = SAMPLE_SCRIPT[second % len(SAMPLE_SCRIPT)]
            hints.append(
                {
                    "second": second,
                    "zone": script["zone"],
                    "caption": script["caption"],
                    "objects": list(script["objects"]),
                    "vehicle_details": script["vehicle_details"],
                    "person_detected": script["person_detected"],
                    "activity": script["activity"],
                    "altitude_m": script["altitude_m"],
                }
            )
        sidecar = {
            "sample_fps": 1,
            "note": (
                "Scene hints for simulated analysis. Gemini mode reads the "
                "pixels and ignores this file."
            ),
            "frames": hints,
        }
        scene_script_path(video_path).write_text(
            json.dumps(sidecar, indent=2),
            encoding="utf-8",
        )
        return video_path


def _open_writer(path: Path, fps: int, size: tuple[int, int]) -> cv2.VideoWriter:
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
        if writer.isOpened():
            return writer
        writer.release()
    raise VideoIngestError(
        f"OpenCV could not create a video writer for {path}. "
        "Install a build with the mp4v codec."
    )


def _draw_script_frame(second: int, width: int, height: int) -> np.ndarray:
    script = SAMPLE_SCRIPT[second % len(SAMPLE_SCRIPT)]
    zone = str(script["zone"])
    image = np.full((height, width, 3), ZONE_BGR.get(zone, (32, 32, 32)), dtype=np.uint8)
    x = 30 + (second % len(SAMPLE_SCRIPT)) * 70
    y = 140
    if script["marker"] == "truck":
        cv2.rectangle(image, (x, y), (x + 200, y + 110), (180, 90, 40), thickness=-1)
        cv2.putText(
            image,
            "F150",
            (x + 48, y + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    elif script["marker"] == "person":
        cv2.rectangle(image, (x + 40, y), (x + 110, y + 150), (70, 170, 80), thickness=-1)
    cv2.putText(
        image,
        str(script["label"]),
        (24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        str(script["caption"])[:52],
        (24, height - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return image


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "sample_patrol.mp4"
    ingestor = VideoIngestor()
    written = ingestor.generate_synthetic_video(output)
    for frame in ingestor.extract_frames(written):
        state = "skip" if frame.skipped else "keep"
        print(
            f"frame={frame.frame_id} t={frame.offset_s:.1f}s "
            f"motion={frame.motion_score:.2f} {state}"
        )
