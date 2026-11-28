# Testing & Verification Documentation

All automated verification lives in `tests/test_agent.py` and runs cleanly offline using `pytest` with isolated temporary SQLite/ChromaDB directories (`tmp_path`).

## 1. Execution Command
```powershell
python -m pytest -v -s
```

## 2. Test Cases & Coverage

| Test Function | Scenario Validated | Expected Outcome | Status |
| :--- | :--- | :--- | :--- |
| `test_package_imports` | Imports all core modules, validates `TelemetrySimulator.generate_bulk(5)`, zone labels, and `VLMAnalyzer` initialization. | All imports succeed; 5 valid `TelemetryFrame` objects returned. | **PASSED** |
| `test_truck_logged_and_queryable` | Runs scripted patrol; queries SQLite (`query_by_object("truck")`), entity counter, ChromaDB semantic search, and LangChain follow-up tools (`Show all truck events`, `What objects were in the video?`). | 3 truck frames logged (`Blue Ford F150` at `12:00:00`); all 4 LangChain tools registered and returning accurate answers. | **PASSED** |
| `test_midnight_loitering_alert` | Evaluates consecutive person detections at `main_gate` at `00:00:00` and `00:01:00`. | Single `CRITICAL` alert (`Person loitering at main gate, 00:01`) fired on frame 2 only (not frame 1); 1-line summary includes alert. | **PASSED** |
| `test_repeat_vehicle_entered_twice` | Evaluates `Blue Ford F150` at `12:00:00`, `12:00:20` (same visit), and `16:10:00` (return visit > 30m later). | No alert at `12:00:20`; single `INFO` alert (`Blue Ford F150 entered twice today`) triggered at `16:10`. | **PASSED** |
| `test_low_altitude_perimeter_alert` | Evaluates person detected at `perimeter` with `altitude_m = 8.2` (< `10.0m` threshold). | `WARNING` alert (`Person detected at perimeter at 8.2m altitude`) triggered. | **PASSED** |
| `test_synthetic_video_flags_static_frame` | Generates an 8-second OpenCV MP4 with frame 4 identical to frame 3, then extracts frames at 1 FPS. | Static frame flagged (`skipped=True`) via `cv2.absdiff` motion score `< 8.0`; active frames retained. | **PASSED** |
| `test_scalability_index_1000_frames` | Analyzes, batch-indexes into SQLite + ChromaDB, and queries 1,000 telemetry-fused frames (`< 5.0s` SLA). | 1,000 frames indexed, 100 truck hits + 5 semantic hits retrieved in **0.614s** total. | **PASSED** |

---

## 3. Scalability Benchmark Output

Measured on Windows 11 (13th Gen Intel Core i7-1355U, 16 GB RAM, CPU-only, `EMBEDDING_BACKEND=simple`):

```text
scalability frames=1000 analyze_s=0.064 index_s=0.517 query_s=0.008 total_s=0.614 truck_hits=100 semantic_hits=5
```

- **Analysis Throughput:** `0.064s` for 1,000 frames
- **Hybrid Batch Indexing (SQLite + ChromaDB):** `0.517s`
- **Combined Query Latency (SQL filter + Zone filter + Semantic Search + Entity Count):** `0.008s`
- **Total End-to-End Time:** **`0.614s`** (well under the `5.0s` target)

---

## 4. Real-Video & Dynamic Input Validation (Manual E2E)

In addition to automated offline tests, the system was validated end-to-end in `src/app.py` with **`VLM_MODE=gemini`** (`gemini-3.5-flash-lite`) using real MP4 clips (`sample_videos/clip1.mp4`, `sample_videos/clip2.mp4`):
- **Daytime Overhead Parking (`clip1.mp4`, `12:00`):** Accurately captioned parked/moving vehicles across 12 sampled frames with 0 false alerts; Q&A correctly listed detected objects (`Cars / Vehicles`, `Parking spaces`, `Lane markings`) and confirmed 0 trucks.
- **Twilight Pedestrian Patrol (`clip2.mp4`, `00:00`):** Accurately detected a person walking near a bench/walkway across 6 sampled frames, triggered `CRITICAL · Person loitering at main gate, 00:00`, displayed the security recommendation (*"Trigger main-gate floodlight, dispatch on-duty security guard, and maintain optical tracking on subject."*), and generated the 1-sentence summary (`Patrol summary: Person loitering at main gate, 00:00.`).