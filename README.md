# Drone Security Analyst Agent

An autonomous security analyst prototype for a docked fixed-property drone (`FLYT-DOCK-01`). The system fuses simulated drone telemetry with video frame analysis, evaluates stateful security rules with actionable recommendations, indexes every frame into a hybrid SQLite + ChromaDB store, and exposes a LangChain tool-calling agent for patrol summaries and follow-up Q&A.

---

## 1. Feature Specification

### Value to Property Owners
- **24/7 Automated Aerial Vigilance:** Replaces passive CCTV recording review with real-time, telemetry-aware threat detection across key property zones (`main_gate`, `garage`, `perimeter`).
- **Context-Aware Temporal Alerts:** Eliminates single-frame false positives by tracking loitering persistence across consecutive frames and detecting recurring vehicle entries across separate visits.
- **Instant Auditability & Natural-Language Search:** Pairs deterministic SQL filtering (by time, zone, or object) with semantic vector search so security teams can query hours of footage in milliseconds.

### Key Requirements
1. **Telemetry & Video Ingestion:** Sample MP4 video at 1 FPS via OpenCV, score inter-frame motion (`cv2.absdiff`) to flag static frames, and synchronize each frame with drone telemetry (`frame_id`, `timestamp`, `drone_id`, `zone`, `lat`, `lon`, `altitude_m`, `battery_pct`).
2. **Vision-Language Analysis & Alerting:** Extract structured scene descriptions (`caption`, `objects`, `vehicle_details`, `person_detected`, `activity`) using `gemini-3.5-flash-lite` (with a deterministic `simulated` mode for offline QA) and evaluate stateful security rules with recommended operator actions.
3. **Cross-Domain Hybrid Indexing & Agentic Q&A:** Store every frame in SQLite (`data/frames.db`) and ChromaDB (`data/chroma_db`), and expose 4 LangChain tools to generate a 1-sentence patrol summary and answer follow-up questions.

---

## 2. Architecture Overview

See [`docs/architecture.mmd`](docs/architecture.mmd) (and [`docs/architecture.png`](docs/architecture.png)) for the full pipeline diagram.

```text
MP4 / Synthetic Patrol ──▶ VideoIngestor (1 FPS + Motion Filter) + TelemetrySimulator
                                      │
                                      ▼
                       VLMAnalyzer (gemini-3.5-flash-lite | simulated)
                                      │
                 ┌────────────────────┴────────────────────┐
                 ▼                                         ▼
        AlertEngine (Stateful)                    FrameIndexer (Hybrid)
   - Midnight loitering (CRITICAL)           - SQLite: data/frames.db
   - Repeat vehicle >30m (INFO/WARNING)      - ChromaDB: data/chroma_db
   - Perimeter alt <10m (WARNING)            - Backends: simple | minilm (CPU)
                 │                                         │
                 └────────────────────┬────────────────────┘
                                      ▼
                 SecurityAnalystAgent (LangChain @tool Calling)
                 - 1-sentence Video Summary
                 - Conversational Follow-up Q&A
                 - Streamlit Dashboard (src/app.py)
```

### Key Design Decisions
- **Dual-Mode VLM (`gemini` + `simulated`):** Local 7B+ VLMs are impractical on CPU-only laptops (Intel i7-1355U, 16 GB RAM, integrated Intel Iris Xe). Using `gemini-3.5-flash-lite` via `langchain-google-genai` delivers sub-2-second structured JSON vision analysis on real MP4 clips, while `simulated` mode guarantees reproducible offline unit tests and 1,000-frame benchmarking.
- **Motion-Delta Pre-Filtering:** Computing grayscale `cv2.absdiff` in `src/video_ingest.py` flags static frames (`motion_score < 8.0`) before invoking the VLM, reducing redundant API calls and latency.
- **Hybrid Indexing (SQLite + ChromaDB):** SQLite handles exact relational queries (`query_by_time`, `query_by_zone`, `query_by_object`, `count_entity_appearances`), while ChromaDB handles fuzzy semantic retrieval (`semantic_search`). Embedding backend defaults to deterministic offline `simple` hashing for fast CPU indexing and optionally supports `all-MiniLM-L6-v2` (`EMBEDDING_BACKEND=minilm`).
- **Stateful Temporal Visit Windows:** `AlertEngine` tracks consecutive night-loitering streaks (`00:00–05:00`, `>= 2` frames) and groups repeated vehicle sightings within a 30-minute `VISIT_GAP` so a parked car does not trigger false "entered twice" alerts.

---

## 3. Project Structure

```text
├── .env                        # Local API keys (gitignored)
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
├── TESTING.md
├── docs/
│   ├── architecture.mmd        # Mermaid system flowchart
│   ├── architecture.png        # Exported architecture diagram
│   └── report.pdf              # Technical evaluation report
├── sample_videos/              # Real MP4 test clips
├── src/
│   ├── __init__.py
│   ├── telemetry.py            # Drone telemetry & scripted patrol scenario
│   ├── video_ingest.py         # OpenCV 1 FPS sampler & motion filter
│   ├── vlm_analyzer.py         # Gemini Flash-Lite & simulated VLM adapter
│   ├── indexer.py              # Hybrid SQLite + ChromaDB frame indexer
│   ├── alert_engine.py         # Stateful rules + recommended security actions
│   ├── agent.py                # LangChain agent, summary & follow-up Q&A
│   └── app.py                  # Streamlit interactive dashboard
└── tests/
    └── test_agent.py           # Pytest QA suite + 1,000-frame benchmark
```

---

## 4. Setup & Running Instructions

### Prerequisites
- Python 3.11 (tested on Windows 11, CPU-only)
- Conda or `venv`

### 1. Create Environment & Install Dependencies
```powershell
conda create -n drone-agent python=3.11 -y
conda activate drone-agent
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the repository root:
```env
GOOGLE_API_KEY=your_google_ai_studio_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
VLM_MODE=gemini
EMBEDDING_BACKEND=simple
```
*(Note: If `GOOGLE_API_KEY` is omitted or left as a placeholder, the application safely falls back to `simulated` mode.)*

### 3. Run the Automated QA Suite
```powershell
python -m pytest -v -s
```

### 4. Launch the Streamlit Dashboard
```powershell
python -m streamlit run src/app.py
```
Open **`http://localhost:8501`** in your browser:
- Select **Simulated Scenario** to replay the scripted 6-frame patrol (`Person loitering at main gate, 00:01`, `Blue Ford F150 spotted at garage, 12:00`, `Blue Ford F150 entered twice today`, and low-altitude perimeter warning).
- Select **Upload or Sample MP4 Video** with `Analyzer = gemini` to analyze real MP4 footage (set frame 0 clock to `00:00` to test curfew loitering rules on real video).

---

## 5. AI-Assisted Development Log

Per assignment guidelines, AI coding assistants were integrated throughout the build and documented transparently:
- **Cursor AI (Agent & Tab):** Used to scaffold the modular Python layout (`telemetry.py`, `video_ingest.py`, `vlm_analyzer.py`, `indexer.py`, `alert_engine.py`, `agent.py`, `app.py`), generate Pydantic v2 validators for parsing VLM JSON responses, and draft initial Pytest test cases.
- **Human Engineering & Customization:** Configured isolated Conda Python 3.11 dependency pins (`numpy>=2.0.2,<2.3`, `opencv-python<5`) to resolve Windows ABI conflicts; customized the 30-minute temporal visit-window logic in `AlertEngine` and added concrete operator `recommendation` actions per rule; verified real-world `gemini-3.5-flash-lite` inference on MP4 clips (`clip1.mp4`, `clip2.mp4`); and authored architectural trade-offs and QA validation.