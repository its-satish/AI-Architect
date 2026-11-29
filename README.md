![AI Architect Banner](docs/assets/banner.jpg)

# AI Architect (ArchDiagram AI) — Offline Research Architecture Diagram Studio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Optional_Local_LLM-000000?logo=ollama&logoColor=white)
![Export](https://img.shields.io/badge/Export-1200_DPI_SVG%2FPNG-2ea44f)
![Offline](https://img.shields.io/badge/Mode-100%25_Offline-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**AI Architect** (`ArchDiagram AI`) turns structured text prompts derived from research code into publication-quality architecture diagrams sized for IEEE single-column layouts, rendered in Times New Roman bold and exported at 1200 DPI — running completely offline on your local machine.

---

## Studio Interface

![ArchDiagram AI Web Studio](docs/assets/ui_screenshot.png)

## Sample Outputs

| IEEE 2-Column Overview (`300 DPI` preview) | Slide 16:9 Landscape (`300 DPI` preview) |
| :---: | :---: |
| ![IEEE Overview Diagram](docs/samples/sample_ieee_overview.png) | ![Slide 16:9 Diagram](docs/samples/sample_slide16x9.png) |

---

## Architecture Pipeline

```mermaid
flowchart LR
    A[Structured Prompt] --> B[Deterministic Parser & Validator]
    B --> C{Ollama Creator LLM?}
    C -- Yes --> D[Shape & Label Refinement]
    C -- No --> E[Keyword Rules Fallback]
    D --> F[Deterministic Layout & Orthogonal Routing]
    E --> F
    F --> G[1200 DPI PNG / SVG Export]
```

---

## Key Capabilities

### 1. Deterministic Layout, Routing & 1200 DPI Export
- **Structured Prompt Parsing:** Parses and validates structured architecture descriptions into deterministic graph representations.
- **Publication-Ready Rendering:** Layouts, orthogonal edge routing, typography (Times New Roman bold), and IEEE single-column sizing are computed deterministically.
- **High-Resolution Output:** Exports crisp 1200 DPI figures ready for academic papers.

### 2. Local LLM Refinement (Creator via Ollama)
- **Local GPU Refinement:** Uses an Ollama-hosted local LLM (*Creator*) to refine shape and label choices from keyword rules without altering graph topology or placing elements.
- **Full Auditability & Offline Fallback:** Every LLM decision is logged; if Ollama is unavailable, deterministic keyword rules handle everything seamlessly.

### 3. Local & LAN Web Interface
- **Browser Studio (`http://127.0.0.1:8765`):** Interactive web UI for authoring prompts, previewing diagrams, and exporting figures.
- **LAN Sharing (`start_lan.bat`):** Optional local-network mode to access the studio from other devices on a private network.

---

## Repository Structure

```text
AI-Architect/
└── archdiagram/
    └── archdiagram/
        ├── archdiag/       # Core parser, layout, routing, rendering & FastAPI/web server
        ├── bench/          # Benchmarks & evaluation scripts
        ├── examples/       # Sample architecture prompts
        ├── fonts/          # Typography assets
        ├── prompt/         # Prompt templates & LLM instructions
        ├── tests/          # Automated test suite
        ├── web/            # Browser UI assets
        ├── requirements.txt
        ├── setup.bat / setup.ps1
        └── start.bat / start.sh / start_lan.bat
```

---

## Tech Stack
- **Backend / Engine:** Python 3.10+, deterministic diagram layout & rendering pipeline
- **Local LLM:** Ollama (optional, with automatic keyword-rule fallback)
- **Web UI:** Local HTTP server + browser frontend

---

## Quick Start

### Windows
```bat
cd archdiagram\archdiagram
setup.bat          # Creates .venv, installs Python deps, sets up Ollama & runs self-test
start.bat          # Launches the studio at http://127.0.0.1:8765
```
To skip Ollama setup and use deterministic keyword rules only:
```powershell
.\setup.ps1 -SkipOllama
```

### Linux / macOS
```bash
cd archdiagram/archdiagram
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./start.sh
```
