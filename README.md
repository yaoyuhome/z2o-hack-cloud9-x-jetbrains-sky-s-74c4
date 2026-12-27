# SkyDraftDB

**Real-Time Esports Telemetry Database + Explainable AI Win-Probability & Tactical Coaching Engine**

Built for **Cloud9 x JetBrains: Sky's The Limit Hackathon 2026** (`https://cloud9.devpost.com/`) across all three themes: **Databases**, **Gaming**, and **Machine Learning / AI**.

---

## Problem

Esports coaches, analysts, and casters juggle fragmented match telemetry, raw draft spreadsheets, and opaque win-probability overlays that show a percentage without explaining *why* momentum shifted or *what* macro call to make next. Setting up heavy cloud warehouses or GPU pipelines just to analyze scrim telemetry slows down iteration between maps.

## Solution

**SkyDraftDB** unifies a lightweight, indexed **SQLite** esports telemetry store with an **explainable, online-calibrating logistic-regression model** and an interactive **dark-mode war-room dashboard**:

- **Databases**: Relational SQLite schema (`matches`, `telemetry_ticks`) with composite `(match_id, minute)` indexing, SQL window functions (`LAG(...) OVER (...)`) to detect match turning points, and team-level aggregations.
- **Machine Learning / AI**: Zero-dependency Python win-probability engine (`WinProbabilityModel`) with time-scaled feature engineering, per-feature logit attribution (explainability), online L2-regularized gradient descent calibration (`retrain_from_completed_matches`), and deterministic tactical callouts.
- **Gaming**: Draft synergy scoring across 8 tactical archetypes (`Vanguard`, `Controller`, `Marksman`, `Assassin`, `Enchanter`, `Bruiser`, `Mage`, `Sentinel`) and an interactive live match simulator (`index.html`).

## Architecture

```text
[ Live Telemetry / Draft Input ]
               │
               ▼
   ┌───────────────────────┐      ┌──────────────────────────────┐
   │  WinProbabilityModel  │◄────►│  SkyDraftDB (SQLite Engine)  │
   │  - Time-scaled feats  │      │  - matches & telemetry_ticks │
   │  - Logit attributions │      │  - LAG() swing detection     │
   │  - Online SGD fit     │      │  - Team summary rollups      │
   └───────────┬───────────┘      └──────────────┬───────────────┘
               │                                 │
               └──────────────┬──────────────────┘
                              ▼
             [ index.html — Dark-Mode War-Room UI ]
             (Live Win% Curve, SQL Inspector, AI Coach)
```

## Quickstart

Zero external packages required (Python 3.9+ standard library only):

```bash
# 1. Run the test suite
python3 -m unittest discover -q

# 2. Run the end-to-end SQLite + ML demo
python3 app.py

# 3. Open the interactive web demo in your browser
open index.html
```

## Open-Source Charity Support

SkyDraftDB is open source. If you find this useful, please consider supporting open-source maintainers via [Open Collective Open Source](https://opencollective.com/opensource).

---

## Ready-to-Paste Devpost Pitch Block

> **Inspiration**
> Modern esports teams generate rich match telemetry every minute, yet coaches still struggle to connect historical draft/match databases with explainable, real-time decision support during scrims and broadcasts. For the **Cloud9 x JetBrains: Sky's The Limit Hackathon 2026**, we built **SkyDraftDB** to bridge Databases, Gaming, and Machine Learning/AI in a single zero-dependency open-source toolkit.
>
> **What it does**
> SkyDraftDB ingests live esports match telemetry (gold/economy, objectives, eliminations, vision control, momentum, and draft synergy) into an indexed SQLite database, computes real-time win probabilities with feature-level logit attributions, detects the single biggest turning point using SQL window functions (`LAG`), retrains its weights online from completed matches, and surfaces actionable tactical coaching calls in a dark-mode interactive web war-room (`index.html`).
>
> **How we built it**
> - **Core Engine (`app.py`)**: Pure Python + `sqlite3` relational store with composite indexes, window-function swing queries, draft synergy scoring, and L2-regularized online logistic regression.
> - **Verification (`test_app.py`)**: Automated `unittest` suite covering draft synergy, probability calibration, SGD loss convergence, SQL window turning-point queries, and end-to-end execution.
> - **Interactive Demo (`index.html`)**: Self-contained HTML5/Canvas dark-mode war-room dashboard featuring live sliders, simulated match progression, feature attribution bars, and a SQL telemetry inspector.
>
> **What's next**
> Direct Riot Games / GRID live match API connectors, JetBrains IDE plugin integration for esports data engineers, and multi-title draft embeddings.
