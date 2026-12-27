# ClaimSense — Agentic Motor Insurance Claims Processor

An end-to-end motor insurance claims processing agent built with **LangGraph**, **Google Gemini (`google-genai`)**, **FastAPI**, **Streamlit**, and **SQLite**.

The agent reads uploaded claim PDFs (claim form, surveyor report, optional police FIR), validates policy rules, checks policy wording exclusions via RAG, computes deterministic depreciation/deductibles/payable amounts, scores fraud signals, and either auto-approves or pauses (`interrupt()`) for Adjuster / SIU human review.

---

## Problem & Solution

### The Problem
Motor insurance claims teams spend significant manual effort reviewing unstructured PDFs (claim forms, surveyor inspection tables, and police FIRs), cross-checking policy wording exclusions, calculating part-wise depreciation and deductibles, and catching inconsistencies or fraud red flags. Purely manual processing is slow and inconsistent, while letting an LLM handle everything end-to-end introduces arithmetic mistakes, hallucinated policy clauses, and non-auditable decisions.

### What ClaimSense Solves
ClaimSense automates claims triage and settlement by separating **document understanding** (LLM) from **financial & regulatory rules** (deterministic Python) inside an auditable LangGraph workflow:
- **Zero-OCR PDF Intake**: Reads each document in isolation into strict Pydantic schemas so cross-document contradictions stay visible.
- **Grounded Coverage Checks**: Uses clause-level RAG over `policy_wording.md` and validates that cited exclusion IDs actually exist in the retrieved clauses.
- **Exact Payout Math**: Computes metal/plastic/glass depreciation, zero-dep add-ons, deductibles, and constructive total loss (>75% IDV) deterministically in Python.
- **Fraud & Risk Routing**: Combines rule-based red flags (watchlist garages, early/repeat claims, inflated estimates, FIR mismatches) with LLM-detected story contradictions to route claims to `AUTO_APPROVE`, `ADJUSTER_REVIEW`, or `SIU_INVESTIGATION`.
- **Human-in-the-Loop & Audit Trail**: Never auto-rejects; pauses via LangGraph `interrupt()` for Adjuster/SIU sign-off and logs every step in SQLite.

---

## Workflow

```
intake (PDFs -> JSON via Gemini)
  └─> policy_check (Python rules)
        ├─ issues found ──────────────────────────┐
        └─ policy OK -> coverage_check (RAG + LLM) -> assess_amount (Python) ─┤
                                                                              ▼
                                                                       fraud_check (LLM + Python)
                                                                              │
                                                                         route_claim
                                                                   ┌──────────┴──────────┐
                                                             AUTO_APPROVE        ADJUSTER / SIU
                                                                   │               human_review (pause/resume)
                                                                   └──────────┬──────────┘
                                                                              ▼
                                                                     finalize (decision + letter)
```

---

## Setup & Running Locally

### 1. Create virtual environment & install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional overrides:
# GEMINI_MODEL=gemini-2.5-flash
# EMBEDDING_MODEL=gemini-embedding-001
# USD_TO_INR=92
```

### 3. Generate sample database & claim PDFs

Creates `data/claims.db` (25 policies, 13 garages, 5 prior claims), 20 sample claim PDFs in `data/sample_claims/`, and `data/evals_labels.csv`:

```bash
python -m scripts.generate
```

### 4. Start the backend & UI

In terminal 1 (FastAPI backend on port `8000`):

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

In terminal 2 (Streamlit portal on port `8501`):

```bash
streamlit run ui/portal.py --server.port 8501 --server.headless true
```

- **Streamlit Portal**: http://localhost:8501
- **FastAPI Docs (Swagger)**: http://127.0.0.1:8000/docs

---

## Setup & Running with Docker Compose

Ensure Docker Desktop (or the Docker daemon) is running and `.env` is configured in the project root, then build and start both services:

```bash
docker compose up --build
```

- **Streamlit Portal**: http://localhost:8501
- **FastAPI Docs (Swagger)**: http://localhost:8000/docs

To stop the containers:

```bash
docker compose down
```

### 5. CLI & Evaluations

Process a single sample claim or all claims from the CLI:

```bash
python -m scripts.process_claim CLM-1001
python -m scripts.process_claim --all
```

Submit a human review decision for a paused claim:

```bash
python -m scripts.review_claim CLM-1008 APPROVE 90000 "Asha Verma" "Verified survey report"
```

Run the 20-claim evaluation suite:

```bash
python -m evals.run_evals
```

---

## Folder Architecture

```
ClaimSense-insurance/
├── app/
│   ├── api.py            # FastAPI endpoints (/claims, /review, /health)
│   ├── config.py         # Model names, pricing, file paths, business thresholds
│   ├── db.py             # SQLite persistence (policies, claims, garages, audit_log)
│   ├── graph.py          # LangGraph state machine & node definitions
│   ├── intake.py         # Per-document PDF extraction into Pydantic schemas
│   ├── judgements.py     # LLM judgment steps (coverage, consistency, customer letter)
│   ├── llm.py            # Gemini client wrapper (structured output, text, embeddings, retry)
│   ├── policy_rag.py     # Clause-level policy wording chunking & cosine-similarity retrieval
│   ├── rules.py          # Deterministic policy checks, depreciation, fraud score, routing
│   ├── schemas.py        # Pydantic schemas for extraction, coverage, consistency, review
│   └── service.py        # Orchestration helpers (process_claim, review_claim, uploads)
├── ui/
│   └── portal.py         # Streamlit UI (Claimant, Adjuster, SIU, Manager Dashboard)
├── scripts/
│   ├── generate.py       # Generates SQLite reference data, 20 sample PDFs, and eval labels
│   ├── process_claim.py  # CLI runner for sample claims
│   └── review_claim.py   # CLI runner for human review decisions
├── evals/
│   └── run_evals.py      # 20-claim evaluation suite (route, rec, fraud, payable, latency)
├── data/                 # Generated DB, sample PDFs, uploads, and policy_wording.md
├── requirements.txt      # Python dependencies
├── dockerfile            # Container image definition
└── docker-compose.yml    # Multi-service container setup (API + UI)
```

### Quick Links

- **Core App**: [`app/api.py`](app/api.py) · [`app/service.py`](app/service.py) · [`app/graph.py`](app/graph.py) · [`app/llm.py`](app/llm.py) · [`app/rules.py`](app/rules.py) · [`app/schemas.py`](app/schemas.py)
- **Data & RAG**: [`app/config.py`](app/config.py) · [`app/db.py`](app/db.py) · [`app/intake.py`](app/intake.py) · [`app/judgements.py`](app/judgements.py) · [`app/policy_rag.py`](app/policy_rag.py)
- **UI & Scripts**: [`ui/portal.py`](ui/portal.py) · [`scripts/generate.py`](scripts/generate.py) · [`scripts/process_claim.py`](scripts/process_claim.py) · [`scripts/review_claim.py`](scripts/review_claim.py)
- **Evaluations & Infra**: [`evals/run_evals.py`](evals/run_evals.py) · [`requirements.txt`](requirements.txt) · [`dockerfile`](dockerfile) · [`docker-compose.yml`](docker-compose.yml)
