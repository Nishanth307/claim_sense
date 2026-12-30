import os 
from pathlib import Path

from dotenv import load_dotenv 

load_dotenv()

# ---------------------------------------------------------------------------
# Models (Gemini)
# ---------------------------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# Model,"Price (Input, Output)",Key Notes
# Gemini 4 Carbon,"($4.00, $20.00)","Increased from ($2.00, $10.00) on Dec 1, 2026"
# Gemini 4 Argon,"($4.00, $20.00)","Increased from ($2.00, $10.00) on Dec 1, 2026"
# Gemini 4 Neon,"($3.00, $15.00)",1M context; no free tier
# Gemini Helium,"($1.50, $7.50)",Default model shown in the docs on this page
# Gemini 4 Hydrogen,"($1.50, $7.50)",Flat rate across 1M context; has free tier
# Gemini 3.1 Pro Preview,"($2.00, $12.00)","Jumps to ($4.00, $18.00) for prompts >200K tokens"
# Gemini 3.8 Flash,"($0.75, $3.75)","Doubles to ($1.50, $7.50) on Jan 1, 2027"
# Gemini 3.6 Flash,"($0.75, $3.75)","Doubles to ($1.50, $7.50) on Jan 1, 2027"
# Gemini 3.5 Flash-Lite,"($0.30, $2.50)",Standard rate; has free tier
# Gemini 3.1 Flash-Lite,"($0.25, $1.50)",Text/image/video input ($0.50 audio)
# Price per 1 million tokens in USD: (input, output). Check https://ai.google.dev/gemini-api/docs/pricing before quoting costs.
PRICES_USD_PER_1M = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (0.75, 3.75),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-helium": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-carbon": (4.00, 20.00)
}

USD_TO_INR = float(os.getenv("USD_TO_INR", "92"))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "claims.db"                     # business data: policies, claims, audit log
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.db"     # LangGraph state, so a paused claim can resume later
SAMPLE_CLAIMS_DIR = DATA_DIR / "sample_claims"       # 20 ready-made claims (PDFs) for demos and evals
UPLOADS_DIR = DATA_DIR / "uploads"                   # claims submitted through the API / portal
POLICY_WORDING_PATH = DATA_DIR / "policy_wording.md" # policy rules used for extraction and validation
POLICY_INDEX_PATH = DATA_DIR / "policy_index.json"   # cached embeddings of policy clauses
EVAL_LABELS_PATH = DATA_DIR / "evals_labels.csv"    # ground truth labels for evals

# ---------------------------------------------------------------------------
# Business rules (the "risk appetite" of the insurer)
# ---------------------------------------------------------------------------
AUTO_APPROVE_LIMIT_INR = 50_000 
FRAUD_SIU_THRESHOLD = 50
FRAUD_REVIEW_THRESHOLD = 25
TOTAL_LOSS_RATIO = 0.75
INTIMATION_DAYS_LIMIT = 7
EARLY_CLAIM_DAYS = 30
ESTIMATE_INFLATION_RATIO = 1.40
RETRIEVAL_TOP_K = 6