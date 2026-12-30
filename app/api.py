from app import config, db
from app.schemas import ReviewDecision
from app.service import (
    ClaimNotFoundError,
    ReviewConflictError,
    process_claim,
    review_claim,
    sample_claim_dir,
    save_upload,
)
from fastapi import FastAPI, File, HTTPException, UploadFile, status


app = FastAPI(
    title="ClaimSense - Agentic Motor Claims API",
    description="Upload claim documents, get an AI decision and let adjusters / SIU approve or reject."
)

db.init_db()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": config.GEMINI_MODEL
    }

@app.post("/claims")
def submit_claim(
        claim_form: UploadFile = File(..., description="Claim form PDF"),
        survey_report: UploadFile = File(..., description="Survey report PDF"),
        fir: UploadFile | None = File(None, description="Police FIR PDF (optional)")):
    files = {
        "claim_form": claim_form,
        "survey_report": survey_report,
        "fir": fir
    }
    contents = {}
    for name, upload in files.items():
        if upload is None:
            continue
        if not (upload.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{name} must be a PDF")
        data = upload.file.read()
        if not data or not data.startswith(b"%PDF-"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{name} is empty or not a valid PDF")
        contents[name] = data
    claim_id, folder = save_upload(contents)
    # Runs synchronously (~10-20 s). In production: put the claim on a queue (SQS) and return 202 immediately.
    return process_claim(claim_id, folder)

@app.post("/claims/sample/{claim_id}")
def run_sample_claim(claim_id: str):
    """Process one of the 20 bundled sample claims (handy for demos)."""
    try: 
        folder = sample_claim_dir(claim_id)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error))
    return process_claim(claim_id, folder)

@app.get("/claims/samples")
def list_sample_claims():
    if not config.SAMPLE_CLAIMS_DIR.exists():
        return []
    return sorted(p.name for p in config.SAMPLE_CLAIMS_DIR.iterdir() if p.is_dir())

@app.get("/claims")
def list_all_claims(status: str | None = None):
    """Work queues, e.g. /claims?status=PENDING_ADJUSTER or /claims?status=PENDING_SIU"""
    return db.list_claims(status)


@app.get("/claims/{claim_id}")
def get_claim(claim_id: str):
    claim = db.get_claim(claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Claim {claim_id} not found")
    return {
        **claim, 
        "audit_trail": db.get_audit(claim_id)
    }

@app.post("/claims/{claim_id}/review")
def submit_review(claim_id: str, review: ReviewDecision):
    try:
        return review_claim(claim_id, review)
    except ClaimNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error))
    except ReviewConflictError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))

