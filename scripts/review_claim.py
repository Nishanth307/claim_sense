"""Submit a human review decision for a paused claim.

Usage:
    python -m scripts.review_claim <claim_id> <APPROVE|REJECT> <amount> <reviewer> [notes]
"""
import sys

from app import db
from app.schemas import ReviewDecision
from app.service import review_claim

if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    db.init_db()
    claim_id, decision, amount, reviewer = sys.argv[1:5]
    notes = sys.argv[5] if len(sys.argv) > 5 else ""
    claim = review_claim(claim_id, ReviewDecision(decision=decision, approved_amount=float(amount),
                                                  reviewer=reviewer, notes=notes), verbose=True)
    print(f"  -> status {claim['status']} | final amount Rs.{claim['final_amount']:,.0f}\n")
    print("\n".join("    " + line for line in (claim["letter"] or "").splitlines()))
