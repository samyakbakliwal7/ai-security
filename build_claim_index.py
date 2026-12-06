"""
Step 3 of the claim-experience pipeline: build the search index from data/claim_cases.db.

SQLite is the source of truth; the Chroma collection "claim_experiences" is disposable and is
rebuilt from it every time (so it can never drift out of sync).

Only the validated summary is embedded and stored. The raw judgment text never enters Chroma.

Usage:
    python build_claim_index.py
"""

import json
import sqlite3

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from claim_models import ClaimCase
from extract_cases import DB_PATH
from rag_app import CHROMA_DIR, embeddings

CLAIMS_COLLECTION = "claim_experiences"


def to_document(case: ClaimCase) -> Document:
    # What gets embedded: reason + treatment + summary, so searches like
    # "knee surgery rejected as pre-existing" match by meaning.
    text = (
        f"{case.condition_or_treatment}. Insurer's reason: {case.insurer_reason} "
        f"Decision: {case.commission_reasoning} {case.summary}"
    )
    # Chroma metadata: flat values only, no None. Dates as integers so they can be range-filtered.
    metadata = {
        "source_id": case.source_id,
        "url": case.url,
        "insurer": case.insurer,
        "commission": case.commission,
        "decision_date": case.decision_date.isoformat(),
        "decision_year": case.decision_date.year,
        "rejection_category": case.rejection_category,
        "outcome": case.outcome,
        "claim_type": case.claim_type,
        "condition": case.condition_or_treatment,
        "insurer_reason": case.insurer_reason,
        "clause_cited": case.clause_cited or "",
        "commission_reasoning": case.commission_reasoning,
        "amount_claimed_inr": case.amount_claimed_inr or 0,
        "amount_awarded_inr": case.amount_awarded_inr or 0,
    }
    return Document(page_content=text, metadata=metadata)


def main():
    db = sqlite3.connect(DB_PATH)
    cases = [ClaimCase.model_validate_json(row[0]) for row in db.execute("SELECT record FROM cases")]
    if not cases:
        raise SystemExit("No records in the database. Run fetch_cases.py and extract_cases.py first.")

    # Safe to delete: this collection is rebuilt from SQLite. The policy-document collection is untouched.
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if CLAIMS_COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(CLAIMS_COLLECTION)

    Chroma.from_documents(
        [to_document(c) for c in cases],
        embeddings(),
        collection_name=CLAIMS_COLLECTION,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"Indexed {len(cases)} cases in '{CLAIMS_COLLECTION}'")


if __name__ == "__main__":
    main()
