"""
The one shape every claim experience is stored in, whatever its source.

Right now the only source is consumer commission judgments from Indian Kanoon.
Reddit posts can later be added as another source_type with the same fields.

Fields are deliberately limited:
- Literal fields force the LLM to pick from fixed values, so we can filter and count.
- Free-text fields have length caps, so a manipulated input can't smuggle in an essay.
- No names, addresses or policy numbers: judgments contain them, we never store them.
"""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from insurers import INSURER_NAMES

SCHEMA_VERSION = 2  # v2: commission includes the state/district; stricter relevance

Insurer = Literal[INSURER_NAMES]  # every insurer in insurers.py

RejectionCategory = Literal[
    "pre_existing_disease",        # condition existed before the policy
    "non_disclosure",              # something not declared in the proposal form
    "waiting_period",              # claim fell inside an initial/specific waiting period
    "exclusion",                   # treatment excluded by the policy wording
    "not_medically_necessary",     # "hospitalisation not required", OPD-type treatment
    "room_rent_or_sublimit",       # proportionate deduction, capped amounts
    "documentation",               # missing documents, late intimation
    "fraud_or_misrepresentation",
    "policy_lapsed_or_not_in_force",
    "other",
]

Outcome = Literal[
    "policyholder_won",         # insurer told to pay in full
    "policyholder_partly_won",  # insurer told to pay part
    "insurer_won",              # rejection upheld
    "not_decided_on_merits",    # dismissed on technical grounds (time limit, jurisdiction, ...)
]

# 8+ consecutive digits = policy, claim, account or phone number. We never store those.
_LONG_NUMBER = re.compile(r"\d[\d\s-]{7,}\d")


class ClaimCase(BaseModel):
    """One decided claim dispute, extracted from a judgment."""

    schema_version: int = SCHEMA_VERSION
    source_type: Literal["consumer_court"] = "consumer_court"
    source_id: str = Field(description="Indian Kanoon document id")
    url: str
    commission: str = Field(max_length=70, description="e.g. 'NCDRC', 'Tamil Nadu State Commission'")
    decision_date: date

    insurer: Insurer
    product: str | None = Field(None, max_length=80, description="Policy/product name if stated")
    claim_type: Literal["cashless", "reimbursement", "unknown"]
    condition_or_treatment: str = Field(min_length=1, max_length=120, description="'not stated' if unknown")

    rejection_category: RejectionCategory
    insurer_reason: str = Field(max_length=300, description="Why the insurer rejected or cut the claim")
    clause_cited: str | None = Field(None, max_length=150)

    outcome: Outcome
    commission_reasoning: str = Field(max_length=400, description="Why the commission decided as it did")
    amount_claimed_inr: int | None = None
    amount_awarded_inr: int | None = Field(None, description="Claim amount ordered, excluding compensation and costs")

    summary: str = Field(max_length=700, description="Plain-language summary; this is what gets embedded")

    @field_validator("product", "condition_or_treatment", "insurer_reason", "clause_cited",
                     "commission_reasoning", "summary")
    @classmethod
    def no_identifying_numbers(cls, value):
        if value and _LONG_NUMBER.search(value):
            raise ValueError("contains a long number (policy/claim/account no.); not allowed")
        return value
