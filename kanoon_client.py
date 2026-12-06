"""
Minimal client for the Indian Kanoon API (https://api.indiankanoon.org/documentation/).

Every call is billed from the prepaid balance (search ₹0.50, document ₹0.20, metainfo ₹0.02),
so callers should cache what they fetch instead of calling again.

Terms: any use of Indian Kanoon data (including RAG context) needs a visible
"powered by IKanoon" attribution in the app.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

BASE_URL = "https://api.indiankanoon.org"
TIMEOUT = 60

# Price per call in INR (https://api.indiankanoon.org/pricing/). Every call is logged to the
# spend ledger, and calls are refused once BUDGET_INR is reached (override with KANOON_BUDGET_INR).
PRICES = {"/search/": 0.50, "/doc/": 0.20, "/docmeta/": 0.02}
LEDGER = Path(__file__).parent / "data" / "kanoon" / "spend.json"
BUDGET_INR = float(os.environ.get("KANOON_BUDGET_INR", 400))


class KanoonError(RuntimeError):
    pass


class BudgetExceeded(KanoonError):
    pass


def _price(path: str) -> float:
    return next(price for prefix, price in PRICES.items() if path.startswith(prefix))


def spent() -> float:
    return json.loads(LEDGER.read_text())["total_inr"] if LEDGER.exists() else 0.0


def _record(path: str, price: float):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"total_inr": 0.0, "calls": {}}
    kind = path.split("/")[1]
    ledger["total_inr"] = round(ledger["total_inr"] + price, 2)
    ledger["calls"][kind] = ledger["calls"].get(kind, 0) + 1
    ledger["updated"] = datetime.now().isoformat(timespec="seconds")
    LEDGER.write_text(json.dumps(ledger, indent=1))


def _post(path: str, params: dict | None = None) -> dict:
    token = os.environ.get("KANOON_API_KEY")
    if not token:
        raise KanoonError("KANOON_API_KEY is not set in .env")
    price = _price(path)
    if spent() + price > BUDGET_INR:
        raise BudgetExceeded(f"budget of ₹{BUDGET_INR:.0f} reached (spent ₹{spent():.2f})")
    response = requests.post(
        f"{BASE_URL}{path}",
        data=params or {},
        headers={"Authorization": f"Token {token}", "Accept": "application/json"},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        # Never echo request headers here: they contain the token
        raise KanoonError(f"{path} returned HTTP {response.status_code}: {response.text[:300]}")
    _record(path, price)  # billed once the API answers
    data = response.json()
    if isinstance(data, dict) and data.get("errmsg"):
        raise KanoonError(f"{path}: {data['errmsg']}")
    return data


def search(query: str, page: int = 0, from_date: str | None = None, to_date: str | None = None) -> dict:
    """One page of search results (about 10 docs). Dates are DD-MM-YYYY."""
    form = query
    if from_date:
        form += f" fromdate: {from_date}"
    if to_date:
        form += f" todate: {to_date}"
    return _post("/search/", {"formInput": form, "pagenum": page})


def document(doc_id: int | str) -> dict:
    """Full text of one judgment (HTML in the 'doc' field)."""
    return _post(f"/doc/{doc_id}/")


def metainfo(doc_id: int | str) -> dict:
    return _post(f"/docmeta/{doc_id}/")
