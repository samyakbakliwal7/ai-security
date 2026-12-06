"""
The one list of insurers the whole project knows about.

Everything else (court-case fetching, the ClaimCase model, policy-document ingest, the agent's
tools) reads from here, so adding an insurer is one entry in this list.

name     canonical display name, used in all stored records and metadata
slug     used in file names (insurance-docs/<slug>__...pdf)
search   name used in Indian Kanoon searches
title_re regex that must match a judgment's title for the insurer to count as a PARTY
         (older and alternate names included, e.g. Max Bupa -> Niva Bupa)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class InsurerInfo:
    name: str
    slug: str
    search: str
    title_re: str


INSURERS = [
    InsurerInfo("HDFC ERGO", "hdfc-ergo", "HDFC ERGO", r"hdfc\s*ergo"),
    InsurerInfo("ICICI Lombard", "icici-lombard", "ICICI Lombard", r"i\.?\s*c\.?\s*i\.?\s*c\.?\s*i\.?\s*lombard"),
    InsurerInfo("Star Health", "star-health", "Star Health", r"star\s*health"),
    InsurerInfo("Niva Bupa", "niva-bupa", "Bupa", r"(niva|max)\s*bupa"),
    InsurerInfo("Care Health", "care-health", "Care Health", r"care\s*health|religare\s*health"),
    InsurerInfo("Bajaj Allianz", "bajaj-allianz", "Bajaj Allianz", r"bajaj\s*(allianz|general)"),
    InsurerInfo("New India Assurance", "new-india", "New India Assurance", r"new\s*india\s*assurance"),
    InsurerInfo("United India", "united-india", "United India Insurance", r"united\s*india"),
    InsurerInfo("National Insurance", "national-insurance", "National Insurance", r"national\s*insurance"),
    InsurerInfo("Oriental Insurance", "oriental", "Oriental Insurance", r"oriental\s*insurance"),
    InsurerInfo("Tata AIG", "tata-aig", "Tata AIG", r"tata\s*a\.?\s*i\.?\s*g"),
    InsurerInfo("Aditya Birla Health", "aditya-birla-health", "Aditya Birla Health", r"aditya\s*birla\s*health"),
    InsurerInfo("ManipalCigna", "manipal-cigna", "Cigna", r"manipal\s*cigna|cigna\s*ttk"),
    InsurerInfo("Reliance General", "reliance-general", "Reliance General", r"reliance\s*general"),
    InsurerInfo("SBI General", "sbi-general", "SBI General", r"sbi\s*general"),
    InsurerInfo("Royal Sundaram", "royal-sundaram", "Royal Sundaram", r"royal\s*sundaram"),
    InsurerInfo("Cholamandalam MS", "cholamandalam", "Cholamandalam", r"cholamandalam"),
    InsurerInfo("IFFCO Tokio", "iffco-tokio", "IFFCO Tokio", r"iffco\s*-?\s*tokio"),
    InsurerInfo("Future Generali", "future-generali", "Future Generali", r"future\s*generali|generali\s*central"),
    InsurerInfo("Bharti AXA", "bharti-axa", "Bharti AXA", r"bharti\s*axa"),
    InsurerInfo("Digit", "digit", "Go Digit", r"go\s*digit"),
    InsurerInfo("Acko", "acko", "Acko", r"acko"),
]

INSURER_NAMES = tuple(i.name for i in INSURERS)
BY_NAME = {i.name: i for i in INSURERS}
BY_SLUG = {i.slug: i for i in INSURERS}
