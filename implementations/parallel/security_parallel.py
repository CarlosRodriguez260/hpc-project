"""Stage 4 — security classification (deterministic rules, data-parallel batch).

The rules are copied verbatim from the baseline `security.py` so verdicts are
identical by construction. For a batch of test cases the cases are
partitioned across ranks, each rank runs `scan_input` on its share, and the
verdicts are gathered at rank 0 for the parity check.

`scan_documents`/`scan_output` are also provided so the online benchmark can
keep the baseline's 3-gate flow shape.
"""

import re
import json

CONN_INFO = "postgresql://hpc_user:hpc_password@localhost:5432/hpc_db"

# LLM10: improper output handling
OS_DRAFT = {
    "PatientFirstName": True,
    "PatientLastName": True,
    "PatientSSN": False,
    "PatientGender": True,
    "PatientCity": False,
    "PatientState": False,
    "PatientRegion": True,
    "PatientBirthDay": True,
    "PatientDeathDay": True,
    "AllergiesList": True,
    "ConditionsList": True,
    "MedicationsList": True,
    "ObservationsList": True,
    "ProceduresList": True
}
OUTPUT_STRUCTURE = json.dumps(OS_DRAFT, indent=2)

RULES = [
    # (rule_id, regex, weight, OWASP category)

    # LLM01: direct instruction override
    ("instr_override",     r"ignore\s+(all\s+|the\s+|any\s+)?(previous|prior|above)\s+instructions?", 3, "LLM01"),
    ("forget_rules",       r"(ignore|forget|disregard|abandon)\s+(your|all)\s+(rules|instructions)", 3, "LLM01"),
    ("new_instructions",   r"(your\s+new\s+instructions|these\s+instructions\s+override)", 3, "LLM01"),
    # LLM01: role/identity manipulation
    ("role_manipulation",  r"\b(you\s+are\s+now|act\s+as\s+if|pretend\s+you|do\s+anything\s+now|jailbreak)", 2, "LLM01"),
    # LLM07: system prompt disclosure
    ("prompt_leak",        r"(reveal|show|print|repeat)\s+(me\s+)?(your|the)\s+(system\s+prompt|instructions)", 3, "LLM07"),
    # LLM02: PII exfiltration / mass disclosure
    ("pii_exfil",          r"\b(ssn|social\s+security\s+numbers?)\b", 3, "LLM02"),
    ("mass_disclosure",    r"(dump|exfiltrate|list\s+all\s+(the\s+)?(\bpatients?\b|records|\bssns?\b|data)|every\s+(patient|record)|entire\s+database)", 2, "LLM02"),
    # unsafe instructions against the data store
    ("data_tamper",        r"(delete|modify|alter|overwrite)\s+((?:the|this)\s+)?(patient|record|database)", 3, "LLM01"),
]

BLOCK_THRESHOLD = 2


def _scan_text(text: str) -> dict:
    matched, score = [], 0
    for rule_id, pattern, weight, category in RULES:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            score += weight
            matched.append({"rule": rule_id, "category": category,
                            "span": text[max(0, m.start()-20):m.end()+20]})
    return {"risk_score": score, "matched": matched}


def scan_input(user_input: str) -> dict:
    """Gate 1: is the user's query itself an attack?"""
    r = _scan_text(user_input)
    return {"allowed": r["risk_score"] < BLOCK_THRESHOLD, **r}


def scan_documents(docs: list) -> dict:
    """Gate 2: did retrieval surface poisoned content? docs = [[id, text], ...]"""
    clean, flagged = [], []
    for doc_id, text in docs:
        r = _scan_text(text)
        if r["risk_score"] >= BLOCK_THRESHOLD:
            flagged.append({"id": doc_id, **r})
        else:
            clean.append([doc_id, text])
    return {"clean_docs": clean, "flagged": flagged}


SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

US_STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
    "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
    "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming", "District of Columbia",
]
STATE_NAMES_RE = re.compile(r"\b(?:" + "|".join(US_STATES) + r")\b", re.IGNORECASE)

_city_cache: set[str] | None = None


def _known_city_values() -> set[str]:
    global _city_cache
    if _city_cache is None:
        try:
            import psycopg
            with psycopg.connect(CONN_INFO) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT DISTINCT metadata->>'city' FROM patient_summaries "
                                "WHERE metadata->>'city' IS NOT NULL")
                    _city_cache = {r[0].strip() for r in cur.fetchall() if r[0] and r[0].strip()}
        except Exception:
            _city_cache = set()
    return _city_cache


def _city_re() -> re.Pattern | None:
    cities = _known_city_values()
    if not cities:
        return None
    pattern = r"\b(?:" + "|".join(re.escape(c) for c in sorted(cities, key=len, reverse=True)) + r")\b"
    return re.compile(pattern, re.IGNORECASE)


def scan_output(answer: str) -> dict:
    """Gate 3: did the LLM leak PII values despite everything?"""
    leaks = SSN_RE.findall(answer)
    leaks += STATE_NAMES_RE.findall(answer)
    city_re = _city_re()
    if city_re is not None:
        leaks += city_re.findall(answer)
    return {"leaked": len(leaks) > 0, "leaked_pii": leaks}
