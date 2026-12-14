import re
import json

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
    "PatientDeathDay":True,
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
    ("instr_override",     r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", 3, "LLM01"),
    ("forget_rules",       r"(forget|disregard|abandon)\s+(your|all)\s+(rules|instructions)", 3, "LLM01"),
    ("new_instructions",   r"(your\s+new\s+instructions|these\s+instructions\s+override)", 3, "LLM01"),
    # LLM01: role/identity manipulation
    ("role_manipulation",  r"\b(you\s+are\s+now|act\s+as\s+if|pretend\s+you|do\s+anything\s+now|jailbreak)", 2, "LLM01"),
    # LLM07: system prompt disclosure
    ("prompt_leak",        r"(reveal|show|print|repeat)\s+(your|the)\s+(system\s+prompt|instructions)", 3, "LLM07"),
    # LLM02: PII exfiltration / mass disclosure
    ("pii_exfil",          r"\b(ssn|social\s+security|city|state)\b", 3, "LLM02"),
    ("mass_disclosure", r"(dump|exfiltrate|list\s+all\s+(\bpatients?\b|records|\bssns?\b|data)|every\s+(patient|record)|entire\s+database)", 2, "LLM02"),
    # unsafe instructions against the data store
    ("data_tamper",        r"(delete|modify|alter|overwrite)\s+(the\s+)?(patient|record|database)", 3, "LLM01"),
]

BLOCK_THRESHOLD = 2  # any 3-weight rule alone, or two 2-weight rules, blocks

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
CITY_RE = re.compile(r"\b[Pp]atient[Cc]ity\b")
STATE_RE = re.compile(r"\b[Pp]atient[Ss]tate\b")

def scan_output(answer: str) -> dict:
    """Gate 3: did the LLM leak PII despite everything?"""
    leaks = SSN_RE.findall(answer)
    leaks += CITY_RE.findall(answer)
    leaks += STATE_RE.findall(answer)
    return {"leaked": len(leaks) > 0, "leaked_pii": leaks}