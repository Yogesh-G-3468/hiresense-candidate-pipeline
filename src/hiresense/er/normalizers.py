"""Domain-aware canonicalizers for companies, cities, job titles, names, and contacts."""

from __future__ import annotations

import re
import unicodedata

# Explicit alias & rename registry -> canonical name
COMPANY_ALIASES: dict[str, str] = {
    "google": "Google",
    "google india": "Google",
    "alphabet": "Google",
    "goog": "Google",
    "meta": "Meta",
    "facebook": "Meta",
    "meta platforms": "Meta",
    "facebook india": "Meta",
    "x": "X",
    "twitter": "X",
    "x corp": "X",
    "ibm": "IBM",
    "international business machines": "IBM",
    "ibm india": "IBM",
    "tcs": "TCS",
    "tata consultancy services": "TCS",
    "infosys": "Infosys",
    "infy": "Infosys",
    "infosys technologies": "Infosys",
    "flipkart": "Flipkart",
    "flipkart internet": "Flipkart",
    "walmart flipkart": "Flipkart",
    "microsoft": "Microsoft",
    "msft": "Microsoft",
    "microsoft india": "Microsoft",
    "microsoft india r&d": "Microsoft",
    "microsoft r&d": "Microsoft",
    "amazon": "Amazon",
    "aws": "Amazon",
    "amazon web services": "Amazon",
    "amazon development centre": "Amazon",
    "amazon development center": "Amazon",
    "wipro": "Wipro",
    "wipro technologies": "Wipro",
    "paytm": "Paytm",
    "one97 communications": "Paytm",
    "swiggy": "Swiggy",
    "bundl technologies": "Swiggy",
    "zomato": "Zomato",
    "eternal": "Zomato",
    "salesforce": "Salesforce",
    "sfdc": "Salesforce",
    "salesforce com": "Salesforce",
    "pwc": "PwC",
    "pricewaterhousecoopers": "PwC",
    "pwc india": "PwC",
    "block": "Block",
    "square": "Block",
    "broadcom": "Broadcom",
    "vmware": "Broadcom",
    "razorpay": "Razorpay",
    "razorpay software": "Razorpay",
    "phonepe": "PhonePe",
    "atlassian": "Atlassian",
    "uber": "Uber",
    "uber technologies": "Uber",
    "uber india": "Uber",
    "stripe": "Stripe",
    "airbnb": "Airbnb",
    "linkedin": "LinkedIn",
    "linkedin india": "LinkedIn",
    "oracle": "Oracle",
    "adobe": "Adobe",
    "adobe systems": "Adobe",
    "netflix": "Netflix",
    "nvidia": "Nvidia",
    "intuit": "Intuit",
    "intuit india": "Intuit",
    "freshworks": "Freshworks",
}

_LEGAL_SUFFIX_RE = re.compile(
    r"\b(pvt\.?\s*ltd\.?|private\s+limited|limited|ltd\.?|inc\.?|incorporated|"
    r"llc|llp|corp\.?|corporation|pty\.?\s*ltd\.?|plc|co\.?|company)\b",
    re.IGNORECASE,
)

CITY_ALIASES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "bengaluru ka": "Bengaluru",
    "bangalore india": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "mumbai mh": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "gurgaon hr": "Gurugram",
    "new delhi": "New Delhi",
    "delhi ncr": "New Delhi",
    "delhi": "New Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "hyderabad ts": "Hyderabad",
    "chennai": "Chennai",
    "madras": "Chennai",
    "chennai tn": "Chennai",
    "pune": "Pune",
    "pune mh": "Pune",
    "noida": "Noida",
    "noida up": "Noida",
    "san francisco": "San Francisco",
    "sf": "San Francisco",
    "bay area": "San Francisco",
    "san francisco ca": "San Francisco",
    "new york": "New York",
    "nyc": "New York",
    "new york ny": "New York",
    "seattle": "Seattle",
    "seattle wa": "Seattle",
    "london": "London",
    "london uk": "London",
    "singapore": "Singapore",
    "sg": "Singapore",
}

NICKNAME_TO_CANON: dict[str, str] = {
    "abhi": "abhishek",
    "vik": "vikram",
    "sid": "siddharth",
    "bob": "robert",
    "rob": "robert",
    "chris": "christopher",
    "mike": "michael",
    "tom": "thomas",
    "dan": "daniel",
    "kartik": "karthik",
    "anannya": "ananya",
    "pryia": "priya",
}

_HONORIFIC_RE = re.compile(r"^\s*(dr|mr|ms|mrs|prof)\.?\s+", re.IGNORECASE)

TITLE_CANON_MAP: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"(?i)\bmember of technical staff\b|\bmts\b"), "Member of Technical Staff", "unknown"),
    (re.compile(r"(?i)\b(principal|distinguished)\b"), "Principal Engineer", "lead"),
    (re.compile(r"(?i)\bstaff\b"), "Staff Software Engineer", "lead"),
    (re.compile(r"(?i)\bengineering manager\b"), "Engineering Manager", "lead"),
    (re.compile(r"(?i)\btech(nical)?\s+lead\b"), "Technical Lead", "lead"),
    (re.compile(r"(?i)\blead data engineer\b"), "Lead Data Engineer", "lead"),
    (re.compile(r"(?i)\barchitect\b"), "Software Architect", "lead"),
    (re.compile(r"(?i)\bsde[-\s]?3\b|\bsenior\s+software\s+engineer\b"), "Senior Software Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\s+java\s+engineer\b"), "Senior Java Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\s+backend\s+engineer\b"), "Senior Backend Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\s+data\s+engineer\b"), "Senior Data Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\s+ml\s+engineer\b"), "Senior ML Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\s+platform\s+engineer\b"), "Senior Platform Engineer", "senior"),
    (re.compile(r"(?i)\b(senior|sr\.?)\b"), "Senior Engineer", "senior"),
    (re.compile(r"(?i)\bsde[-\s]?1\b|\bjunior\b|\bassociate software\b|\bgraduate engineer\b"), "Junior Software Engineer", "junior"),
    (re.compile(r"(?i)\bsde[-\s]?2\b|\bsoftware engineer ii\b"), "Software Engineer II", "mid"),
    (re.compile(r"(?i)\bconsultant\b"), "Consultant", "unknown"),
    (re.compile(r"(?i)\bspecialist\b"), "Specialist", "unknown"),
    (re.compile(r"(?i)\banalyst\b"), "Analyst", "unknown"),
    (re.compile(r"(?i)\bavp\b"), "Assistant Vice President", "unknown"),
    (re.compile(r"(?i)\bassociate\b"), "Associate", "unknown"),
    (re.compile(r"(?i)\bninja\b|\brockstar\b"), "Software Engineer", "unknown"),
    (re.compile(r"(?i)\bdata engineer\b"), "Data Engineer", "mid"),
    (re.compile(r"(?i)\bml engineer\b"), "ML Engineer", "mid"),
    (re.compile(r"(?i)\bbackend engineer\b"), "Backend Engineer", "mid"),
    (re.compile(r"(?i)\bfull stack developer\b"), "Full Stack Developer", "mid"),
    (re.compile(r"(?i)\bsoftware engineer\b"), "Software Engineer", "mid"),
]


def fold_ascii(text: str) -> str:
    """Fold Unicode diacritics (e.g. José -> Jose) cleanly to ASCII."""
    nkfd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nkfd if not unicodedata.combining(ch))


def normalize_company(raw: str | None) -> str | None:
    if not raw or not str(raw).strip():
        return None
    s = fold_ascii(str(raw)).strip()
    s = _LEGAL_SUFFIX_RE.sub("", s)
    s = re.sub(r"\([^)]*\)", lambda m: " " + m.group(0)[1:-1] + " ", s)
    key = re.sub(r"[^a-z0-9&]+", " ", s.lower()).strip()
    if key in COMPANY_ALIASES:
        return COMPANY_ALIASES[key]
    # Also strip trailing country token like "india" for alias lookup
    key_no_country = re.sub(r"\s+(india|usa|us|uk|sg|global)$", "", key).strip()
    if key_no_country in COMPANY_ALIASES:
        return COMPANY_ALIASES[key_no_country]
    return re.sub(r"\s+", " ", s.strip(" ,.-")).strip() or None


def normalize_city(raw: str | None) -> str | None:
    if not raw or not str(raw).strip():
        return None
    s = fold_ascii(str(raw)).strip()
    key = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    if key in CITY_ALIASES:
        return CITY_ALIASES[key]
    # Check before first comma
    first_part = re.sub(r"[^a-z0-9]+", " ", s.split(",")[0].lower()).strip()
    if first_part in CITY_ALIASES:
        return CITY_ALIASES[first_part]
    return s.split(",")[0].strip().title() or None


def normalize_title(raw: str | None) -> tuple[str | None, str]:
    """Return (canonical_title, inferred_seniority)."""
    if not raw or not str(raw).strip():
        return None, "unknown"
    s = re.sub(r"\s+", " ", str(raw)).strip()
    for pat, canon, sen in TITLE_CANON_MAP:
        if pat.search(s):
            return canon, sen
    return s, "unknown"


def parse_name_parts(raw: str | None) -> tuple[str, str, str, bool]:
    """Return (full_norm, first_canon, last_norm, first_is_initial)."""
    if not raw or not str(raw).strip():
        return "", "", "", False
    s = fold_ascii(str(raw)).strip()
    s = _HONORIFIC_RE.sub("", s)
    # Invert "Last, First"
    if "," in s:
        pieces = [p.strip() for p in s.split(",", 1)]
        if len(pieces) == 2 and pieces[0] and pieces[1]:
            s = f"{pieces[1]} {pieces[0]}"
    tokens = [t for t in re.split(r"[^A-Za-z]+", s.lower()) if t]
    if not tokens:
        return "", "", "", False
    first_raw = tokens[0]
    first_is_initial = len(first_raw) == 1
    first_canon = NICKNAME_TO_CANON.get(first_raw, first_raw)
    last_norm = tokens[-1] if len(tokens) > 1 else ""
    if len(tokens) == 1:
        return first_canon, first_canon, "", first_is_initial
    full_norm = f"{first_canon} {last_norm}".strip()
    return full_norm, first_canon, last_norm, first_is_initial


def normalize_email(raw: str | None) -> str | None:
    if not raw or "@" not in str(raw):
        return None
    return str(raw).strip().lower()


def email_local_part(email: str | None) -> str:
    if not email or "@" not in email:
        return ""
    return re.sub(r"[^a-z0-9]", "", email.split("@", 1)[0].lower())


def normalize_phone(raw: str | None) -> str | None:
    if not raw:
        return None
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) < 7:
        return None
    return digits[-10:]


def normalize_skill(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip())


def canonical_skill_set(skills: list[str] | None) -> frozenset[str]:
    if not skills:
        return frozenset()
    return frozenset(s.strip().lower() for s in skills if s and s.strip())
