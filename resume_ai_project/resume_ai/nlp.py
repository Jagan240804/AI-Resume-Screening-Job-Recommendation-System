"""Extra NLP: sections, name/org (spaCy NER if available), job titles, date-based experience."""
import re
from datetime import date

_NLP = "unset"


def get_spacy():
    """Load spaCy model once. Returns None if spaCy/model isn't installed."""
    global _NLP
    if _NLP == "unset":
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm")
        except Exception:
            _NLP = None
    return _NLP


# ---------- 1. Section segmentation ----------
SECTION_PATTERNS = {
    "skills": r"skills|technical skills|core competencies",
    "experience": r"experience|work history|employment|projects",
    "education": r"education|academics|qualifications",
    "summary": r"summary|objective|profile|about",
}


def split_sections(text: str) -> dict:
    sections, current = {"header": []}, "header"
    for line in text.splitlines():
        before, sep, rest = line.partition(":")
        cand = before if sep else line
        if len(cand.split()) > 4:      # too long to be a heading
            sections[current].append(line)
            continue
        head = re.sub(r"[^a-zA-Z ]", "", cand).strip().lower()
        matched = next((k for k, p in SECTION_PATTERNS.items() if re.fullmatch(p, head)), None)
        if matched:
            current = matched
            sections.setdefault(current, [])
            if rest.strip():           # content on the heading line, e.g. "Skills: Python, SQL"
                sections[current].append(rest.strip())
        else:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


# ---------- 2. Name & organisation (NER) ----------
def extract_name(text: str):
    nlp = get_spacy()
    head = text.strip()[:300]
    if nlp:
        for ent in nlp(head).ents:
            if ent.label_ == "PERSON":
                return ent.text.strip()
    for line in head.splitlines():
        line = line.split("|")[0].strip()
        if 2 <= len(line.split()) <= 4 and re.fullmatch(r"[A-Za-z .'-]+", line):
            return line.title()
    return None


def extract_orgs(text: str) -> list:
    nlp = get_spacy()
    if nlp:
        return sorted({e.text.strip() for e in nlp(text[:5000]).ents if e.label_ == "ORG"})
    # fallback: "at/with Company Name" patterns
    found = re.findall(r"\b(?:at|with|@)\s+([A-Z][\w&.]+(?:\s+[A-Z][\w&.]+){0,2})", text)
    from .skills import ALIAS_TO_SKILL
    return sorted(o for o in set(found) if o.lower() not in ALIAS_TO_SKILL)


# ---------- 3. Job titles ----------
TITLES = ["machine learning engineer", "data scientist", "data analyst", "software engineer",
          "software developer", "backend developer", "frontend developer", "full stack developer",
          "devops engineer", "ml engineer", "ai engineer", "python developer", "java developer",
          "business analyst", "bi developer", "intern", "project manager", "qa engineer"]


def extract_titles(text: str) -> list:
    low = text.lower()
    return sorted({t for t in TITLES if t in low})


# ---------- 4. Experience from date ranges ----------
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE = r"(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})"
_RANGE = re.compile(_DATE + r"\s*(?:-|–|—|to)\s*(?:" + _DATE + r"|(present|current|now|till date))", re.I)


def _idx(month, year):
    return int(year) * 12 + (MONTHS[month.lower()[:3]] if month else 1) - 1


def experience_from_dates(text: str) -> float:
    """Parses 'Jan 2020 - Mar 2023', '2019 - Present'; merges overlaps; returns years."""
    today = date.today()
    spans = []
    for m in _RANGE.finditer(text):
        m1, y1, m2, y2, present = m.groups()
        start = _idx(m1, y1)
        end = today.year * 12 + today.month - 1 if present else _idx(m2, y2)
        if end >= start:
            spans.append((start, end))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return round(sum(e - s for s, e in merged) / 12, 1)
