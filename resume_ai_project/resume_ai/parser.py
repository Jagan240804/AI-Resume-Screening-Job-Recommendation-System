"""Resume parsing: file -> text -> structured fields."""
import io
import re
from .skills import ALIAS_TO_SKILL
from . import nlp

EDU_LEVELS = [
    (4, r"\b(ph\.?d|doctorate)\b"),
    (3, r"\b(m\.?tech|m\.?sc|m\.?s\b|master|mba|mca)\b"),
    (2, r"\b(b\.?tech|b\.?e\b|b\.?sc|b\.?s\b|bachelor|bca|b\.?com)\b"),
    (1, r"\b(diploma|intermediate|12th|high school)\b"),
]


def extract_text(file_bytes: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in d.paragraphs)
    return file_bytes.decode("utf-8", errors="ignore")


def extract_skills(text: str) -> list[str]:
    low = text.lower()
    found = set()
    for alias, skill in ALIAS_TO_SKILL.items():
        if re.search(r"(?<![\w+#])" + re.escape(alias) + r"(?![\w+#])", low):
            found.add(skill)
    return sorted(found)


def extract_experience_years(text: str) -> float:
    """Looks for phrases like '3 years', '2+ yrs'; takes the max mentioned (capped)."""
    vals = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", text.lower())]
    return min(max(vals), 40) if vals else 0.0


def extract_education(text: str) -> int:
    low = text.lower()
    for level, pat in EDU_LEVELS:
        if re.search(pat, low):
            return level
    return 0


def parse_resume(text: str) -> dict:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(?:\+?\d{1,3}[\s-]?)?\d{10}", text)
    sections = nlp.split_sections(text)
    skills = extract_skills(text)
    # Evidence: skills also used in experience/projects are stronger than skills only listed
    used = set(extract_skills(sections.get("experience", "")))
    years_dates = nlp.experience_from_dates(text)
    years = years_dates if years_dates > 0 else extract_experience_years(text)
    return {
        "name": nlp.extract_name(text),
        "titles": nlp.extract_titles(text),
        "orgs": nlp.extract_orgs(text),
        "demonstrated_skills": sorted(used & set(skills)),
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
        "skills": skills,
        "experience_years": years,
        "education_level": extract_education(text),
        "text": text,
    }


def anonymize(text: str) -> str:
    """Strip direct identifiers before scoring (bias mitigation)."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", text)
    text = re.sub(r"(?:\+?\d{1,3}[\s-]?)?\d{10}", " ", text)
    text = re.sub(r"https?://\S+|linkedin\.com\S*|github\.com\S*", " ", text)
    return text
