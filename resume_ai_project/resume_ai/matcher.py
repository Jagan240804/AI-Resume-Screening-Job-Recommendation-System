"""Scoring: semantic similarity + skill coverage + experience fit, with explanations."""
import numpy as np
from .parser import anonymize, extract_skills

WEIGHTS = {"semantic": 0.40, "skills": 0.45, "experience": 0.15}


class Embedder:
    """Uses Sentence-BERT if installed, else TF-IDF."""
    def __init__(self):
        self.kind = "tfidf"
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.kind = "sbert"
        except Exception:
            self.model = None

    def similarity(self, query: str, docs: list[str]) -> np.ndarray:
        if self.kind == "sbert":
            from sentence_transformers import util
            q = self.model.encode(query, convert_to_tensor=True)
            d = self.model.encode(docs, convert_to_tensor=True)
            return util.cos_sim(q, d)[0].cpu().numpy()
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        m = vec.fit_transform([query] + docs)
        return cosine_similarity(m[0], m[1:])[0]


def experience_fit(have: float, need: float) -> float:
    if need <= 0:
        return 1.0
    return min(have / need, 1.0)


def score_candidate_for_jobs(candidate: dict, jobs, embedder: Embedder, weights=WEIGHTS):
    """candidate: output of parse_resume. jobs: DataFrame. Returns list of dicts, best first."""
    clean = anonymize(candidate["text"])
    job_texts = (jobs["title"] + ". " + jobs["description"] + " " + jobs["required_skills"]).tolist()
    sem = np.clip(embedder.similarity(clean, job_texts), 0, 1)
    cand_skills = set(candidate["skills"])

    results = []
    for i, job in jobs.reset_index(drop=True).iterrows():
        required = {s.strip().lower() for s in job["required_skills"].split(",") if s.strip()}
        matched = sorted(required & cand_skills)
        shown = set(candidate.get("demonstrated_skills", []))
        missing = sorted(required - cand_skills)
        # skill used in experience counts fully; only listed counts 0.7 (evidence-based)
        skill_cov = (sum(1.0 if s in shown or not shown else 0.7 for s in matched)
                     / len(required)) if required else 0.0
        exp = experience_fit(candidate["experience_years"], float(job["min_exp"]))
        total = (weights["semantic"] * sem[i] + weights["skills"] * skill_cov
                 + weights["experience"] * exp)
        results.append({
            "job_id": job["id"], "title": job["title"], "company": job["company"],
            "location": job["location"], "score": round(float(total) * 100, 1),
            "semantic": round(float(sem[i]) * 100, 1),
            "skill_coverage": round(skill_cov * 100, 1),
            "experience_fit": round(exp * 100, 1),
            "matched_skills": matched, "missing_skills": missing,
        })
    return sorted(results, key=lambda r: -r["score"])


def rank_candidates_for_job(job_row, candidates: dict, embedder: Embedder, weights=WEIGHTS):
    """Recruiter view. candidates: {name: parsed_resume}. Returns ranked list."""
    import pandas as pd
    single = pd.DataFrame([job_row])
    out = []
    for name, cand in candidates.items():
        r = score_candidate_for_jobs(cand, single, embedder, weights)[0]
        r["candidate"] = name
        out.append(r)
    return sorted(out, key=lambda r: -r["score"])
