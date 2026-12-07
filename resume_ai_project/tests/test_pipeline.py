import pandas as pd
from resume_ai.parser import parse_resume
from resume_ai.matcher import Embedder, score_candidate_for_jobs


def test_ml_resume_ranks_ml_job_first():
    text = open("data/sample_resume.txt").read()
    cand = parse_resume(text)
    assert "pytorch" in cand["skills"] and cand["experience_years"] == 3
    jobs = pd.read_csv("data/jobs.csv")
    top = score_candidate_for_jobs(cand, jobs, Embedder())[0]
    assert top["title"] == "Machine Learning Engineer"
    print(top)
