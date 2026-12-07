import pandas as pd
import streamlit as st
from resume_ai.parser import extract_text, parse_resume
from resume_ai.matcher import Embedder, score_candidate_for_jobs, rank_candidates_for_job, WEIGHTS

st.set_page_config(page_title="AI Resume Screener", layout="wide")


@st.cache_resource
def get_embedder():
    return Embedder()


@st.cache_data
def load_jobs():
    return pd.read_csv("data/jobs.csv")


emb, jobs = get_embedder(), load_jobs()
st.title("AI Resume Screening & Job Recommendation")
st.caption(f"Semantic engine: {emb.kind.upper()} · Scores assist human review; they are not hiring decisions.")

tab1, tab2 = st.tabs(["Candidate: find jobs", "Recruiter: screen resumes"])

with st.sidebar:
    st.header("Scoring weights")
    ws = st.slider("Semantic similarity", 0.0, 1.0, WEIGHTS["semantic"])
    wk = st.slider("Skill coverage", 0.0, 1.0, WEIGHTS["skills"])
    we = st.slider("Experience fit", 0.0, 1.0, WEIGHTS["experience"])
    total = (ws + wk + we) or 1
    weights = {"semantic": ws / total, "skills": wk / total, "experience": we / total}

with tab1:
    f = st.file_uploader("Upload resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], key="c")
    if f:
        cand = parse_resume(extract_text(f.read(), f.name))
        st.subheader(cand["name"] or "Candidate")
        st.caption(f"Titles: {', '.join(cand['titles']) or '-'} · Organisations: {', '.join(cand['orgs']) or '-'}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Experience (yrs)", cand["experience_years"])
        c2.metric("Education level (0-4)", cand["education_level"])
        c3.metric("Skills found", len(cand["skills"]))
        st.write("**Detected skills:**", ", ".join(cand["skills"]) or "none")
        top_n = st.slider("Jobs to show", 1, len(jobs), 5)
        for r in score_candidate_for_jobs(cand, jobs, emb, weights)[:top_n]:
            with st.expander(f"{r['score']}%  {r['title']} @ {r['company']} ({r['location']})"):
                st.progress(min(int(r["score"]), 100))
                st.write(f"Semantic {r['semantic']}% · Skills {r['skill_coverage']}% · Experience {r['experience_fit']}%")
                st.success("Matched: " + (", ".join(r["matched_skills"]) or "none"))
                st.warning("Missing: " + (", ".join(r["missing_skills"]) or "none"))

with tab2:
    title = st.selectbox("Job opening", jobs["title"] + " @ " + jobs["company"])
    job_row = jobs.iloc[(jobs["title"] + " @ " + jobs["company"]).tolist().index(title)]
    files = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="r")
    if files:
        cands = {f.name: parse_resume(extract_text(f.read(), f.name)) for f in files}
        ranked = rank_candidates_for_job(job_row, cands, emb, weights)
        df = pd.DataFrame(ranked)[["candidate", "score", "semantic", "skill_coverage",
                                   "experience_fit", "matched_skills", "missing_skills"]]
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "ranking.csv")
