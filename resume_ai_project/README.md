# AI Resume Screening & Job Recommendation System

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Try `data/sample_resume.txt`. Run tests: `pytest -s tests`

## How it works
1. **Parse**: PDF/DOCX/TXT -> text -> skills (taxonomy + aliases), experience, education, contact.
2. **Anonymize**: emails, phones, links removed before scoring.
3. **Score** = 0.40 semantic + 0.45 skill coverage + 0.15 experience fit (adjustable in sidebar).
   Semantic uses Sentence-BERT if installed, otherwise TF-IDF.
4. **Recommend**: candidates get ranked jobs; recruiters get ranked resumes per job.
5. **Explain**: every score shows matched and missing skills.

## Extend
- Add skills in `resume_ai/skills.py` (or load ESCO / O*NET).
- Replace `jobs.csv` with a database; add pgvector/FAISS for large job sets.
- Train a learning-to-rank model once you have hiring outcome data.
- Audit for bias across groups before real use; keep a human in the loop.

## NLP layer (`resume_ai/nlp.py`)
- Section segmentation (skills / experience / education / summary)
- Name and organisation extraction: spaCy NER if installed, rule-based fallback otherwise
- Job-title extraction
- Experience computed from date ranges ("Jan 2022 - Present"), overlaps merged
- Evidence-based skills: used in experience = full credit, only listed = 70%
Enable NER: `pip install spacy && python -m spacy download en_core_web_sm`
