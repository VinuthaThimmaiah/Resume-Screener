# main.py
from fastapi import FastAPI, UploadFile, File, Form
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import joblib
from parser import extract_text
import re

# ---- Load model & vectorizer once at startup ----
model      = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = FastAPI(title="AI Resume Screener")

# ---- 1. Health check ----
@app.get("/")
def root():
    return {"message": "Resume Screener API is running"}

# ---- 2. Predict job category from resume PDF ----
@app.post("/predict-category")
async def predict_category(file: UploadFile = File(...)):
    content  = await file.read()
    text     = extract_text(content)
    vec      = vectorizer.transform([text])
    category = model.predict(vec)[0]
    proba    = model.predict_proba(vec).max()
    return {
        "predicted_category": category,
        "confidence": round(float(proba) * 100, 2)
    }

# ---- 3. Match resume against a job description ----
@app.post("/match-score")
async def match_score(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):
    content     = await file.read()
    resume_text = extract_text(content)

    # cosine similarity between resume and JD
    vecs  = vectorizer.transform([resume_text, job_description])
    score = cosine_similarity(vecs[0], vecs[1])[0][0]
    score = round(float(score) * 100, 2)

    if score >= 40:
        label = "Strong Match"
    elif score >= 20:
        label = "Moderate Match"
    else:
        label = "Weak Match"

    # skill gap — keywords in JD missing from resume
    jd_words     = set(job_description.lower().split())
    resume_words = set(resume_text.split())
    missing      = list(jd_words - resume_words)[:8]
    return {
        "match_score_percent": score,
        "label": label,
        "missing_keywords": missing
    }
