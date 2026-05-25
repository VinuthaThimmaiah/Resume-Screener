 AI Resume Screener

An ML-powered REST API that classifies resumes and scores them against job descriptions.

 Tech Stack
- Python, FastAPI, Scikit-learn, pdfplumber
- Model: Logistic Regression trained on 962 labeled resumes
- Vectorization: TF-IDF (1500 features)
- Accuracy: 99.48%

Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Health check |
| POST | /predict-category | Predicts job category from resume PDF |
| POST | /match-score | Scores resume against a job description |

 Run Locally

pip install -r requirements.txt
python train.py
uvicorn main:app --reload

Open http://localhost:8000/docs to test.