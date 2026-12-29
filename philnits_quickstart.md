# Run PhilNITS Review Studio

Put `app.py` and `philnits-review-studio.html` in the same folder.

## Terminal 1 — Backend (FastAPI + SQLite + JSONL)
```bash
pip install fastapi uvicorn pydantic numpy scikit-learn
uvicorn app:app --reload --port 8000
```

## Terminal 2 — Frontend (HTTP server)
```bash
python -m http.server 5500
```
Open `http://127.0.0.1:5500/philnits-review-studio.html`. The header badge should read **API Online**.