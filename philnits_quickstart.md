# PhilNITS Review Studio

A local review application for PhilNITS/IT Passport preparation. It combines a FastAPI + SQLite backend with a browser-based study interface.

## Start the application

Open the workspace folder in PowerShell.

### Terminal 1 — backend

```powershell
python -m pip install fastapi uvicorn pydantic numpy scikit-learn
python -m uvicorn app:app --reload --port 8000
```

### Terminal 2 — frontend

```powershell
python -m http.server 5500
```

Open:

`http://127.0.0.1:5500/philnits_review_studio.html`

The header badge should show **API Online**. If the backend is unavailable, the interface remains usable in **Local Mode**.

## Main features

- Dashboard with readiness, topic priority, and cache statistics
- Pre-test and post-test diagnostics with answer feedback
- Lesson reviewer with formulas, analogies, traps, and answer-key auditing
- Weak-topic, random, SRS, timed mock, and grounded-variant quizzes
- JSONL question validation, duplicate detection, quarantining, and backend synchronization
- SQLite persistence for questions, explanations, answer audits, and attempts

## API smoke check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```