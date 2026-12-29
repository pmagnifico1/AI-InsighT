# PhilNITS Review Studio

A simple study app for practicing PhilNITS-style questions. It includes a dashboard, timed diagnostics, a lesson reviewer, quizzes, and JSONL question imports.

## What you need

- Windows
- Python 3.10 or newer (Python 3.12 is recommended)
- An internet connection
- A modern web browser such as Edge or Chrome

The app uses Tailwind CSS from a CDN in the browser, so keep internet access enabled while loading the HTML interface.

## Download and open the project

1. Download or copy this project folder onto your computer.
2. Open PowerShell.
3. Change to the project folder:

```powershell
cd "C:\Users\<your-user-name>\Downloads\AI"
```

Replace the path with the location of the folder on your computer.

## Install Python dependencies

First, verify that Python is available:

```powershell
python --version
```

If Python is installed but `pip` is unavailable, prepare it:

```powershell
python -m ensurepip --upgrade
python -m pip install --upgrade pip
```

Install every required Python package from the project's requirements file:

```powershell
python -m pip install -r requirements.txt
```

The requirements include:

- `fastapi` — backend web framework
- `uvicorn` — local web server for the backend
- `pydantic` — validates question and API data
- `numpy` — numerical support used by the application
- `scikit-learn` — topic classification support

To verify that the packages are installed:

```powershell
python -m pip show fastapi uvicorn pydantic numpy scikit-learn
```

## Start the app

Open two PowerShell terminals and use the project folder in both terminals.

**Terminal 1 — start the backend**

```powershell
python -m uvicorn app:app --reload --port 8000
```

Keep this terminal running. It normally shows:

```text
Uvicorn running on http://127.0.0.1:8000
```

**Terminal 2 — start the website**

```powershell
python -m http.server 5500 --bind 127.0.0.1
```

Keep this terminal running as well.

## Open the app

Visit:

<http://127.0.0.1:5500/philnits_review_studio.html>

The header should show **API Online**. If the backend is not running, the app switches to **Local Mode**.

## Check the backend

Run this in a third PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

A working backend should return a status of `ok` and show the number of active questions.

## Troubleshooting

### Python package installation fails

Try:

```powershell
python -m pip install --upgrade pip
python -m pip install --user -r requirements.txt
```

### Port 8000 or 5500 is already in use

Close the earlier terminal running the app, or run a new process in a different terminal. Do not start two copies of the backend on port `8000` or two copies of the frontend on port `5500`.

### The page says API Offline or Local Mode

Confirm that Terminal 1 is running and that:

<http://127.0.0.1:8000/health>

is reachable.

## Main pages

- **Dashboard** — see readiness and priority topics
- **Diagnostic** — run pre-tests or post-tests
- **Reviewer** — review lesson summaries and formulas
- **Quiz** — practice weak topics, random questions, or timed mocks
- **Import / ETL** — validate and import JSONL questions

## Project files

- `philnits_review_studio.html` — browser interface
- `philnits_fastapi_backend.py` — original backend source
- `app.py` — backend entrypoint used by Uvicorn
- `requirements.txt` — complete Python dependency list
- `philnits_quickstart.md` — short setup notes
- `data/philnits_studio.db` — SQLite database
- `data/questions.jsonl` — exported questions

## Stop the app

Press `Ctrl+C` in both running terminal windows.
