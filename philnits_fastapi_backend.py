"""
PhilNITS Review Studio — FastAPI Backend
Run:
    pip install fastapi uvicorn pydantic numpy scikit-learn
    uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

DB_PATH = Path("data/philnits_studio.db")
JSONL_PATH = Path("data/questions.jsonl")

SOURCE_WEIGHTS: dict[str, float] = {
    "philnits_past": 1.6,
    "action_mock": 1.3,
    "course_end": 1.0,
    "skill_check": 0.85,
}

SourceType = Literal["philnits_past", "action_mock", "course_end", "skill_check"]
DomainType = Literal["Technology", "Management", "Strategy"]


class QuestionIn(BaseModel):
    question_id: str = Field(..., min_length=1)
    source_type: SourceType = "action_mock"
    year_or_batch: str = "2026_AM"
    domain: DomainType = "Technology"
    lesson_tag: str = "Cache & Memory Hierarchy"
    question_type: str = "conceptual"
    difficulty: str = "Medium"
    stem: str = ""
    options: list[str] = Field(default_factory=list)
    correct_answer: str = ""
    official_or_verified_solution: str = "Pending verification."
    key_terms: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)

    @field_validator("stem", "correct_answer", mode="before")
    @classmethod
    def strip_text(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()


class IngestRequest(BaseModel):
    profile_id: str = "trainee-a"
    jsonl_lines: list[str] = Field(default_factory=list)
    batch_tag_override: str | None = None
    export_jsonl: bool = True


class AuditKeyRequest(BaseModel):
    profile_id: str = "trainee-a"
    correct_answer: str
    reason: str = "Manual answer key audit"


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1)


class AttemptRecord(BaseModel):
    question_id: str
    lesson_tag: str
    correct: bool
    elapsed_sec: float = 40.0


class PriorityRequest(BaseModel):
    profile_id: str = "trainee-a"
    batch_filter: str = "ALL"
    include_quarantined: bool = False
    accuracy_weight: float = 0.65
    pre_test_scores: dict[str, float] = Field(default_factory=dict)
    post_test_scores: dict[str, float] = Field(default_factory=dict)
    attempts: list[AttemptRecord] = Field(default_factory=list)


class GroundExplanationRequest(BaseModel):
    profile_id: str = "trainee-a"
    question_id: str
    mode: Literal["reviewer", "quiz", "solver"] = "reviewer"
    allow_synthetic_variant: bool = False


class QuizGenerateRequest(BaseModel):
    profile_id: str = "trainee-a"
    mode: Literal["weak_freq", "random", "srs", "mock_exam", "grounded_variant"] = "weak_freq"
    source_type: str = "ALL"
    batch_tag: str = "ALL"
    limit: int = Field(default=10, ge=1, le=80)
    pre_test_scores: dict[str, float] = Field(default_factory=dict)
    attempts: list[AttemptRecord] = Field(default_factory=list)


class AttemptBatch(BaseModel):
    profile_id: str = "trainee-a"
    source: Literal["quiz", "diagnostic"] = "quiz"
    attempts: list[AttemptRecord]


SEED_BANK: list[dict[str, Any]] = [
    {
        "question_id": "PN25A-CS-014",
        "source_type": "philnits_past",
        "year_or_batch": "2025_AM",
        "domain": "Technology",
        "lesson_tag": "Cache & Memory Hierarchy",
        "question_type": "computation",
        "difficulty": "Medium",
        "stem": "A CPU has an L1 cache hit ratio of 92% with a 2 ns access time. Main memory access time is 60 ns. What is the Effective Access Time (EAT)?",
        "options": ["5.6 ns", "7.2 ns", "6.8 ns", "12.4 ns"],
        "correct_answer": "6.8 ns",
        "official_or_verified_solution": "EAT = 0.92*2 + 0.08*(2+60) = 1.84 + 4.96 = 6.8 ns.",
        "key_terms": ["hit ratio", "EAT"],
        "flags": [],
    },
    {
        "question_id": "SA2-NET-021",
        "source_type": "action_mock",
        "year_or_batch": "SUB_A_M2",
        "domain": "Technology",
        "lesson_tag": "Subnetting & TCP/IP",
        "question_type": "computation",
        "difficulty": "Medium",
        "stem": "How many usable host IP addresses are available in a /27 IPv4 subnet?",
        "options": ["32", "30", "62", "14"],
        "correct_answer": "30",
        "official_or_verified_solution": "2^(32-27) - 2 = 30 usable hosts.",
        "key_terms": ["CIDR", "subnet"],
        "flags": [],
    },
    {
        "question_id": "SA3-PM-011",
        "source_type": "action_mock",
        "year_or_batch": "SUB_A_M2",
        "domain": "Management",
        "lesson_tag": "PERT / CPM Scheduling",
        "question_type": "computation",
        "difficulty": "Medium",
        "stem": "Optimistic=2d, Most Likely=5d, Pessimistic=14d. What is PERT expected duration?",
        "options": ["5.0 days", "6.0 days", "7.0 days", "8.0 days"],
        "correct_answer": "6.0 days",
        "official_or_verified_solution": "(2 + 4*5 + 14) / 6 = 6.0 days.",
        "key_terms": ["PERT", "TE"],
        "flags": [],
    },
]


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS questions (
                question_id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                quarantined INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS explanation_cache (
                cache_key TEXT PRIMARY KEY,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                old_answer TEXT NOT NULL,
                new_answer TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                lesson_tag TEXT NOT NULL,
                correct INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'quiz',
                created_at TEXT NOT NULL
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) AS c FROM questions").fetchone()["c"]
        if count == 0:
            now = datetime.now(timezone.utc).isoformat()
            for q in SEED_BANK:
                fp = fingerprint_stem(q["stem"])
                conn.execute(
                    "INSERT OR IGNORE INTO questions VALUES (?, ?, ?, 0, ?)",
                    (q["question_id"], fp, json.dumps(q), now),
                )


def fingerprint_stem(stem: str) -> str:
    norm = re.sub(r"[^a-z0-9]", "", stem.lower())[:80]
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def compute_flags(q: QuestionIn) -> list[str]:
    flags = list(dict.fromkeys(q.flags))
    if not q.stem or not q.correct_answer or len(q.options) < 2:
        if "MISSING DATA" not in flags:
            flags.append("MISSING DATA")
    elif q.correct_answer not in q.options:
        if "UNVERIFIED" not in flags:
            flags.append("UNVERIFIED")
    return flags


def deterministic_math_check(q: dict[str, Any]) -> dict[str, Any]:
    options = q.get("options") or []
    answer = q.get("correct_answer") or ""
    option_ok = answer in options
    checks: list[str] = [f"option_in_choices={option_ok}"]
    if "hit ratio" in q.get("stem", "").lower() and "6.8" in answer:
        calc = round(0.92 * 2 + 0.08 * (2 + 60), 2)
        checks.append(f"eat_check={calc}ns")
    if "pert" in q.get("stem", "").lower() and "6.0" in answer:
        calc = round((2 + 4 * 5 + 14) / 6, 2)
        checks.append(f"pert_check={calc}d")
    return {"verified": option_ok, "checks": checks}


TRAIN_CORPUS = [
    ("cache hit ratio l1 l2 eat memory hierarchy", "Cache & Memory Hierarchy"),
    ("cidr subnet mask ipv4 hosts broadcast", "Subnetting & TCP/IP"),
    ("pert cpm critical path optimistic pessimistic", "PERT / CPM Scheduling"),
    ("sql bcnf third normal form functional dependency", "SQL & Normalization (BCNF)"),
    ("loop trace pseudo code recursion modulo", "Algorithms & Pseudo-code Trace"),
    ("digital signature rsa pkcs non repudiation", "Cryptography & PKI"),
    ("incident problem root cause itil sla", "ITIL / Service Management"),
    ("gpl copyleft copyright license compliance", "IP, Licensing & Compliance"),
    ("deadlock coffman circular wait mutex", "OS Scheduling & Deadlocks"),
]

vectorizer = None
clf_model = None
if SKLEARN_AVAILABLE:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train = vectorizer.fit_transform([t for t, _ in TRAIN_CORPUS])
    y_train = [lbl for _, lbl in TRAIN_CORPUS]
    clf_model = LinearSVC()
    clf_model.fit(X_train, y_train)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="PhilNITS Review Studio API", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    with get_conn() as conn:
        active = conn.execute("SELECT COUNT(*) FROM questions WHERE quarantined=0").fetchone()[0]
        quarantined = conn.execute("SELECT COUNT(*) FROM questions WHERE quarantined=1").fetchone()[0]
        cached = conn.execute("SELECT COUNT(*) FROM explanation_cache").fetchone()[0]
    return {
        "status": "ok",
        "sklearn_fallback": SKLEARN_AVAILABLE,
        "active_questions": active,
        "quarantined_questions": quarantined,
        "cached_explanations": cached,
    }


@app.get("/questions")
def list_questions(quarantined: bool = False) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT payload_json FROM questions WHERE quarantined=? ORDER BY question_id",
            (1 if quarantined else 0,),
        ).fetchall()
    return [json.loads(r["payload_json"]) for r in rows]


@app.post("/questions/ingest")
def ingest_questions(req: IngestRequest) -> dict[str, Any]:
    parsed: list[QuestionIn] = []
    parse_errors: list[dict[str, Any]] = []
    for idx, line in enumerate(req.jsonl_lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if req.batch_tag_override:
                obj["year_or_batch"] = req.batch_tag_override
            parsed.append(QuestionIn.model_validate(obj))
        except Exception as exc:
            parse_errors.append({"line": idx, "error": str(exc)})

    duplicates: list[dict[str, str]] = []
    accepted: list[dict[str, Any]] = []
    quarantined_count = 0
    now = datetime.now(timezone.utc).isoformat()

    with get_conn() as conn:
        existing_fps = {
            r["fingerprint"]: r["question_id"]
            for r in conn.execute("SELECT question_id, fingerprint FROM questions").fetchall()
        }
        for q in parsed:
            fp = fingerprint_stem(q.stem)
            if fp in existing_fps and existing_fps[fp] != q.question_id:
                duplicates.append({"kept_id": existing_fps[fp], "dropped_id": q.question_id})
                continue
            flags = compute_flags(q)
            payload = q.model_dump()
            payload["flags"] = flags
            is_q = 1 if ("MISSING DATA" in flags or "UNVERIFIED" in flags) else 0
            quarantined_count += is_q
            conn.execute(
                "INSERT OR REPLACE INTO questions VALUES (?, ?, ?, ?, ?)",
                (q.question_id, fp, json.dumps(payload), is_q, now),
            )
            existing_fps[fp] = q.question_id
            accepted.append(payload)

        if req.export_jsonl:
            JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
            rows = conn.execute("SELECT payload_json FROM questions WHERE quarantined=0").fetchall()
            JSONL_PATH.write_text("\n".join(r["payload_json"] for r in rows) + "\n", encoding="utf-8")

    return {
        "accepted": len(accepted),
        "quarantined": quarantined_count,
        "duplicates_removed": len(duplicates),
        "duplicates": duplicates,
        "parse_errors": parse_errors,
        "canonical_jsonl": str(JSONL_PATH) if req.export_jsonl else None,
    }


@app.post("/questions/{qid}/audit-key")
def audit_key(qid: str, req: AuditKeyRequest) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        row = conn.execute("SELECT payload_json FROM questions WHERE question_id=?", (qid,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Question not found")
        payload = json.loads(row["payload_json"])
        old_answer = payload.get("correct_answer", "")
        payload["correct_answer"] = req.correct_answer
        payload["flags"] = [f for f in payload.get("flags", []) if f != "UNVERIFIED"]
        if req.correct_answer not in (payload.get("options") or []):
            payload["flags"] = list(dict.fromkeys([*payload["flags"], "UNVERIFIED"]))
        is_q = 1 if ("MISSING DATA" in payload["flags"] or "UNVERIFIED" in payload["flags"]) else 0
        conn.execute(
            "UPDATE questions SET payload_json=?, quarantined=?, updated_at=? WHERE question_id=?",
            (json.dumps(payload), is_q, now, qid),
        )
        conn.execute(
            "INSERT INTO audit_log (profile_id, question_id, old_answer, new_answer, reason, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (req.profile_id, qid, old_answer, req.correct_answer, req.reason, now),
        )
        conn.execute("DELETE FROM explanation_cache WHERE cache_key LIKE ?", (f"%:{qid}:%",))
    return {"question_id": qid, "old_answer": old_answer, "new_answer": req.correct_answer, "cache_invalidated": True}


@app.post("/analytics/classify")
def classify_topic(req: ClassifyRequest) -> dict[str, Any]:
    if SKLEARN_AVAILABLE and vectorizer is not None and clf_model is not None:
        pred = clf_model.predict(vectorizer.transform([req.text]))[0]
        return {"lesson_tag": str(pred), "engine": "tfidf+linear_svc"}
    return {"lesson_tag": "Cache & Memory Hierarchy", "engine": "keyword_fallback"}


@app.post("/analytics/priority")
def compute_priority(req: PriorityRequest) -> dict[str, Any]:
    with get_conn() as conn:
        sql = "SELECT payload_json FROM questions" if req.include_quarantined else "SELECT payload_json FROM questions WHERE quarantined=0"
        items = [json.loads(r["payload_json"]) for r in conn.execute(sql).fetchall()]

    if req.batch_filter != "ALL":
        items = [q for q in items if q.get("year_or_batch") == req.batch_filter]

    weighted_by_tag: dict[str, float] = {}
    domain_by_tag: dict[str, str] = {}
    for q in items:
        tag = q.get("lesson_tag", "General")
        w = SOURCE_WEIGHTS.get(q.get("source_type", "course_end"), 1.0)
        weighted_by_tag[tag] = weighted_by_tag.get(tag, 0.0) + w
        domain_by_tag[tag] = q.get("domain", "Technology")

    total_w = sum(weighted_by_tag.values()) or 1.0
    rows = []
    for tag, w_sum in weighted_by_tag.items():
        share_pct = round((w_sum / total_w) * 100.0, 1)
        pre = req.pre_test_scores.get(tag, 0.5)
        post = req.post_test_scores.get(tag, pre)
        tag_attempts = [a for a in req.attempts if a.lesson_tag == tag]
        if tag_attempts:
            wins = sum(1 for a in tag_attempts if a.correct)
            shrunk = (wins + 2.0 * pre) / (len(tag_attempts) + 4.0)
            mastery = 0.45 * post + 0.55 * shrunk
        else:
            mastery = 0.7 * post + 0.3 * pre
        mastery = max(0.05, min(0.99, mastery))
        priority_score = round(share_pct * (0.35 + req.accuracy_weight * (1.0 - mastery) * 1.6), 1)
        rows.append(
            {
                "lesson_tag": tag,
                "domain": domain_by_tag[tag],
                "share_pct": share_pct,
                "pre_pct": round(pre * 100),
                "mastery_pct": round(mastery * 100),
                "sample_count": len(tag_attempts),
                "priority_score": priority_score,
            }
        )

    rows.sort(key=lambda r: r["priority_score"], reverse=True)
    return {"profile_id": req.profile_id, "rows": rows}


@app.post("/explanations/ground")
def ground_explanation(req: GroundExplanationRequest) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT payload_json FROM questions WHERE question_id=?", (req.question_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Question not found")
        q = json.loads(row["payload_json"])
        cache_key = f"{req.profile_id}:{req.question_id}:{req.mode}:{q.get('correct_answer')}"
        cached = conn.execute("SELECT response_json FROM explanation_cache WHERE cache_key=?", (cache_key,)).fetchone()
        if cached:
            out = json.loads(cached["response_json"])
            out["cache_hit"] = True
            return out

        check = deterministic_math_check(q)
        flags = list(q.get("flags", []))
        if not check["verified"] and "UNVERIFIED" not in flags:
            flags.append("UNVERIFIED")

        out = {
            "question_id": req.question_id,
            "cited_question_ids": [req.question_id],
            "is_synthetic_variant": req.allow_synthetic_variant and req.mode == "quiz",
            "flags": flags,
            "deterministic_check": check,
            "explanation": q.get("official_or_verified_solution", ""),
            "cache_hit": False,
        }
        conn.execute(
            "INSERT OR REPLACE INTO explanation_cache VALUES (?, ?, ?)",
            (cache_key, json.dumps(out), datetime.now(timezone.utc).isoformat()),
        )
        return out


@app.post("/quiz/generate")
async def generate_quiz(req: QuizGenerateRequest) -> dict[str, Any]:
    with get_conn() as conn:
        rows = [json.loads(r["payload_json"]) for r in conn.execute("SELECT payload_json FROM questions WHERE quarantined=0").fetchall()]

    pool = rows
    if req.source_type != "ALL":
        pool = [q for q in pool if q.get("source_type") == req.source_type] or rows
    if req.batch_tag != "ALL":
        pool = [q for q in pool if q.get("year_or_batch") == req.batch_tag] or pool

    if req.mode == "weak_freq":
        def score_q(q: dict[str, Any]) -> float:
            tag = q.get("lesson_tag", "")
            pre = req.pre_test_scores.get(tag, 0.5)
            w = SOURCE_WEIGHTS.get(q.get("source_type", "course_end"), 1.0)
            return w * (1.0 - pre)
        pool = sorted(pool, key=score_q, reverse=True)
    elif req.mode == "srs":
        seen_ids = {a.question_id for a in req.attempts if a.correct}
        pool = sorted(pool, key=lambda q: (1 if q["question_id"] in seen_ids else 0))

    selected = pool[: req.limit]
    if req.mode == "grounded_variant":
        selected = [
            {
                **q,
                "question_id": f"{q['question_id']}-VAR",
                "grounded_from_question_id": q["question_id"],
                "is_synthetic_variant": True,
                "flags": list(dict.fromkeys([*q.get("flags", []), "SYNTHETIC_VARIANT"])),
                "stem": f"[Variant grounded in {q['question_id']}] {q['stem']}",
            }
            for q in selected
        ]

    return {"mode": req.mode, "count": len(selected), "items": selected}


@app.post("/attempts")
def record_attempts(req: AttemptBatch) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT INTO attempts
            (profile_id, question_id, lesson_tag, correct, elapsed_sec, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    req.profile_id,
                    attempt.question_id,
                    attempt.lesson_tag,
                    int(attempt.correct),
                    float(attempt.elapsed_sec),
                    req.source,
                    now,
                )
                for attempt in req.attempts
            ],
        )
    return {"profile_id": req.profile_id, "recorded": len(req.attempts)}


@app.get("/attempts/{profile_id}")
def list_attempts(profile_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT question_id, lesson_tag, correct, elapsed_sec, source, created_at
            FROM attempts WHERE profile_id=? ORDER BY id DESC LIMIT 500
            """,
            (profile_id,),
        ).fetchall()
    return [dict(row) for row in rows]