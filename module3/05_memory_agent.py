# Step 3.5: Unified 3-Tier Jarvis Memory Agent (Profile + Compaction + Hybrid RAG)
#
# Key concepts:
# - Combines all three memory tiers into one SQLite database (`jarvis_memory.db`):
#   1) Profile memory (`user_facts`): always loaded into the `system` prompt.
#   2) Working memory (`rolling_summary` + recent turns): compacts old turns so
#      long sessions never overflow `num_ctx`.
#   3) Knowledge memory (`notes` + `notes_fts` + embeddings): searches saved notes
#      using Hybrid Search — fusing FTS5 keyword ranks and cosine-similarity ranks
#      via Reciprocal Rank Fusion: `rrf_score += 1 / (60 + rank)`.
# - Interactive CLI includes `/memory` so you can inspect all 3 tiers live.

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from dotenv import load_dotenv
from openai import NotFoundError, OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
CHAT_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DB_PATH = Path(__file__).with_name("jarvis_memory.db")

KEEP_RECENT = 4       # Keep last 2 user+assistant turns verbatim
COMPACT_TRIGGER = 8   # Compact whenever raw history hits 8+ messages (4 turns)


# --- 1. Embedding & Math Helpers ---
def embed_text(text: str) -> list[float]:
    try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=text)
        return resp.data[0].embedding
    except NotFoundError:
        print(f"\n[Error] Run `ollama pull {EMBED_MODEL}` on pop-os first.\n")
        sys.exit(1)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def to_fts_query(raw_query: str) -> str:
    stop = {"the", "a", "an", "is", "are", "was", "to", "of", "in", "on", "for", "my", "i", "did"}
    tokens = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", raw_query)]
    filtered = [w for w in tokens if w not in stop and len(w) > 1]
    return " OR ".join(filtered or tokens)


# --- 2. Unified SQLite Storage (Facts + Notes + FTS5 + Embeddings) ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_facts (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                title, content, tags,
                tokenize='porter unicode61'
            )
            """
        )


def load_all_facts() -> dict[str, str]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT key, value FROM user_facts ORDER BY key").fetchall()
    return {k: v for k, v in rows}


def count_notes() -> int:
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]


# --- 3. Pydantic Tool Schemas & Handlers ---
class RememberFactArgs(BaseModel):
    key: str = Field(min_length=2, description="Short snake_case key, e.g. user_name, home_city")
    value: str = Field(min_length=1, description="Fact value to remember")


class ForgetFactArgs(BaseModel):
    key: str = Field(min_length=2, description="Exact key of the saved fact to delete")


class SaveNoteArgs(BaseModel):
    title: str = Field(min_length=2, description="Short 2-5 word note title")
    content: str = Field(min_length=2, description="Full note text")
    tags: str = Field(default="", description="Optional space-separated keywords")


class RecallNotesArgs(BaseModel):
    query: str = Field(min_length=2, description="Keywords or natural description of what to recall")
    limit: int = Field(default=3, ge=1, le=5)


def remember_fact(args: RememberFactArgs) -> str:
    key = args.key.strip().lower().replace(" ", "_")
    now = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO user_facts (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, args.value.strip(), now),
        )
    return json.dumps({"status": "remembered", "key": key, "value": args.value.strip()})


def forget_fact(args: ForgetFactArgs) -> str:
    key = args.key.strip().lower().replace(" ", "_")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("DELETE FROM user_facts WHERE key = ?", (key,))
    if cur.rowcount == 0:
        return json.dumps({"error": f"No fact '{key}'. Existing: {list(load_all_facts().keys())}"})
    return json.dumps({"status": "forgotten", "key": key})


def save_note(args: SaveNoteArgs) -> str:
    now = datetime.now().isoformat(timespec="seconds")
    vec = embed_text(f"{args.title}. {args.content} {args.tags}")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO notes (title, content, tags, embedding_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (args.title.strip(), args.content.strip(), args.tags.strip(), json.dumps(vec), now),
        )
        note_id = cur.lastrowid
        # Keep FTS5 rowid aligned 1-to-1 with notes.id
        conn.execute(
            "INSERT INTO notes_fts (rowid, title, content, tags) VALUES (?, ?, ?, ?)",
            (note_id, args.title.strip(), args.content.strip(), args.tags.strip()),
        )
    return json.dumps({"status": "saved", "id": note_id, "title": args.title.strip()})


def recall_notes(args: RecallNotesArgs) -> str:
    """Hybrid Search: fuse FTS5 keyword ranks + vector semantic ranks via RRF."""
    rrf_scores: dict[int, float] = {}
    notes_by_id: dict[int, dict] = {}

    with sqlite3.connect(DB_PATH) as conn:
        # 1) Keyword ranking (FTS5 BM25)
        fts_q = to_fts_query(args.query)
        if fts_q:
            fts_rows = conn.execute(
                "SELECT rowid FROM notes_fts WHERE notes_fts MATCH ? ORDER BY bm25(notes_fts) LIMIT 10",
                (fts_q,),
            ).fetchall()
            for rank, (nid,) in enumerate(fts_rows, start=1):
                rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (60 + rank)

        # 2) Semantic ranking (Embeddings + Cosine Similarity)
        all_rows = conn.execute("SELECT id, title, content, tags, embedding_json FROM notes").fetchall()

    if not all_rows:
        return json.dumps([])

    q_vec = embed_text(args.query)
    vec_ranked = []
    for nid, title, content, tags, emb_json in all_rows:
        notes_by_id[nid] = {"id": nid, "title": title, "content": content, "tags": tags}
        sim = cosine_similarity(q_vec, json.loads(emb_json))
        if sim >= 0.30:  # Ignore unrelated low-similarity noise
            vec_ranked.append((nid, sim))

    vec_ranked.sort(key=lambda pair: pair[1], reverse=True)
    for rank, (nid, _) in enumerate(vec_ranked[:10], start=1):
        rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (60 + rank)

    top_ids = sorted(rrf_scores, key=lambda nid: rrf_scores[nid], reverse=True)[: args.limit]
    results = [{**notes_by_id[nid], "hybrid_score": round(rrf_scores[nid], 4)} for nid in top_ids]
    return json.dumps(results)


TOOL_SPECS = {
    "remember_fact": (RememberFactArgs, remember_fact, "Save or update a durable personal fact about the user."),
    "forget_fact": (ForgetFactArgs, forget_fact, "Delete a saved personal fact by key."),
    "save_note": (SaveNoteArgs, save_note, "Save a detailed note, idea, or log entry for later recall."),
    "recall_notes": (RecallNotesArgs, recall_notes, "Search saved notes using hybrid keyword + meaning recall."),
}

TOOLS = [
    {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": cls.model_json_schema()},
    }
    for name, (cls, _, desc) in TOOL_SPECS.items()
]


def safe_execute_tool(fn_name: str, raw_args: str) -> str:
    if fn_name not in TOOL_SPECS:
        return json.dumps({"error": f"Unknown tool '{fn_name}'."})
    try:
        parsed = json.loads(raw_args or "{}")
        cls, handler, _ = TOOL_SPECS[fn_name]
        return handler(cls.model_validate(parsed))
    except (json.JSONDecodeError, ValidationError) as exc:
        return json.dumps({"error": f"Invalid arguments: {exc}"})
    except Exception as exc:
        return json.dumps({"error": f"Tool failed: {exc}"})


# --- 4. System Prompt Builder & Compaction ---
def build_system_prompt(rolling_summary: str) -> str:
    parts = [
        "You are Jarvis, a concise voice-first personal AI companion. Reply in 1-2 short spoken sentences.",
        "Use remember_fact for durable personal profile details; use save_note for specific notes/logs; "
        "use recall_notes before answering questions about past notes. Never invent facts.",
    ]
    facts = load_all_facts()
    if facts:
        parts.append("Known user profile facts:\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items()))
    if rolling_summary:
        parts.append("Summary of earlier conversation:\n" + rolling_summary)
    return "\n\n".join(parts)


def compact_history(existing_summary: str, old_messages: list[dict]) -> str:
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old_messages)
    prompt = (
        "Update this conversation summary in <= 5 short bullets. "
        "Preserve names, numbers, decisions, and tasks.\n\n"
        f"Existing summary:\n{existing_summary or '(none)'}\n\n"
        f"New dialogue:\n{transcript}"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        reasoning_effort="none",
        max_tokens=180,
    )
    return resp.choices[0].message.content.strip()


# --- 5. Interactive 3-Tier Memory Agent ---
def main() -> None:
    init_db()
    rolling_summary = ""
    raw_history: list[dict] = []

    print(f"Jarvis 3-Tier Memory Agent ready (chat={CHAT_MODEL}, embed={EMBED_MODEL})")
    print("Commands: '/memory' to inspect all 3 tiers, 'quit' to exit.\n")

    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit"}:
            break
        if user_text.lower() == "/memory":
            print(f"\n  [Tier 1 - Profile Facts]: {load_all_facts()}")
            print(f"  [Tier 2 - Rolling Summary]: {rolling_summary or '(none yet)'}")
            print(f"  [Tier 3 - Stored Notes]: {count_notes()} note(s) in {DB_PATH.name}\n")
            continue

        # Tier 2 compaction check
        if len(raw_history) >= COMPACT_TRIGGER:
            to_compact = raw_history[:-KEEP_RECENT]
            raw_history = raw_history[-KEEP_RECENT:]
            rolling_summary = compact_history(rolling_summary, to_compact)
            print("  [Compacted older turns into rolling summary]")

        messages = [
            {"role": "system", "content": build_system_prompt(rolling_summary)},
            *raw_history,
            {"role": "user", "content": user_text},
        ]

        reply = "Hit max steps."
        for step in range(1, 6):
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                tools=TOOLS,
                temperature=0.0,
                reasoning_effort="none",
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                reply = (msg.content or "").strip()
                break

            messages.append(msg)
            for tc in msg.tool_calls:
                print(f"  [Step {step}] -> {tc.function.name}({tc.function.arguments})")
                result = safe_execute_tool(tc.function.name, tc.function.arguments)
                print(f"  [Step {step}] <- {result}")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        raw_history.append({"role": "user", "content": user_text})
        raw_history.append({"role": "assistant", "content": reply})
        print(f"Jarvis: {reply}\n")


if __name__ == "__main__":
    main()