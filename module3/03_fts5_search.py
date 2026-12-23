# Step 3.3: Fast Keyword Search with SQLite FTS5 (BM25 + Porter Stemming)
#
# Key concepts:
# - Once memory grows to hundreds/thousands of notes, you cannot inject them all
#   into the `system` prompt. Instead, expose a `search_notes` tool that fetches
#   only the top-K relevant notes on demand.
# - SQLite FTS5 (`USING fts5(..., tokenize='porter unicode61')`) gives you an
#   inverted index, word stemming ("batteries" -> "battery"), and BM25 ranking
#   with zero external dependencies.
# - Sanitize FTS5 queries (strip punctuation like `-` or `?` and join tokens with
#   `OR`) so user/LLM phrasing never triggers FTS5 syntax errors or overly strict AND misses.
# - Limitation: FTS5 fails on zero-word-overlap synonyms ("dairy-free beverage" vs
#   "Oat milk cortado") -> solved in Step 3.4 using vector embeddings (RAG).

import json
import os
from pathlib import Path
import re
import sqlite3
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")
DB_PATH = Path(__file__).with_name("notes_fts.db")

SEED_NOTES = [
    (
        "M5Stack Stopwatch Specs",
        "ESP32-S3R8 board with 1.75 inch round AMOLED, MEMS mic, speaker, haptics, and 450mAh battery. Use push-to-talk to save battery life.",
        "hardware esp32 wearable",
    ),
    (
        "Pop!_OS Ollama 403 Fix",
        "Set OLLAMA_HOST=0.0.0.0:11434 in systemd, deny port 11434 in UFW, and proxy privately over Tailscale Serve.",
        "server ollama tailscale",
    ),
    (
        "Favorite Coffee Order",
        "Got an iced oat milk cortado at Epoch Coffee on North Loop. Super smooth espresso.",
        "food cafe austin",
    ),
    (
        "Austin Trip Dinner",
        "Alex is vegetarian. Try Bouldin Creek Cafe or Nissi VegMex for tacos in South Austin.",
        "travel austin alex",
    ),
    (
        "Reading List",
        "Designing Data-Intensive Applications by Martin Kleppmann and Building LLM Apps from Scratch.",
        "books learning",
    ),
    (
        "Dentist Appointment",
        "Dr. Patel downtown dental clinic next Tuesday at 10:30 AM. Bring insurance card.",
        "health schedule",
    ),
]


# --- 1. SQLite FTS5 Setup ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                title,
                content,
                tags,
                tokenize='porter unicode61'
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0]
        if count == 0:
            conn.executemany(
                "INSERT INTO notes_fts (title, content, tags) VALUES (?, ?, ?)",
                SEED_NOTES,
            )


def to_fts_query(raw_query: str) -> str:
    """Turn natural text into a safe FTS5 OR-query (avoids syntax errors on '-', '?', etc.)."""
    stop_words = {"the", "a", "an", "is", "are", "was", "to", "of", "in", "on", "for", "my", "i", "did"}
    tokens = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", raw_query)]
    filtered = [w for w in tokens if w not in stop_words and len(w) > 1]
    return " OR ".join(filtered or tokens)


# --- 2. Pydantic Tool Schema & Search Handler ---
class SearchNotesArgs(BaseModel):
    query: str = Field(min_length=2, description="Keywords to search across saved notes")
    limit: int = Field(default=3, ge=1, le=5, description="Max notes to return")


def search_notes(args: SearchNotesArgs) -> str:
    fts_q = to_fts_query(args.query)
    if not fts_q:
        return json.dumps([])
    with sqlite3.connect(DB_PATH) as conn:
        # score is bm25 rank of match, lower is better
        rows = conn.execute(
            """
            SELECT title, content, tags, round(bm25(notes_fts), 2) AS score
            FROM notes_fts
            WHERE notes_fts MATCH ?
            ORDER BY bm25(notes_fts)
            LIMIT ?
            """,
            (fts_q, args.limit),
        ).fetchall()
    results = [
        {"title": r[0], "content": r[1], "tags": r[2], "bm25_score": r[3]}
        for r in rows
    ]
    return json.dumps(results)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search the user's saved personal notes using keywords.",
            "parameters": SearchNotesArgs.model_json_schema(),
        },
    }
]


# --- 3. Agent Runner ---
def ask_jarvis(prompt: str, max_steps: int = 4) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are Jarvis, a concise voice companion. "
                "Use search_notes to look up the user's personal notes before answering. "
                "If search_notes returns empty, say you couldn't find a matching note—never invent facts. "
                "Reply in 1-2 short spoken sentences."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
            reasoning_effort="none",
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or ""

        messages.append(msg)
        for tc in msg.tool_calls:
            print(f"  [Step {step}] -> {tc.function.name}({tc.function.arguments})")
            try:
                args = SearchNotesArgs.model_validate(json.loads(tc.function.arguments or "{}"))
                result = search_notes(args)
            except (json.JSONDecodeError, ValidationError) as exc:
                result = json.dumps({"error": str(exc)})
            print(f"  [Step {step}] <- {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Reached max steps."


if __name__ == "__main__":
    init_db()

    # Demo A: Stemming ("batteries" matches "battery")
    print("=== DEMO A: Stemming + BM25 Hit ===")
    print("Jarvis:", ask_jarvis("What did I note about saving batteries on the M5Stack?"), "\n")

    # Demo B: Multi-word technical recall
    print("=== DEMO B: Technical Recall ===")
    print("Jarvis:", ask_jarvis("How did I fix the Ollama 403 error on Pop!_OS?"), "\n")

    # Demo C: The Keyword Wall! (Note says "oat milk cortado at Epoch Coffee" — zero shared words!)
    print("=== DEMO C: The Keyword Search Limit (Zero Shared Words) ===")
    print("Jarvis:", ask_jarvis("Where did I get that dairy-free beverage?"))