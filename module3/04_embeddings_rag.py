# Step 3.4: Semantic Search (Embeddings + Cosine Similarity + RAG)
#
# Key concepts:
# - Embeddings turn text into a fixed-length vector of floats that captures its
#   meaning (e.g., 768 floats with `nomic-embed-text`, ~274 MB on pop-os).
#   Similar ideas end up pointing in similar directions—even with zero shared words.
# - Cosine similarity measures the angle between two vectors:
#       cos(a, b) = dot(a, b) / (|a| * |b|)
#   Closer to 1.0 = more similar meaning. 
#   For personal memory (<10k notes), plain Python + SQLite is fast enough—no heavy vector database required.
# - RAG (Retrieval-Augmented Generation):
#   1) Embed the user's query.
#   2) Retrieve the top-K most similar notes from SQLite.
#   3) Pass those notes back to the LLM to ground its answer in your real data.
# - One-time setup on pop-os before running:
#       ollama pull nomic-embed-text

import json
import math
import os
from pathlib import Path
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
DB_PATH = Path(__file__).with_name("notes_vec.db")

# Exact same 6 notes as Step 3.3 (FTS5) so you can compare keyword vs. semantic recall!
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


# --- 1. Embedding & Cosine Similarity Helpers ---
def embed_text(text: str) -> list[float]:
    """Convert text into a meaning vector using Ollama's embeddings endpoint."""
    try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=text)
        return resp.data[0].embedding
    except NotFoundError:
        print(
            f"\n[Error] Embedding model '{EMBED_MODEL}' is not installed on your Ollama server.\n"
            f"Run this once on pop-os:\n\n    ollama pull {EMBED_MODEL}\n"
        )
        sys.exit(1)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Measure how closely two vectors point in the same direction (-1.0 to 1.0)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# --- 2. SQLite Vector Store ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes_vec (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM notes_vec").fetchone()[0]
        if count == 0:
            print(f"Embedding {len(SEED_NOTES)} notes with '{EMBED_MODEL}' (one-time)...")
            for title, content, tags in SEED_NOTES:
                vec = embed_text(f"{title}. {content} Tags: {tags}")
                conn.execute(
                    "INSERT INTO notes_vec (title, content, embedding_json) VALUES (?, ?, ?)",
                    (title, content, json.dumps(vec)),
                )


def rank_notes_by_meaning(query: str) -> list[dict]:
    query_vec = embed_text(query)
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT title, content, embedding_json FROM notes_vec").fetchall()

    scored = []
    for title, content, emb_json in rows:
        score = cosine_similarity(query_vec, json.loads(emb_json))
        scored.append({"title": title, "content": content, "similarity": round(score, 3)})

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored


# --- 3. Pydantic Tool Schema & RAG Handler ---
class SemanticSearchArgs(BaseModel):
    query: str = Field(min_length=2, description="Natural-language phrase describing what to recall")
    limit: int = Field(default=3, ge=1, le=5, description="Max notes to return")


def semantic_search_notes(args: SemanticSearchArgs) -> str:
    matches = rank_notes_by_meaning(args.query)[: args.limit]
    return json.dumps(matches)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "semantic_search_notes",
            "description": (
                "Search the user's saved personal notes by meaning (semantic similarity). "
                "Finds relevant notes even when the exact wording does not match."
            ),
            "parameters": SemanticSearchArgs.model_json_schema(),
        },
    }
]


# --- 4. RAG Agent Loop ---
def ask_jarvis(prompt: str, max_steps: int = 4) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are Jarvis, a concise voice companion. "
                "Use semantic_search_notes to check the user's personal notes before answering. "
                "Base your answer strictly on the returned notes and reply in 1-2 short spoken sentences."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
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
                args = SemanticSearchArgs.model_validate(json.loads(tc.function.arguments or "{}"))
                result = semantic_search_notes(args)
            except (json.JSONDecodeError, ValidationError) as exc:
                result = json.dumps({"error": str(exc)})
            print(f"  [Step {step}] <- {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Reached max steps."


if __name__ == "__main__":
    init_db()

    # Demo A: Peek inside an embedding vector and inspect cosine similarity against ALL 6 notes
    sample_query = "dairy-free beverage"
    sample_vec = embed_text(sample_query)
    print(f"\n=== DEMO A: Inside Embeddings ('{sample_query}') ===")
    print(f"  Vector dimensions: {len(sample_vec)}")
    print(f"  First 5 floats:    {[round(v, 4) for v in sample_vec[:5]]}")
    print("\n  Cosine similarity against every note (sorted best -> worst):")
    for item in rank_notes_by_meaning(sample_query):
        print(f"    {item['similarity']:.3f}  |  {item['title']}")

    # Demo B: Full RAG loop on 3 zero-keyword-overlap queries (where FTS5 struggled!)
    print("\n=== DEMO B: RAG with Zero Shared Keywords ===")
    prompts = [
        "Where did I get that dairy-free beverage?",
        "Where should we eat for my friend who doesn't eat meat?",
        "When is my tooth checkup?",
    ]
    for p in prompts:
        print(f"\nYou: {p}")
        print("Jarvis:", ask_jarvis(p))
