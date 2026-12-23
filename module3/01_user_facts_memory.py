# Step 3.1: Persistent Profile Memory (SQLite User Facts + Dynamic System Prompt)
#
# Key concepts:
# - LLMs are stateless across restarts, so long-term "profile memory" works in two halves:
#   1) Write path: LLM calls `remember_fact(key, value)` / `forget_fact(key)` tools
#      backed by SQLite (`ON CONFLICT(key) DO UPDATE` = UPSERT, avoiding duplicates).
#   2) Read path: Every new session builds the `system` prompt dynamically by loading
#      all saved facts from SQLite—so Jarvis remembers you even with an empty chat history.
# - Best suited for small, high-value facts (~10-50 items); larger note collections
#   need search/RAG (Steps 3.3 and 3.4) so you don't bloat every prompt.

from datetime import datetime
import json
import os
from pathlib import Path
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
DB_PATH = Path(__file__).with_name("memory.db")


# --- 1. SQLite Profile Memory Store ---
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


def load_all_facts() -> dict[str, str]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT key, value FROM user_facts ORDER BY key").fetchall()
    return {k: v for k, v in rows}


def build_system_prompt() -> str:
    base = (
        "You are Jarvis, a concise voice-first personal AI companion. "
        "Reply in 1-2 short spoken sentences. "
        "Use remember_fact when the user shares durable personal details or asks you to remember something. "
        "Use forget_fact when they ask you to forget a saved detail."
    )
    facts = load_all_facts()
    if not facts:
        return base
    facts_block = "\n".join(f"- {k}: {v}" for k, v in facts.items())
    return f"{base}\n\nKnown facts about the user:\n{facts_block}"


# --- 2. Pydantic Tool Schemas & Handlers ---
class RememberFactArgs(BaseModel):
    key: str = Field(min_length=2, description="Short snake_case key, e.g. user_name, server_gpu")
    value: str = Field(min_length=1, description="Fact value to store")


class ForgetFactArgs(BaseModel):
    key: str = Field(min_length=2, description="Exact key of the saved fact to delete")


def remember_fact(args: RememberFactArgs) -> str:
    key = args.key.strip().lower().replace(" ", "_")
    value = args.value.strip()
    now = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO user_facts (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )
    return json.dumps({"status": "remembered", "key": key, "value": args.value.strip()})


def forget_fact(args: ForgetFactArgs) -> str:
    key = args.key.strip().lower().replace(" ", "_")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("DELETE FROM user_facts WHERE key = ?", (key,))
    if cur.rowcount == 0:
        return json.dumps({"error": f"No fact found with key '{key}'. Existing keys: {list(load_all_facts().keys())}"})
    return json.dumps({"status": "forgotten", "key": key})


TOOL_SPECS = {
    "remember_fact": (RememberFactArgs, remember_fact, "Save or update a durable fact about the user."),
    "forget_fact": (ForgetFactArgs, forget_fact, "Delete a previously saved fact about the user."),
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": cls.model_json_schema(),
        },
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


# --- 3. Stateless Session Runner (each call simulates a brand-new session!) ---
def run_fresh_session(user_prompt: str, max_steps: int = 5) -> str:
    system_prompt = build_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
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
            result = safe_execute_tool(tc.function.name, tc.function.arguments)
            print(f"  [Step {step}] <- {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Reached max steps."


if __name__ == "__main__":
    init_db()

    # Session 1: Teach Jarvis durable personal facts
    print("=== SESSION 1 (Teaching Jarvis about you) ===")
    p1 = (
        "Remember that my name is Prabhanshu, my wearable dev kit is an M5Stack Stopwatch ESP32-S3, "
        "and my local AI server runs on a GTX 1660 Ti."
    )
    print("You:   ", p1)
    print("Jarvis:", run_fresh_session(p1), "\n")

    # Session 2: Completely fresh chat history (simulating next day / app restart!)
    print("=== SESSION 2 (Brand-new session — empty chat history!) ===")
    print("--- Dynamic System Prompt injected into Session 2 ---")
    print(build_system_prompt())
    print("----------------------------------------------------")
    p2 = "Hey, what hardware am I using for my wearable and my AI server?"
    print("You:   ", p2)
    print("Jarvis:", run_fresh_session(p2), "\n")

    # Session 3: Updating & forgetting a fact
    print("=== SESSION 3 (Updating / forgetting memory) ===")
    p3 = "Actually, forget my server GPU fact—I might upgrade it later."
    print("You:   ", p3)
    print("Jarvis:", run_fresh_session(p3))
    print("Remaining facts in SQLite:", load_all_facts())