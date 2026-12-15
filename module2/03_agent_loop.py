# Step 2.3: The Core ReAct Agent Loop (`while` / bounded `for` loop + SQLite tools)
#
# Key concepts:
# - An AI agent is simply an LLM inside a bounded loop:
#   Call LLM -> if it requests tool_calls, run them and feed `role="tool"` results
#   back -> repeat until the LLM stops requesting tools (or hits `max_steps`).
# - Multi-step chaining works automatically because each step's tool output becomes
#   input context for the next LLM call.
# - `max_steps` is a critical safety guard against infinite tool-calling loops.

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")
DB_PATH = Path(__file__).with_name("notes.db")


# --- 1. Tiny SQLite persistence layer ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


# --- 2. Real Python tools ---
def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %I:%M %p")


def save_note(title: str, content: str) -> str:
    now = get_current_time()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO notes (title, content, created_at) VALUES (?, ?, ?)",
            (title, content, now),
        )
        note_id = cur.lastrowid
    return json.dumps({"status": "saved", "id": note_id, "title": title})


def list_notes() -> str:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, title, content, created_at FROM notes ORDER BY id DESC LIMIT 10"
        ).fetchall()
    notes = [
        {"id": r[0], "title": r[1], "content": r[2], "created_at": r[3]}
        for r in rows
    ]
    return json.dumps(notes)


TOOL_REGISTRY = {
    "get_current_time": get_current_time,
    "save_note": save_note,
    "list_notes": list_notes,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the user's current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a personal note to the user's SQLite notes database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short 2-5 word title"},
                    "content": {"type": "string", "description": "Body text of the note"},
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_notes",
            "description": "Retrieve the user's most recent saved notes.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# --- 3. The Core ReAct Agent Loop (this ~25-line function IS an AI agent!) ---
def run_agent(user_prompt: str, messages: list[dict], max_steps: int = 6) -> str:
    messages.append({"role": "user", "content": user_prompt})

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
            reasoning_effort="none",
        )
        msg = resp.choices[0].message

        # Base case: LLM has no more tools to call -> return final spoken answer
        if not msg.tool_calls:
            reply = msg.content or ""
            messages.append({"role": "assistant", "content": reply})
            return reply

        # Otherwise: record the assistant's tool request and execute each tool
        messages.append(msg)
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments or "{}")
            print(f"  [Step {step}] -> {fn_name}({fn_args})")

            result = TOOL_REGISTRY[fn_name](**fn_args)
            print(f"  [Step {step}] <- {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                }
            )

    return "I hit my maximum step limit before finishing that task."


def main() -> None:
    init_db()
    messages = [
        {
            "role": "system",
            "content": (
                "You are Jarvis, a concise voice-first personal AI companion. "
                "Use tools whenever needed and reply in 1-2 short spoken sentences."
            ),
        }
    ]

    # Automatic multi-step demo: Step 1 (time) -> Step 2 (save_note) -> Step 3 (list_notes)
    demo_prompt = (
        "Check the current time, save a note titled 'Module 2 Progress' "
        "saying 'Built my first ReAct agent loop' with the timestamp, "
        "and then list my saved notes."
    )
    print(f"You: {demo_prompt}")
    print("Jarvis:", run_agent(demo_prompt, messages), "\n")

    # Interactive follow-up loop so you can test your agent live
    print("Chat with your agent (type 'quit' to exit):")
    while True:
        user_text = input("You: ").strip()
        if not user_text or user_text.lower() in {"quit", "exit"}:
            break
        print("Jarvis:", run_agent(user_text, messages), "\n")


if __name__ == "__main__":
    main()