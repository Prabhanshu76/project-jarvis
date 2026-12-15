# Step 2.5: Tool-Calling Eval Suite (`qwen3.5:4b` vs `qwen3.5:2b`)
#
# Key concepts:
# - Never eyeball agent reliability. Build a small automated eval suite testing:
#   (1) right tool selection, (2) valid JSON + Pydantic argument validation,
#   (3) value assertions (e.g., "an hour" -> 60 mins), and (4) true negatives
#   (knowing when NOT to call any tool).
# - Comparing accuracy vs. latency across models lets you decide where a tiny
#   2B model is enough and where you need 4B or a cloud model.

import json
import os
import time
from typing import Callable
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)


# --- 1. Tool Schemas (Pydantic) ---
class EmptyArgs(BaseModel):
    pass


class SaveNoteArgs(BaseModel):
    title: str = Field(min_length=2)
    content: str = Field(min_length=2)


class SaveReminderArgs(BaseModel):
    title: str = Field(min_length=2)
    minutes_from_now: int = Field(ge=1, le=1440)


class WebSearchArgs(BaseModel):
    query: str = Field(min_length=2)


TOOL_SCHEMAS: dict[str, tuple[type[BaseModel], str]] = {
    "get_current_time": (EmptyArgs, "Get the user's current local date and time."),
    "save_note": (SaveNoteArgs, "Save a personal note to the user's notebook."),
    "save_reminder": (SaveReminderArgs, "Set a reminder for the user N minutes from now."),
    "web_search": (WebSearchArgs, "Search the live web for current facts, prices, or news."),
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
    for name, (cls, desc) in TOOL_SCHEMAS.items()
]


# --- 2. 10 Real Jarvis Eval Cases ---
# Each case: (prompt, expected_tool_or_None, optional_arg_check_fn)
EVAL_CASES: list[tuple[str, str | None, Callable[[dict], bool] | None]] = [
    # Direct tool calls
    ("What time is it right now?", "get_current_time", None),
    ("Save a note titled Books saying read Designing Data-Intensive Applications.", "save_note",
     lambda a: "book" in a["title"].lower()),
    ("Remind me in 25 minutes to check the oven.", "save_reminder",
     lambda a: a["minutes_from_now"] == 25),
    ("Search the web for the price of the M5Stack Stopwatch ESP32-S3.", "web_search",
     lambda a: "m5stack" in a["query"].lower()),
    # Indirect / unit conversion cases
    ("I need to take my vitamins in an hour, set a reminder.", "save_reminder",
     lambda a: a["minutes_from_now"] == 60),
    ("Jot down that Alex prefers Oat milk lattes.", "save_note",
     lambda a: "oat" in a["content"].lower()),
    ("Who won the NBA game last night?", "web_search", None),
    # True negatives (must NOT call any tool!)
    ("What is the capital of Japan?", None, None),
    ("What is a good note-taking method for students?", None, None),
    ("Explain what time zones are in one sentence.", None, None),
]

SYSTEM_PROMPT = (
    "You are Jarvis, a personal AI companion. Only call a tool when the user is "
    "asking for live data, real-time info, or to save a note/reminder. "
    "Answer general knowledge questions directly without calling tools."
)


def eval_model(model_name: str, reasoning_effort: str = "none") -> None:
    print(f"\n================ Evaluating: {model_name} (reasoning={reasoning_effort}) ================")
    passed = 0
    total_time = 0.0

    for idx, (prompt, expected_tool, arg_check) in enumerate(EVAL_CASES, start=1):
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            tools=TOOLS,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
        )
        dt = time.perf_counter() - t0
        total_time += dt

        msg = resp.choices[0].message
        tc = msg.tool_calls[0] if msg.tool_calls else None
        actual_tool = tc.function.name if tc else None

        ok = False
        reason = ""
        if actual_tool != expected_tool:
            reason = f"expected tool={expected_tool}, got={actual_tool}"
        elif expected_tool is None:
            ok = True
        else:
            try:
                parsed = json.loads(tc.function.arguments or "{}")
                validated = TOOL_SCHEMAS[actual_tool][0].model_validate(parsed).model_dump()
                if arg_check and not arg_check(validated):
                    reason = f"arg check failed: {validated}"
                else:
                    ok = True
            except (json.JSONDecodeError, ValidationError) as exc:
                reason = f"invalid args: {exc}"

        if ok:
            passed += 1
        status = "PASS" if ok else f"FAIL ({reason})"
        print(f"  [{idx:02d}] {status:10} | {dt:.2f}s | {prompt[:55]}")

    avg = total_time / len(EVAL_CASES)
    print(f"--> Result for {model_name}: {passed}/{len(EVAL_CASES)} passed | Avg latency: {avg:.2f}s")


if __name__ == "__main__":
    for m in ["qwen3.5:4b", "qwen3.5:2b"]:
        eval_model(m, reasoning_effort="none")