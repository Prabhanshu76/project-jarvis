# Step 2.4: Pydantic Validation & Self-Healing Agent Error Recovery
#
# Key concepts:
# - Never let a bad LLM tool call crash your agent loop. Wrap execution in a
#   safe dispatcher that catches: (1) unknown tool names, (2) broken JSON,
#   (3) Pydantic argument validation errors, and (4) runtime tool exceptions.
# - Return errors as structured JSON via `role="tool"` so the LLM can read what
#   went wrong and self-correct on the next step of the ReAct loop.
# - Pydantic `BaseModel.model_json_schema()` generates the OpenAI `parameters`
#   schema automatically, keeping docs and validation in one single source of truth.

import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")


# --- 1. Define strict Pydantic input schemas ---
class SaveReminderArgs(BaseModel):
    title: str = Field(min_length=2, description="Short reminder text")
    minutes_from_now: int = Field(ge=1, le=1440, description="Minutes from now (1 to 1440)")
    priority: int = Field(default=2, ge=1, le=3, description="1=low, 2=medium, 3=high")


class WeatherLookupArgs(BaseModel):
    city: str = Field(min_length=2, description="City name, e.g. Austin")


# --- 2. Tool implementations ---
REMINDERS: list[dict] = []
WEATHER_ATTEMPTS = 0


def save_reminder(args: SaveReminderArgs) -> str:
    item = args.model_dump()
    REMINDERS.append(item)
    return json.dumps({"status": "saved", "reminder": item})


def get_weather(args: WeatherLookupArgs) -> str:
    # Simulate a flaky external API: fails once on attempt 1, succeeds on attempt 2!
    global WEATHER_ATTEMPTS
    WEATHER_ATTEMPTS += 1
    if WEATHER_ATTEMPTS == 1:
        raise RuntimeError("Temporary timeout reaching weather service. Please retry once.")
    return json.dumps({"city": args.city, "temp_f": 72, "condition": "Clear skies"})


# Registry pairs each tool name with (Pydantic args model, Python handler, description)
TOOL_SPECS = {
    "save_reminder": (
        SaveReminderArgs,
        save_reminder,
        "Save a reminder for the user with a delay in minutes (1-1440) and priority (1-3).",
    ),
    "get_weather": (
        WeatherLookupArgs,
        get_weather,
        "Fetch current weather for a city.",
    ),
}

# Auto-build the OpenAI `tools` JSON menu directly from the Pydantic models
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": args_cls.model_json_schema(),
        },
    }
    for name, (args_cls, _, desc) in TOOL_SPECS.items()
]


# --- 3. Armored tool executor (never crashes the loop!) ---
def safe_execute_tool(fn_name: str, raw_args: str) -> str:
    # Guard 1: Unknown tool name
    if fn_name not in TOOL_SPECS:
        valid = ", ".join(TOOL_SPECS.keys())
        return json.dumps({"error": f"Unknown tool '{fn_name}'. Valid tools: {valid}."})

    # Guard 2: Malformed JSON
    try:
        parsed = json.loads(raw_args or "{}")
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid JSON arguments: {exc}. Return valid JSON."})

    # Guard 3: Pydantic schema validation
    args_cls, handler, _ = TOOL_SPECS[fn_name]
    try:
        validated_args = args_cls.model_validate(parsed)
    except ValidationError as exc:
        issues = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())
        return json.dumps({"error": f"Invalid arguments ({issues}). Fix and retry or ask user."})

    # Guard 4: Runtime tool failure
    try:
        return handler(validated_args)
    except Exception as exc:
        return json.dumps({"error": f"Tool execution failed: {exc}"})


# --- 4. Self-healing ReAct loop ---
def run_agent(prompt: str, max_steps: int = 5) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are Jarvis, a concise voice companion. "
                "If a tool returns a temporary error, retry once. "
                "If arguments are out of range, either clamp to the nearest valid value or tell the user."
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
            result = safe_execute_tool(tc.function.name, tc.function.arguments)
            print(f"  [Step {step}] <- {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Hit max steps before finishing."


# --- DEMO A: Unit-test all 3 validation guards directly ---
print("=== DEMO A: Testing Validation Guards Directly ===")
print("  Bad tool name:", safe_execute_tool("delete_everything", "{}"))
print("  Broken JSON:  ", safe_execute_tool("save_reminder", '{"title": "Oops'))
print("  Bad range:    ", safe_execute_tool("save_reminder", '{"title": "Tea", "minutes_from_now": -5, "priority": 9}'))

# --- DEMO B: Watch the LLM recover from a flaky tool on its own! ---
print("\n=== DEMO B: Self-Healing Retry on Flaky Weather API ===")
print("Jarvis:", run_agent("What's the weather in Austin right now?"))

# --- DEMO C: Watch how the LLM handles an invalid user request ---
print("\n=== DEMO C: Out-of-Range User Input ===")
print("Jarvis:", run_agent("Set a reminder to stretch in -10 minutes with priority 5."))