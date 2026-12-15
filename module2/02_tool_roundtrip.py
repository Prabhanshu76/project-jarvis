# Step 2.2: Executing Tool Calls & Returning `role="tool"` Results
#
# Key concepts:
# - A tool roundtrip uses 2 LLM calls:
#   1) LLM requests one or more tools (`finish_reason="tool_calls"`).
#   2) Your Python code parses `json.loads(tc.function.arguments)`, executes the
#      real Python function via a dispatch dict, appends BOTH the assistant's
#      `tool_calls` message and each `role="tool"` result (matched by `tool_call_id`),
#      and calls the LLM again to turn raw data into a natural Jarvis reply.
# - Iterating `for tc in msg.tool_calls` automatically handles parallel tool calls.

from datetime import datetime
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")


# 1. Real Python functions (what actually runs on your machine)
def get_current_time() -> str:
    return datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")


def calculate_tip(bill: float, percent: float) -> str:
    tip = round(bill * (percent / 100), 2)
    total = round(bill + tip, 2)
    return json.dumps({"bill": bill, "percent": percent, "tip": tip, "total": total})


# Dispatch table: maps tool name (string) -> actual Python function
TOOL_REGISTRY = {
    "get_current_time": get_current_time,
    "calculate_tip": calculate_tip,
}

# 2. JSON Schema menu describing those functions to the LLM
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
            "name": "calculate_tip",
            "description": "Calculate exact tip and total bill amount.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bill": {"type": "number", "description": "Bill subtotal in dollars"},
                    "percent": {"type": "number", "description": "Tip percentage (e.g., 18 for 18%)"},
                },
                "required": ["bill", "percent"],
            },
        },
    },
]

messages = [
    {
        "role": "system",
        "content": "You are Jarvis, a concise voice companion. Reply in 1-2 short spoken sentences.",
    },
    {
        "role": "user",
        "content": "What time is it right now, and what is an 18% tip on a $47.50 dinner bill?",
    },
]

# --- LLM CALL 1: Let the model decide which tools to request ---
print("=== LLM Call 1 ===")
resp1 = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=TOOLS,
    temperature=0.0,
    reasoning_effort="none",
)
msg1 = resp1.choices[0].message
print("Requested tool calls:", [tc.function.name for tc in (msg1.tool_calls or [])])

if msg1.tool_calls:
    # Step A: Keep the assistant's tool_calls request in history!
    messages.append(msg1)

    # Step B: Run each requested Python function and append role="tool" results
    for tc in msg1.tool_calls:
        fn_name = tc.function.name
        fn_args = json.loads(tc.function.arguments or "{}")
        print(f"  -> Executing {fn_name}({fn_args})")

        result = TOOL_REGISTRY[fn_name](**fn_args)
        print(f"  <- Result: {result}")

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            }
        )

    # --- LLM CALL 2: Send tool outputs back so Jarvis can speak the final answer ---
    print("\n=== LLM Call 2 ===")
    resp2 = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        temperature=0.5,
        reasoning_effort="none",
    )
    final_reply = resp2.choices[0].message.content
    messages.append({"role": "assistant", "content": final_reply})
else:
    final_reply = msg1.content

print("Jarvis:", final_reply)

# Inspect the 4 message roles in the final transcript
print("\n=== Message Roles Timeline ===")
for i, m in enumerate(messages):
    role = m["role"] if isinstance(m, dict) else m.role
    print(f"  [{i}] {role}")