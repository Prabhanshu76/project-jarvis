# Step 2.1: Tool Schemas & Inspecting `message.tool_calls`
#
# Key concepts:
# - An LLM NEVER executes code directly. You pass a `tools` JSON menu describing
#   available functions and their parameter schemas.
# - The LLM decides on each turn whether to answer normally (`finish_reason="stop"`)
#   or request a function call (`finish_reason="tool_calls"`, populating `message.tool_calls`).
# - Always use low temperature (`0.0`) for tool calling so JSON arguments stay reliable.

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")

# 1. Define the "menu" of tools the LLM is allowed to request (JSON Schema format)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the user's current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a short personal note for the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short 2-5 word title"},
                    "content": {"type": "string", "description": "The body of the note"},
                },
                "required": ["title", "content"],
            },
        },
    },
]

# 2. Test 3 prompts to see when the LLM chooses a tool vs. answers directly
prompts = [
    "What is the capital of France?",
    "What time is it right now?",
    "Save a note titled Hardware saying order the M5Stack Stopwatch dev kit.",
    "What time is it, and save a note titled Morning saying drink water.",
]

for prompt in prompts:
    print(f"\n=== Prompt: {prompt} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        tools=TOOLS,
        temperature=0.0,
        reasoning_effort="none",
    )
    choice = resp.choices[0]
    print("  finish_reason:", choice.finish_reason)
    print("  content:      ", repr(choice.message.content))
    print("  tool_calls:   ", choice.message.tool_calls)