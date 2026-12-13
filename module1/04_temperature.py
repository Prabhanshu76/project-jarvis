# Step 1.4: Temperature & Next-Token Sampling
#
# Key concepts:
# - At each step, the model scores every token (logits z_i) and converts scores
#   into probabilities via `softmax(z_i / T)`.
# - Temperature `T` controls randomness (mathematically `T >= 0`; OpenAI caps at
#   0-2, Ollama allows 0+, Anthropic caps at 0-1):
#   - `0.0`: greedy/deterministic — always picks the top token (ideal for JSON & tool calls).
#   - `0.6-0.8`: natural conversational variety (ideal for Jarvis voice replies).
#   - `> 1.0`: flattens probabilities so rare tokens win; >1.5 easily breaks JSON/coherence.
# - `top_p` (nucleus sampling) trims the long tail of unlikely tokens; in practice
#   you usually tune `temperature` and leave `top_p` at its default.

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")


def ask(prompt: str, temperature: float) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        reasoning_effort="none",
        max_tokens=40,
    )
    return resp.choices[0].message.content.strip()


# --- DEMO A: Same prompt run 3x at different temperatures ---
prompt_creative = (
    "Invent a catchy 2-word product name for a pocket AI companion. "
    "Reply with ONLY the name."
)

print("=== DEMO A: Creativity & Determinism ===")
for temp in [0.0, 0.7, 1.5]:
    print(f"\nTemperature = {temp}:")
    for run in range(1, 4):
        print(f"  Run {run}: {ask(prompt_creative, temperature=temp)}")


# --- DEMO B: Why agents use low temperature for structured JSON ---
prompt_json = (
    'Extract the reminder as valid JSON with keys "task" and "time" ONLY (no markdown). '
    'Input: "Remind me to buy coffee at 5pm."'
)

print("\n=== DEMO B: Structured JSON (Preview of Module 2) ===")
for temp in [0.0, 2.8]:
    print(f"\nTemperature = {temp}:")
    for run in range(1, 3):
        print(f"  Run {run}: {ask(prompt_json, temperature=temp)}")