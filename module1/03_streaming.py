# Step 1.3: Streaming (`stream=True`), TTFT, tok/s & Reasoning Channels
#
# Key concepts:
# - `stream=False` blocks until the full reply is done (`choices[0].message.content`).
#   `stream=True` pushes Server-Sent Events token-by-token (`choices[0].delta.content`),
#   essential so a voice assistant can start speaking without awkward dead silence.
# - Voice-readiness metrics:
#   - TTFT (Time to First Token): seconds of silence before the first token arrives.
#   - tok/s (Tokens/sec): generation speed; humans speak ~4-5 tok/s, so >20 tok/s
#     keeps real-time voice smooth.
# - Thinking models (Qwen 3 / 3.5):
#   - `reasoning_effort="none"` skips internal chain-of-thought for snappy replies.
#   - `"low"`/`"medium"`/`"high"` streams hidden thoughts into `delta.reasoning`
#     before the user-facing answer starts arriving in `delta.content`.

import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")


# --- DEMO A: Non-streaming (wait for the whole reply) ---
print("=== DEMO A: Non-streaming (stream=False) ===")
t0 = time.perf_counter()
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Give me 4 quick tips for staying focused while coding."}],
    reasoning_effort="none",
    stream=False,
)
total = time.perf_counter() - t0
print(resp.choices[0].message.content)
print(f"[Time until you saw ANYTHING: {total:.2f}s | Total: {total:.2f}s]\n")


# --- DEMO B: Streaming (see tokens as they are born) ---
print("=== DEMO B: Streaming (stream=True, reasoning_effort='none') ===")
t0 = time.perf_counter()
ttft = None
chunks = 0

stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Give me 4 quick tips for staying focused while coding."}],
    reasoning_effort="none",
    stream=True,
)
for chunk in stream:
    if not chunk.choices:
        continue
    text = chunk.choices[0].delta.content
    if text:
        if ttft is None:
            ttft = time.perf_counter() - t0
        print(text, end="", flush=True)
        chunks += 1

total = time.perf_counter() - t0
gen_time = max(total - (ttft or 0), 0.001)
print(f"\n[TTFT: {ttft:.2f}s | Total: {total:.2f}s | ~{chunks / gen_time:.1f} tok/s]\n")


# --- DEMO C: Watching hidden thinking tokens (reasoning_effort='low') ---
print("=== DEMO C: Streaming WITH thinking (reasoning_effort='low') ===")
t0 = time.perf_counter()
ttft_answer = None
started_thinking = False
started_answer = False

stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "How many r's are in the word strawberry? Answer in 1 sentence."}],
    reasoning_effort="low",
    stream=True,
)
for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    thought = getattr(delta, "reasoning", None)
    answer = delta.content

    if thought:
        if not started_thinking:
            print("[THINKING] ", end="", flush=True)
            started_thinking = True
        print(thought, end="", flush=True)

    if answer:
        if not started_answer:
            ttft_answer = time.perf_counter() - t0
            print("\n[ANSWER]   ", end="", flush=True)
            started_answer = True
        print(answer, end="", flush=True)

total = time.perf_counter() - t0
print(f"\n[Time to first ANSWER token: {ttft_answer or 0:.2f}s | Total: {total:.2f}s]")