# Step 1.5: Quantization & Context Windows
#
# Key concepts:
# - Quantization shrinks weights so larger models fit in 6 GB VRAM (GTX 1660 Ti):
#   - Full 16-bit (FP16, 2 bytes/param): 4B model ~= 8 GB (won't fit in 6 GB VRAM).
#   - 4-bit (`Q4_K_M`, ~0.6 bytes/param): 4B model ~= 2.5-3 GB, leaving VRAM
#     headroom for the conversation KV cache (and Whisper later) while boosting tok/s.
# - Context window (`num_ctx`) is working RAM for `prompt_tokens + completion_tokens`:
#   - Larger `num_ctx` consumes more VRAM for the KV cache.
#   - Exceeding `num_ctx` causes Ollama to silently drop the oldest tokens from
#     the front of the prompt (sudden amnesia) — motivating Module 3 (Memory).

import json
import os
import urllib.request
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv("LLM_BASE_URL")              # https://.../v1
OLLAMA_ROOT = BASE_URL.removesuffix("/v1")        # https://...
MODEL = os.getenv("LLM_MODEL")

client = OpenAI(base_url=BASE_URL, api_key=os.getenv("LLM_API_KEY"))


def ollama_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_ROOT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())


# --- DEMO A: Inspect actual quantization & max context on pop-os ---
print("=== DEMO A: Model Size, Quantization & Context Limit ===")
for name in ["qwen3.5:4b", "qwen3.5:2b"]:
    info = ollama_post("/api/show", {"model": name})
    details = info.get("details", {})
    model_info = info.get("model_info", {})
    max_ctx = next(
        (v for k, v in model_info.items() if k.endswith(".context_length")),
        "unknown",
    )
    print(
        f"  {name:12} | params: {details.get('parameter_size'):5} "
        f"| quant: {details.get('quantization_level'):8} "
        f"| native max context: {max_ctx:,} tokens"
    )


# --- DEMO B: Watch prompt_tokens snowball across turns ---
print("\n=== DEMO B: Watching Context Grow Turn-by-Turn ===")
messages = [{"role": "system", "content": "Reply in 1 short sentence."}]
turns = [
    "My secret project codename is Project Cobalt.",
    "Give me one reason ESP32-S3 is good for wearables.",
    "Give me one reason Python is good for AI backends.",
    "What was my secret project codename?",
]

for i, text in enumerate(turns, start=1):
    messages.append({"role": "user", "content": text})
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="none",
        temperature=0.2,
    )
    reply = resp.choices[0].message.content.strip()
    messages.append({"role": "assistant", "content": reply})

    u = resp.usage
    cached = getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0
    print(
        f"  Turn {i} | prompt: {u.prompt_tokens:3} (cached: {cached:3}) "
        f"| reply: {u.completion_tokens:2} | total: {u.total_tokens:3} | -> {reply}"
    )


# --- DEMO C: Overflowing a tiny context window (silent amnesia) ---
print("\n=== DEMO C: Exceeding Context Window (num_ctx=64) ===")
filler = " ".join(["This is filler text to consume context tokens."] * 15)
overflow_msgs = [
    {"role": "user", "content": "Remember this secret code: MANGO-99."},
    {"role": "assistant", "content": "Got it, I will remember MANGO-99."},
    {"role": "user", "content": f"{filler}\n\nNow what was the secret code I gave you earlier?"},
]

for ctx_size in [64, 512]:
    res = ollama_post(
        "/api/chat",
        {
            "model": MODEL,
            "messages": overflow_msgs,
            "stream": False,
            "think": False,
            "options": {"num_ctx": ctx_size, "temperature": 0.0},
        },
    )
    print(f"  num_ctx={ctx_size:3} -> {res['message']['content'].strip()}")