# Step 1.1: Raw LLM Call, Tokens & Response Structure
#
# Key concepts:
# - An LLM call is just a stateless HTTP JSON POST to an OpenAI-compatible
#   `/v1/chat/completions` endpoint. Swapping local Ollama <-> cloud APIs later
#   only requires changing `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`.
# - Tokens (not words): models read/write ~3-4 char chunks.
#   - `prompt_tokens`: tokens sent IN (includes hidden chat-template tokens).
#   - `completion_tokens`: tokens generated OUT.
#   - `cached_tokens`: prompt prefix tokens reused from Ollama's VRAM KV cache.
# - `choices` is always a list because the API parameter `n` (number of
#   candidate replies) defaults to 1.
# - `finish_reason`: `"stop"` = finished naturally; `"length"` = cut off by `max_tokens`.

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

response = client.chat.completions.create(
    model=os.getenv("LLM_MODEL"),
    messages=[{"role": "user", "content": "How are you?"}],
    reasoning_effort="none",
)

print("Reply:", response.choices[0].message.content)
print("Finish reason:", response.choices[0].finish_reason)
print("Token usage:", response.usage)
print("Token usage:", response)