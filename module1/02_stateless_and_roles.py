# Step 1.2: Statelessness & Message Roles (`system`, `user`, `assistant`)
#
# Key concepts:
# - LLMs are 100% stateless: every request starts from zero with no memory of
#   past calls. Chat apps fake memory by resending the entire `messages` list
#   on every turn, which causes `prompt_tokens` to grow each turn.
# - Message roles:
#   - `system`: hidden instructions at the top (persona, rules, length limits).
#   - `user`: what the human says.
#   - `assistant`: prior model replies (the model blindly trusts whatever
#     transcript you pass back in `history`).

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")


def ask(messages: list[dict]) -> tuple[str, int]:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="none",
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


# --- DEMO A: Proving the LLM has total amnesia ---
print("=== DEMO A: Separate calls (no history) ===")
reply1, tokens1 = ask([
    {"role": "user", "content": "My name is Prabhanshu and I am building a Jarvis wearable."}
])
print(f"Turn 1 ({tokens1} prompt tokens): {reply1}\n")

reply2, tokens2 = ask([
    {"role": "user", "content": "What is my name and what am I building?"}
])
print(f"Turn 2 ({tokens2} prompt tokens): {reply2}\n")


# --- DEMO B: Giving it memory by resending the conversation ---
print("=== DEMO B: Passing history manually ===")
history = [
    {"role": "user", "content": "My name is Prabhanshu and I am building a Jarvis wearable."},
    {"role": "assistant", "content": reply1},
    {"role": "user", "content": "What is my name and what am I building?"},
]
reply3, tokens3 = ask(history)
print(f"Turn 2 with history ({tokens3} prompt tokens): {reply3}\n")


# --- DEMO C: Same question, different `system` prompt ---
print("=== DEMO C: System prompt control ===")
question = {"role": "user", "content": "Explain how Wi-Fi works."}

verbose_reply, _ = ask([question])
print("No system prompt:\n ", verbose_reply, "\n")

jarvis_reply, _ = ask([
    {
        "role": "system",
        "content": (
            "You are Jarvis, a pocket voice companion. "
            "Reply in one short spoken sentence under 15 words. No markdown."
        ),
    },
    question,
])
print("With Jarvis system prompt:\n ", jarvis_reply)