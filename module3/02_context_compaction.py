# Step 3.2: Rolling Conversation Summaries (Context Compaction)
#
# Key concepts:
# - Long conversations grow `prompt_tokens` linearly, hurting TTFT and eventually
#   overflowing `num_ctx` (silent amnesia from Step 1.5).
# - Compaction keeps a small sliding window of raw recent messages (`KEEP_RECENT`)
#   and periodically asks the LLM to fold older turns into a concise `rolling_summary`
#   injected into the `system` prompt.
# - The summarizer prompt must explicitly ask to preserve names, numbers, preferences,
#   and decisions—otherwise generic summaries drop the exact details users care about.

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)
MODEL = os.getenv("LLM_MODEL")

KEEP_RECENT = 2       # Keep last 2 raw messages (1 recent user+assistant turn) verbatim
COMPACT_TRIGGER = 6   # Compact whenever raw history reaches 6+ messages (3 turns)


def build_system_prompt(rolling_summary: str) -> str:
    base = (
        "You are Jarvis, a concise voice-first personal AI companion. "
        "Reply in 1-2 short spoken sentences."
    )
    if not rolling_summary:
        return base
    return f"{base}\n\nSummary of earlier conversation:\n{rolling_summary}"


def compact_history(existing_summary: str, old_messages: list[dict]) -> str:
    """Merge old messages into the existing rolling summary."""
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old_messages)
    prompt = (
        "Update the running conversation summary with the new dialogue below.\n"
        "Rules:\n"
        "- Keep it under 5 short bullet points.\n"
        "- MUST preserve exact names, numbers, budgets, preferences, and decisions.\n"
        "- Drop small talk and filler.\n\n"
        f"Existing summary:\n{existing_summary or '(none yet)'}\n\n"
        f"New dialogue to fold in:\n{transcript}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        reasoning_effort="none",
        max_tokens=180,
    )
    return resp.choices[0].message.content.strip()


def main() -> None:
    rolling_summary = ""
    raw_history: list[dict] = []

    # 6-turn scripted conversation: Turns 1-2 plant key facts, Turns 3-5 push them
    # out of the raw window, and Turn 6 tests whether Jarvis remembers them via summary!
    turns = [
        "I'm planning a weekend trip to Austin next month with a budget of $400.",
        "My friend Alex is joining me and he only eats vegetarian food.",
        "Give me 2 quick tips for packing light in a single backpack.",
        "What's a good power bank capacity for a 2-day trip?",
        "Remind me why ESP32-S3 is great for low-power pocket gadgets.",
        "Quick check: where am I going, what is my budget, and what does Alex eat?",
    ]

    for turn_num, user_text in enumerate(turns, start=1):
        # Compact BEFORE calling the LLM if raw_history has grown too large
        if len(raw_history) >= COMPACT_TRIGGER:
            to_compact = raw_history[:-KEEP_RECENT]
            raw_history = raw_history[-KEEP_RECENT:]
            rolling_summary = compact_history(rolling_summary, to_compact)
            print(f"\n  *** COMPACTED {len(to_compact)} old messages into rolling summary ***")
            print("  " + rolling_summary.replace("\n", "\n  ") + "\n")

        messages = [
            {"role": "system", "content": build_system_prompt(rolling_summary)},
            *raw_history,
            {"role": "user", "content": user_text},
        ]

        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.4,
            reasoning_effort="none",
        )
        reply = resp.choices[0].message.content.strip()

        raw_history.append({"role": "user", "content": user_text})
        raw_history.append({"role": "assistant", "content": reply})

        print(
            f"[Turn {turn_num} | raw_msgs={len(raw_history)} | prompt_tokens={resp.usage.prompt_tokens}]"
        )
        print(f"  You:    {user_text}")
        print(f"  Jarvis: {reply}\n")


if __name__ == "__main__":
    main()