# Project Jarvis — POC

Voice-first personal AI companion POC (starting with Module 1: Local LLMs & Streaming). Connects your client machine to local Ollama or privately over Tailscale Serve to a `systemd`-managed Ollama server (`ollama.service`).

## 1. Server Setup :(on `pop-os`)

When `ollama.service` binds only to `127.0.0.1`, Ollama's DNS-rebinding check rejects requests proxied by `tailscale serve` (because the `Host` header is `pop-os.<tailnet>.ts.net`) with HTTP `403 Forbidden`. Bind `ollama.service` to `0.0.0.0:11434`, block port `11434` on UFW so Wi-Fi/LAN stays closed, and expose it privately to your tailnet via Tailscale Serve:

1. Edit the `systemd` override for Ollama:
   ```bash
   sudo systemctl edit ollama.service
   ```
   Add:
   ```ini
   [Service]
   Environment="OLLAMA_HOST=0.0.0.0:11434"
   ```
2. Reload `systemd` and restart Ollama:
   ```bash
   sudo systemctl daemon-reload && sudo systemctl restart ollama
   ```
3. Block external LAN/Wi-Fi access to port `11434` with UFW (Tailscale Serve talks to Ollama over loopback `lo`):
   ```bash
   sudo ufw status
   sudo ufw deny 11434/tcp
   ```
4. Start Tailscale Serve in the background (one-time setup; persists across restarts):
   ```bash
   sudo tailscale serve --bg 11434
   ```
   *(Make sure **Tailscale Funnel** is NOT enabled—`tailscale serve` keeps traffic private to your tailnet.)*
5. Verify Serve status and installed models:
   ```bash
   tailscale serve status
   ollama list
   ```
   To disable the proxy later if needed:
   ```bash
   sudo tailscale serve --https=443 off
   ```

## 2. Client Setup (Local or Teammates)

1. Create the Python 3.11 virtual environment and install dependencies (one-time):
   ```bash
   cd project-jarvis
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `LLM_BASE_URL`:
   - **If running Ollama locally on the same machine:** `LLM_BASE_URL=http://localhost:11434/v1`
   - **If connecting over Tailscale Serve:** `LLM_BASE_URL=https://<host>.<your-tailnet>.ts.net/v1`
   ```env
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_API_KEY=ollama
   LLM_MODEL=qwen3.5:4b
   LLM_REASONING_EFFORT=none
   ```
   Make sure `LLM_MODEL` matches one of the models shown by `ollama list` on your Ollama machine.

## 3. Module 1 Scripts

Run these in order inside your activated `.venv` (`source .venv/bin/activate`):

1. `python module1/01_hello_llm.py` — First OpenAI-compatible request, token counts (`prompt_tokens`, `completion_tokens`, `cached_tokens`), `choices`, and `finish_reason`.
2. `python module1/02_stateless_and_roles.py` — Proves LLMs are stateless, demonstrates manual `history` resending, and shows how `system` prompts shape voice-first output.
3. `python module1/03_streaming.py` — Compares `stream=False` vs `stream=True` (`TTFT`, `tok/s`) and inspects `delta.reasoning` vs `delta.content` when `reasoning_effort="low"`.
4. `python module1/04_temperature.py` — Tests determinism (`temperature=0.0`) vs creativity (`0.7`, `1.5`) and shows why agents use low temperature for structured JSON.
5. `python module1/05_context_and_quant.py` — Queries `/api/show` for `Q4_K_M` quantization & native context limits, tracks turn-by-turn token growth, and demonstrates silent context truncation at `num_ctx=64`.


## 4. Module 2 Progressive Scripts (Tool Calling & Agents)

Run these in order inside your activated `.venv` (`source .venv/bin/activate`):

1. `python module2/01_first_tool_call.py` — Tool JSON schemas and inspecting `finish_reason="tool_calls"` + `message.tool_calls`.
2. `python module2/02_tool_roundtrip.py` — Executing Python functions via a dispatch registry and returning `role="tool"` results linked by `tool_call_id`.
3. `python module2/03_agent_loop.py` — Bounded ReAct agent loop chaining multi-step tools backed by SQLite (`notes.db`).
4. `python module2/04_validation_and_errors.py` — Auto-generated Pydantic schemas, 4-guard safe tool execution, and self-healing error recovery.
5. `python module2/05_tool_eval.py` — Automated 10-case eval suite benchmarking `qwen3.5:4b` vs `qwen3.5:2b` on tool accuracy, argument validation, and latency.


## 5. Module 3 Progressive Scripts (Personal Memory & Retrieval)

One-time setup on your Ollama server (for Steps 3.4 and 3.5):

```bash
ollama pull nomic-embed-text
```

Run these in order inside your activated `.venv` (`source .venv/bin/activate`):

1. `python module3/01_user_facts_memory.py` — Persistent profile facts in SQLite (`UPSERT`) injected dynamically into the `system` prompt.
2. `python module3/02_context_compaction.py` — Rolling conversation summaries keeping `prompt_tokens` bounded across long chats.
3. `python module3/03_fts5_search.py` — Fast zero-ML keyword search with SQLite FTS5 (Porter stemming + BM25 ranking).
4. `python module3/04_embeddings_rag.py` — Semantic search using local embeddings (`nomic-embed-text`), cosine similarity, and RAG.
5. `python module3/05_memory_agent.py` — Unified 3-tier Jarvis memory agent combining profile facts, rolling compaction, and Hybrid Search (FTS5 + embeddings fused via RRF).
