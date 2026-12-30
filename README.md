# TicketSense — Kartly LLM Order Desk

An LLM-powered order-desk triage, resolution, verification, and FastAPI service for **Kartly** (built across 6 phases using Groq `openai/gpt-oss-20b` and `openai/gpt-oss-120b`).

## Project Files
- `llm_client.py` — Groq OpenAI-compatible sync/async clients, SHA-256 disk cache, 60s rolling-window rate limiter, and failure test doubles (`garbage_llm`, `broken_llm`, `flaky_allm`).
- `helpers.py` — token/cost accounting, latency percentiles, table printer, PII-free JSON logger, and test runner.
- `kartly_backend.py` — Kartly's 148 seeded orders (`ORDERS`), mutable working `DB`, written `POLICY`, and ground-truth auditors (`wrong_facts`, `breaks_policy`).
- `dataset.py` — Bitext dataset loader and `SAMPLE` / `AGENT_SET` / `RESERVED` splits.
- `phase1_baseline.py` — **Phase 1 (Task 1):** Zero-shot baseline on `SAMPLE` + cost per 1,000 tickets.
- `phase2_data.py` — **Phase 2 (Task 2):** Scope mapping (`to_label`) and stratified, zero-overlap `DEV` (30) / `TEST` (60) / `POOL` (30) splits.
- `phase3_classifier.py` — **Phase 3 (Tasks 3–5):** Strict Pydantic `TicketLabel`, `parse_label`, versioned prompts (`v1-zero`, `v2-fewshot` from `POOL`, `v3-cot`), and `DEV` evaluation.
- `phase4_agent.py` — **Phase 4 (Tasks 6–7):** 6 DB tools (`TOOLS`), `AGENT_RULES`, `AgentResult`, and bounded JSON ReAct loop (`max_steps=6`).
- `phase5_verify_scale.py` — **Phase 5 (Tasks 8–10):** Fact & policy gate (`verify`, `gate`, `guarded_agent`), 32-ticket `AGENT_SET` evaluation, async `classify_batch` (`Semaphore(3)`, 30s timeout, `retry-after` backoff), and `SMALL` vs `LARGE` `TEST` comparison.
- `phase6_api.py` / `main.py` — **Phase 6 (Tasks 11–12):** FastAPI app (`GET /healthz`, `POST /tickets`) and 5 automated tests.
- `TicketsenseCapstone.ipynb` — Complete notebook with all live outputs and written analyses (`W1`, `W2`, summary).

## Local Setup & Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` (gitignored):
```env
GROQ_API_KEY=gsk_your_key_here
```

Run the API locally:
```bash
uvicorn main:app --reload
# Open http://127.0.0.1:8000/docs
```

Run the API test suite:
```bash
.venv/bin/python phase6_api.py
```
