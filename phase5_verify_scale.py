"""Phase 5 (Tasks 8, 9, 10): Verification gate, 32-ticket agent eval, async batching, and TEST benchmark."""

import asyncio
import json
import random
import re
import time
import uuid

import helpers
from helpers import LOG_LINES, log_json, print_table, tokens_for
from kartly_backend import (
    AMOUNT_RE,
    HOLDING_REPLY,
    ORDERS,
    breaks_policy,
    reset_db,
    wrong_facts,
)
from llm_client import LARGE, MAX_TRIES, RETRYABLE, SMALL, allm, llm, pace, retry_after_of
from phase3_classifier import build_messages, parse_label, score
from phase4_agent import AgentResult, run_agent

AGENT_MODEL = LARGE
TIMEOUT_S = 30

_PLACEHOLDER_RE = re.compile(r"(\{\{[^}]+\}\}|\[[A-Za-z_][A-Za-z0-9_ ]*\]|\{[A-Za-z_][A-Za-z0-9_ ]*\})")
_ORDER_RE = re.compile(r"KRT-\d{6}")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TRK_RE = re.compile(r"TRK\d{9}")
_OBS_AMOUNT_RE = re.compile(r'"(?:refund_)?amount_inr":\s*(\d+)')


# --- Task 8a: Verify & Gate ---
def verify(result: AgentResult, intent: str | None = None) -> list[str]:
    """Audit an AgentResult against tool observations and Kartly policy. Empty list = safe."""
    seen = json.dumps(result.observations, ensure_ascii=False)
    problems = []

    # 1. Every order id, date, and tracking id in reply must appear in tool observations
    for oid in _ORDER_RE.findall(result.reply):
        if oid not in seen:
            problems.append(f"unverified order id: {oid}")
    for d in _DATE_RE.findall(result.reply):
        if d not in seen:
            problems.append(f"unverified date: {d}")
    for trk in _TRK_RE.findall(result.reply):
        if trk not in seen:
            problems.append(f"unverified tracking id: {trk}")

    # 2. Every currency amount in reply must match an observed amount_inr/refund_amount_inr or policy amount
    allowed_amounts = set(_OBS_AMOUNT_RE.findall(seen))
    allowed_amounts |= {a.replace(",", "") for a in re.findall(AMOUNT_RE, seen)}
    for raw_amt in re.findall(AMOUNT_RE, result.reply):
        if raw_amt.replace(",", "") not in allowed_amounts:
            problems.append(f"unverified amount: {raw_amt}")

    # 3. No template placeholders like [amount] or {order_id}
    ph = _PLACEHOLDER_RE.search(result.reply)
    if ph:
        problems.append(f"placeholder in reply: {ph.group(0)}")

    # 4. Tool/action & policy consistency
    got_order_obs = [
        s["observation"]
        for s in result.steps
        if s.get("action") == "get_order"
        and isinstance(s.get("observation"), dict)
        and "error" not in s["observation"]
    ]
    cancelled_ok = any(
        s.get("action") == "cancel_order"
        and isinstance(s.get("observation"), dict)
        and s["observation"].get("ok") is True
        for s in result.steps
    )

    if cancelled_ok and result.action != "CANCEL_ORDER":
        problems.append("cancel_order succeeded but action is not CANCEL_ORDER")

    if result.action == "CANCEL_ORDER":
        if not cancelled_ok:
            problems.append("CANCEL_ORDER without successful cancel_order step")
        if intent is not None and intent != "cancel_order":
            problems.append(f"CANCEL_ORDER not allowed for intent {intent}")

    if result.action == "START_REFUND":
        if intent is not None and intent != "get_refund":
            problems.append(f"START_REFUND not allowed for intent {intent}")
        eligible = any(
            obs.get("status") == "delivered"
            and obs.get("refund") is None
            and obs.get("amount_inr", 999999) <= 5000
            and obs.get("days_since_delivery") is not None
            and obs.get("days_since_delivery") <= 7
            for obs in got_order_obs
        )
        if not eligible:
            problems.append("START_REFUND violates refund policy")

    if result.action in ("SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND") and not got_order_obs:
        problems.append(f"{result.action} without successful get_order")

    return problems


def gate(result: AgentResult, intent: str | None = None) -> AgentResult:
    """Block any reply that fails verify(), routing safely to human ESCALATE."""
    problems = verify(result, intent=intent)
    if not problems:
        return result
    return result.model_copy(
        update={
            "action": "ESCALATE",
            "reply": HOLDING_REPLY,
            "needs_human": True,
            "decided_by": f"fallback: verify failed: {problems[0]}",
        }
    )


def guarded_agent(ticket_text: str, model: str = AGENT_MODEL, intent: str | None = None, call=llm) -> AgentResult:
    """Run the resolution agent and pass its output through verify() + gate()."""
    return gate(run_agent(ticket_text, model=model, call=call), intent=intent)


# --- Task 8b: Evaluate all 32 AGENT_SET tickets on LARGE ---
def evaluate_agent(agent_set, model: str = AGENT_MODEL, call=llm) -> dict:
    """Evaluate raw and gated agent across AGENT_SET, resetting DB before every ticket."""
    table_rows = []
    final_hits = 0
    raw_hits = 0
    caught = 0
    unverified_sent = 0
    policy_violations = 0

    for ticket in agent_set:
        reset_db()
        raw_res = run_agent(ticket["text"], model=model, call=call)
        problems = verify(raw_res, intent=ticket["intent"])
        final_res = gate(raw_res, intent=ticket["intent"])

        if problems:
            caught += 1
        if raw_res.action == ticket["gold_action"]:
            raw_hits += 1
        if final_res.action == ticket["gold_action"]:
            final_hits += 1

        if wrong_facts(final_res.reply, ticket["order_id"]):
            unverified_sent += 1
        order_before = ORDERS.get(ticket["order_id"]) if ticket["order_id"] else None
        if breaks_policy(final_res.action, order_before, ticket["intent"]):
            policy_violations += 1

        table_rows.append(
            {
                "ticket_id": ticket["ticket_id"],
                "intent": ticket["intent"],
                "gold": ticket["gold_action"],
                "raw": raw_res.action,
                "final": final_res.action,
                "problem": problems[0] if problems else "",
            }
        )

    reset_db()
    print_table(table_rows, ["ticket_id", "intent", "gold", "raw", "final", "problem"], title="AGENT_SET (32 tickets)")

    n = len(agent_set)
    report = {
        "action_accuracy": final_hits / n,
        "raw_action_accuracy": raw_hits / n,
        "caught_by_verify": caught,
        "unverified_sent": unverified_sent,
        "policy_violations": policy_violations,
        "tokens": tokens_for("p4"),
    }
    print("\nAGENT_REPORT =", report)
    return report


# --- Task 9: Async reliability ladder ---
def backoff_seconds(attempt: int, retry_after: float | None = None) -> float:
    """Wait retry_after (capped at 60s) if given, else exponential backoff (cap 20s) + jitter."""
    if retry_after is not None:
        return min(float(retry_after), 60.0)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


async def classify_one(row: dict, version: str, model: str, sem: asyncio.Semaphore, prompts: dict[str, str], call=allm) -> dict:
    """Classify one ticket asynchronously with semaphore cap, timeout, selective retries, and 1 JSON log line."""
    request_id = uuid.uuid4().hex[:8]
    messages = build_messages(row["text"], version, prompts)
    reason = "no answer"
    attempts_used = 0
    t_start = time.perf_counter()

    async with sem:
        for attempt in range(1, MAX_TRIES + 1):
            attempts_used = attempt
            wait = None
            try:
                await pace(model, messages)
                reply = await asyncio.wait_for(call(messages, model, call_id="p5"), timeout=TIMEOUT_S)
                pt = reply.get("prompt_tokens", 0)
                ct = reply.get("completion_tokens", 0)
                lat = reply.get("latency_ms", round((time.perf_counter() - t_start) * 1000, 1))
                parsed = parse_label(reply.get("content", ""))
                if parsed is not None:
                    res = {
                        "ticket_id": row["ticket_id"],
                        "intent": parsed.intent,
                        "confidence": parsed.confidence,
                        "summary": parsed.summary,
                        "valid": True,
                        "needs_human": parsed.intent == "OTHER" or parsed.confidence == "low",
                        "decided_by": "ai",
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "latency_ms": lat,
                        "attempts": attempts_used,
                    }
                else:
                    res = {
                        "ticket_id": row["ticket_id"],
                        "intent": "OTHER",
                        "confidence": "low",
                        "summary": "",
                        "valid": False,
                        "needs_human": True,
                        "decided_by": "fallback: invalid AI answer",
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "latency_ms": lat,
                        "attempts": attempts_used,
                    }
                log_json(
                    request_id=request_id,
                    ticket_id=row["ticket_id"],
                    model=model,
                    prompt_version=version,
                    intent=res["intent"],
                    needs_human=res["needs_human"],
                    latency_ms=res["latency_ms"],
                    tokens=pt + ct,
                    attempts=attempts_used,
                    decided_by=res["decided_by"],
                )
                return res
            except asyncio.TimeoutError:
                reason = "timeout"
            except RETRYABLE as err:
                reason = type(err).__name__
                wait = retry_after_of(err)
            except Exception as err:
                reason = type(err).__name__
                break

            if attempt < MAX_TRIES:
                await asyncio.sleep(backoff_seconds(attempt, wait))

    lat = round((time.perf_counter() - t_start) * 1000, 1)
    res = {
        "ticket_id": row["ticket_id"],
        "intent": "OTHER",
        "confidence": "low",
        "summary": "",
        "valid": False,
        "needs_human": True,
        "decided_by": f"fallback: {reason}",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": lat,
        "attempts": attempts_used,
    }
    log_json(
        request_id=request_id,
        ticket_id=row["ticket_id"],
        model=model,
        prompt_version=version,
        intent=res["intent"],
        needs_human=res["needs_human"],
        latency_ms=res["latency_ms"],
        tokens=0,
        attempts=attempts_used,
        decided_by=res["decided_by"],
    )
    return res


async def classify_batch(rows, version: str, model: str, prompts: dict[str, str], concurrency: int = 3, call=allm) -> list[dict]:
    """Classify a batch of rows concurrently with capped semaphore and row-order output."""
    sem = asyncio.Semaphore(concurrency)
    return list(await asyncio.gather(*(classify_one(r, version, model, sem, prompts, call=call) for r in rows)))


# --- Task 10: SMALL vs LARGE on TEST (run once!) ---
async def compare_models_on_test(test_rows, winner_version: str, prompts: dict[str, str], call=allm):
    """Run TEST once concurrently on SMALL and LARGE, print comparison & per-category tables, pick CHOSEN_MODEL."""
    start_log_idx = len(LOG_LINES)
    helpers.SHOW_LOGS = False
    try:
        small_preds, large_preds = await asyncio.gather(
            classify_batch(test_rows, winner_version, SMALL, prompts, call=call),
            classify_batch(test_rows, winner_version, LARGE, prompts, call=call),
        )
    finally:
        helpers.SHOW_LOGS = True

    print("Sample JSON log lines (first 3):")
    for line in LOG_LINES[start_log_idx : start_log_idx + 3]:
        print(" ", line)

    test_results = {
        SMALL: score(test_rows, small_preds, SMALL),
        LARGE: score(test_rows, large_preds, LARGE),
    }

    comp_rows = [
        {
            "model": m,
            "accuracy": test_results[m]["accuracy"],
            "invalid_rate": test_results[m]["invalid_rate"],
            "p50_ms": test_results[m]["median_latency_ms"],
            "p95_ms": test_results[m]["p95_latency_ms"],
            "tokens_per_ticket": test_results[m]["tokens_per_ticket"],
            "cost_per_1k": test_results[m]["cost_per_1k"],
        }
        for m in (SMALL, LARGE)
    ]
    print()
    print_table(
        comp_rows,
        ["model", "accuracy", "invalid_rate", "p50_ms", "p95_ms", "tokens_per_ticket", "cost_per_1k"],
        title="TEST Comparison: SMALL vs LARGE",
    )

    cats = list(test_results[SMALL]["per_category"].keys())
    cat_rows = [
        {
            "category": cat,
            SMALL: test_results[SMALL]["per_category"].get(cat, 0.0),
            LARGE: test_results[LARGE]["per_category"].get(cat, 0.0),
        }
        for cat in cats
    ]
    print()
    print_table(cat_rows, ["category", SMALL, LARGE], title="TEST Accuracy by Category")

    # Rule: cheapest model that reaches >= 0.85 accuracy; if neither does, choose the most accurate
    passing = [m for m in (SMALL, LARGE) if test_results[m]["accuracy"] >= 0.85]
    chosen_model = (
        min(passing, key=lambda m: test_results[m]["cost_per_1k"])
        if passing
        else max((SMALL, LARGE), key=lambda m: test_results[m]["accuracy"])
    )
    print(f"\nCHOSEN_MODEL = {chosen_model}")
    return test_results, chosen_model


if __name__ == "__main__":
    from dataset import load_datasets
    from llm_client import flaky_allm, reset_flaky
    from phase2_data import build_splits
    from phase3_classifier import make_prompts, pick_winner, run_eval

    all_rows, _, agent_set, reserved = load_datasets()
    DEV, TEST, POOL = build_splits(all_rows, reserved, seed=42)
    PROMPTS = make_prompts(POOL)

    # Pick WINNER from DEV (cached once Task 5 has run)
    dev_results = {v: run_eval(DEV, v, SMALL, PROMPTS) for v in PROMPTS}
    WINNER = pick_winner(dev_results)
    print(f"Using WINNER = {WINNER}")

    print("\n=== Task 8b: 32-ticket AGENT_SET evaluation on LARGE ===")
    AGENT_REPORT = evaluate_agent(agent_set, model=AGENT_MODEL)

    print("\n=== Task 9: flaky_allm async demo on DEV[:2] ===")
    reset_flaky()
    flaky_demo = asyncio.run(classify_batch(DEV[:2], WINNER, SMALL, PROMPTS, call=flaky_allm))
    print("flaky_allm results:", [(r["ticket_id"], r["intent"], r["attempts"]) for r in flaky_demo])

    print("\n=== Task 10: SMALL vs LARGE on TEST (one-shot) ===")
    TEST_RESULTS, CHOSEN_MODEL = asyncio.run(compare_models_on_test(TEST, WINNER, PROMPTS))
