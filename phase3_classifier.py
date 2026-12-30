"""Phase 3 (Tasks 3, 4, 5): Pydantic output contract, versioned prompts, and DEV evaluation."""

import json
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dataset import LABELS, norm
from helpers import PRICES, estimate_cost, percentile, print_table
from llm_client import SMALL, llm
from phase1_baseline import LABEL_GUIDE


# --- Task 3: Output contract & parser ---
class TicketLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal[
        "cancel_order",
        "change_order",
        "place_order",
        "track_order",
        "check_refund_policy",
        "get_refund",
        "track_refund",
        "change_shipping_address",
        "set_up_shipping_address",
        "delivery_options",
        "delivery_period",
        "check_cancellation_fee",
        "OTHER",
    ]
    confidence: Literal["high", "low"]
    summary: str = Field(max_length=120)


def parse_label(raw: str) -> TicketLabel | None:
    """Validate raw JSON model output against TicketLabel, stripping optional CoT reasoning."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = dict(data)
            data.pop("reasoning", None)
        return TicketLabel.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


SAMPLE_RAW_ANSWERS = [
    '{"intent": "track_order", "confidence": "high", "summary": "Where is KRT-100200?"}',
    '{"intent": "refund_please", "confidence": "high", "summary": "wants money"}',
    '{"intent": "track_order", "confidence": "high", "summary": "x", "priority": 1}',
    "Sure! The intent is track_order.",
    '{"reasoning": "asks where the parcel is", "intent": "track_order", "confidence": "low", "summary": "parcel"}',
]


def test_parse_label():
    """Run Task 3 checks on the 5 sample raw answers."""
    for i, raw in enumerate(SAMPLE_RAW_ANSWERS, 1):
        print(f"{i} -> {parse_label(raw)}")


# --- Task 4: Versioned prompts & classify() ---
_BASE_ROLE_CONTENT = f"""Role: You label Kartly online-shop customer order-desk messages.
Content: Read the customer message and choose exactly one label from the list below.
{LABEL_GUIDE}
Confidence rule: use "high" only when the intent is clear; use "low" when unsure or ambiguous."""


def build_fewshot_examples(pool_rows) -> str:
    """Pick 1 example per in-scope intent + 3 OTHER examples strictly from POOL."""
    chosen = []
    seen_intents = set()
    other_count = 0
    for row in pool_rows:
        intent = row["intent"]
        if intent == "OTHER":
            if other_count < 3:
                chosen.append(row)
                other_count += 1
        elif intent not in seen_intents:
            chosen.append(row)
            seen_intents.add(intent)
    return "\n".join(f"{r['text']} // {r['intent']}" for r in chosen)


def make_prompts(pool_rows) -> dict[str, str]:
    """Build the 3 versioned prompts (v1-zero, v2-fewshot from POOL, v3-cot) from one base prompt."""
    examples_block = build_fewshot_examples(pool_rows)

    v1_zero = (
        f"{_BASE_ROLE_CONTENT}\n"
        'Output: JSON only, with no extra text, using keys "intent", "confidence" ("high" or "low"), '
        'and "summary" (at most 15 words), e.g. '
        '{"intent": "track_order", "confidence": "high", "summary": "Customer wants delivery status."}'
    )

    v2_fewshot = (
        f"{_BASE_ROLE_CONTENT}\n"
        f"Examples (message // intent):\n{examples_block}\n"
        'Output: JSON only, with no extra text, using keys "intent", "confidence" ("high" or "low"), '
        'and "summary" (at most 15 words), e.g. '
        '{"intent": "track_order", "confidence": "high", "summary": "Customer wants delivery status."}'
    )

    v3_cot = (
        f"{_BASE_ROLE_CONTENT}\n"
        'Output: JSON only, with no extra text. First write one short sentence in a "reasoning" key '
        'explaining which label fits best, then provide "intent", "confidence" ("high" or "low"), '
        'and "summary" (at most 15 words), e.g. '
        '{"reasoning": "The user asks where their parcel is right now.", '
        '"intent": "track_order", "confidence": "high", "summary": "Customer wants delivery status."}'
    )

    return {"v1-zero": v1_zero, "v2-fewshot": v2_fewshot, "v3-cot": v3_cot}


def build_messages(text: str, version: str, prompts: dict[str, str]) -> list[dict]:
    return [
        {"role": "system", "content": prompts[version]},
        {"role": "user", "content": text},
    ]


def classify(text: str, version: str, model: str, prompts: dict[str, str], call=llm, call_id=None) -> dict:
    """Classify a single ticket with strict Pydantic validation and fail-safe human escalation."""
    messages = build_messages(text, version, prompts)
    t0 = time.perf_counter()
    try:
        reply = call(messages, model, call_id=call_id)
    except Exception as err:
        return {
            "intent": "OTHER",
            "confidence": "low",
            "summary": "",
            "valid": False,
            "needs_human": True,
            "decided_by": f"fallback: {type(err).__name__}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    prompt_tokens = reply.get("prompt_tokens", 0)
    completion_tokens = reply.get("completion_tokens", 0)
    latency_ms = reply.get("latency_ms", round((time.perf_counter() - t0) * 1000, 1))

    parsed = parse_label(reply.get("content", ""))
    if parsed is None:
        return {
            "intent": "OTHER",
            "confidence": "low",
            "summary": "",
            "valid": False,
            "needs_human": True,
            "decided_by": "fallback: invalid AI answer",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": latency_ms,
        }

    needs_human = parsed.intent == "OTHER" or parsed.confidence == "low"
    return {
        "intent": parsed.intent,
        "confidence": parsed.confidence,
        "summary": parsed.summary,
        "valid": True,
        "needs_human": needs_human,
        "decided_by": "ai",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
    }


# --- Task 5: Evaluation & scoring ---
def score(rows, preds, model: str) -> dict:
    """Compute aggregate metrics, latency percentiles, cost/1k, per-label recall, and per-category accuracy."""
    n = len(rows)
    hits = sum(1 for r, p in zip(rows, preds) if p["intent"] == r["intent"])
    invalid = sum(1 for p in preds if not p["valid"])
    human = sum(1 for p in preds if p["needs_human"])
    prompt_tokens = sum(p["prompt_tokens"] for p in preds)
    completion_tokens = sum(p["completion_tokens"] for p in preds)
    latencies = [p["latency_ms"] for p in preds]

    price = PRICES[model]
    cost = estimate_cost(prompt_tokens, completion_tokens, price["input"], price["output"])

    recall = {}
    for label in LABELS:
        idx = [i for i, r in enumerate(rows) if r["intent"] == label]
        if idx:
            recall[label] = sum(1 for i in idx if preds[i]["intent"] == label) / len(idx)

    per_category = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["category"] == cat]
        if idx:
            per_category[cat] = sum(1 for i in idx if preds[i]["intent"] == rows[i]["intent"]) / len(idx)

    return {
        "n": n,
        "accuracy": hits / n if n else 0.0,
        "invalid_rate": invalid / n if n else 0.0,
        "needs_human_rate": human / n if n else 0.0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_ticket": (prompt_tokens + completion_tokens) / n if n else 0.0,
        "median_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "cost_per_1k": (cost / n * 1000) if n else 0.0,
        "recall": recall,
        "per_category": per_category,
    }


def run_eval(rows, version: str, model: str, prompts: dict[str, str], call=llm) -> dict:
    """Classify every row with a versioned prompt and return score() plus version and preds."""
    preds = [classify(r["text"], version, model, prompts, call=call, call_id=f"p3:{version}") for r in rows]
    report = score(rows, preds, model)
    report["version"] = version
    report["preds"] = preds
    return report


def pick_winner(dev_results: dict[str, dict]) -> str:
    """Rule: highest DEV accuracy; on a tie, fewer tokens per ticket."""
    return max(dev_results, key=lambda v: (dev_results[v]["accuracy"], -dev_results[v]["tokens_per_ticket"]))


def run_phase3(dev_rows, pool_rows, model: str = SMALL, call=llm):
    """Run Task 3 checks, Task 4 smoke test, and Task 5 full DEV evaluation."""
    print("=== Task 3: parse_label on 5 sample raw answers ===")
    test_parse_label()

    prompts = make_prompts(pool_rows)
    # Guard: ensure no DEV or TEST text leaked into few-shot prompt
    for r in dev_rows:
        assert norm(r["text"]) not in norm(prompts["v2-fewshot"]), f"DEV row {r['ticket_id']} in v2-fewshot!"

    print("\n=== Task 4: Smoke test on DEV[:3] ===")
    for version in prompts:
        print(f"--- {version} ---")
        for row in dev_rows[:3]:
            res = classify(row["text"], version, model, prompts, call=call, call_id=f"p3:smoke:{version}")
            print(
                f"  {row['ticket_id']} gold={row['intent']:24s} pred={res['intent']:24s} "
                f"conf={res['confidence']:4s} tok={res['prompt_tokens'] + res['completion_tokens']} "
                f"lat={res['latency_ms']}ms"
            )

    print("\n=== Task 5: Full DEV evaluation ===")
    dev_results = {v: run_eval(dev_rows, v, model, prompts, call=call) for v in prompts}

    summary_rows = [
        {
            "version": v,
            "accuracy": dev_results[v]["accuracy"],
            "invalid_rate": dev_results[v]["invalid_rate"],
            "needs_human_rate": dev_results[v]["needs_human_rate"],
            "tokens_per_ticket": dev_results[v]["tokens_per_ticket"],
            "median_latency_ms": dev_results[v]["median_latency_ms"],
            "cost_per_1k": dev_results[v]["cost_per_1k"],
        }
        for v in prompts
    ]
    print_table(
        summary_rows,
        ["version", "accuracy", "invalid_rate", "needs_human_rate", "tokens_per_ticket", "median_latency_ms", "cost_per_1k"],
        title="DEV comparison across prompt versions",
    )

    recall_rows = []
    for label in LABELS:
        row = {"label": label}
        for v in prompts:
            row[v] = dev_results[v]["recall"].get(label, 0.0)
        recall_rows.append(row)
    print()
    print_table(recall_rows, ["label", *prompts.keys()], title="Per-label recall on DEV")

    cat_rows = []
    for cat in dev_results[next(iter(prompts))]["per_category"]:
        row = {"category": cat}
        for v in prompts:
            row[v] = dev_results[v]["per_category"].get(cat, 0.0)
        cat_rows.append(row)
    print()
    print_table(cat_rows, ["category", *prompts.keys()], title="Per-category accuracy on DEV")

    winner = pick_winner(dev_results)
    print(f"\nWINNER = {winner}")
    return prompts, dev_results, winner


if __name__ == "__main__":
    from dataset import load_datasets
    from phase2_data import build_splits

    all_rows, _, _, reserved = load_datasets()
    DEV, TEST, POOL = build_splits(all_rows, reserved, seed=42)
    run_phase3(DEV, POOL, model=SMALL)
