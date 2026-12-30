"""Phase 1 (Task 1): Zero-shot baseline classifier and cost measurement."""

import json

from dataset import LABELS
from helpers import PRICES, estimate_cost, tokens_for
from llm_client import SMALL, llm

LABEL_GUIDE = """- cancel_order: cancel an existing order
- change_order: modify items, quantity, or details of an existing order (not shipping address)
- place_order: buy an item or place a new order
- track_order: check where an existing order is, its delivery status, tracking, or arrival date
- check_refund_policy: ask about refund rules, eligibility, or refund conditions
- get_refund: request money back or ask to initiate a refund
- track_refund: check the status or progress of an existing refund
- change_shipping_address: update or change the delivery address for an existing order or account
- set_up_shipping_address: add or set up a new shipping/delivery address
- delivery_options: ask what shipping or delivery methods/speeds are available
- delivery_period: ask how long delivery generally takes (general timeframe, not tracking a specific order)
- check_cancellation_fee: ask whether cancelling an order has a fee or penalty
- OTHER: anything else outside these 12 order-desk intents (invoices, payments, complaints, account, greetings)"""

RULES_V1 = f"""Role: You label Kartly online-shop customer order-desk messages.
Content: Read the customer message and choose exactly one label from the list below.
{LABEL_GUIDE}
Output: JSON only, with no extra text, in this exact format: {{"intent": "<label>"}}"""


def classify_v1(text: str, call=llm) -> str:
    """Zero-shot intent classifier. Falls back to OTHER on invalid JSON or unknown labels."""
    messages = [
        {"role": "system", "content": RULES_V1},
        {"role": "user", "content": text},
    ]
    reply = call(messages, SMALL, call_id="p1")
    try:
        data = json.loads(reply["content"])
        intent = data["intent"] if isinstance(data, dict) else "OTHER"
    except (json.JSONDecodeError, KeyError, TypeError):
        intent = "OTHER"
    return intent if intent in LABELS else "OTHER"


def run_baseline(sample_rows, call=llm):
    """Run Task 1 baseline across SAMPLE and print per-ticket results, accuracy, tokens, and $/1k."""
    hits = 0
    for row in sample_rows:
        pred = classify_v1(row["text"], call=call)
        ok = pred == row["intent"]
        hits += int(ok)
        mark = "✓" if ok else "✗"
        print(f"{row['ticket_id']}  gold={row['intent']:24s} pred={pred:24s} {mark}")

    acc = hits / len(sample_rows)
    t = tokens_for("p1")
    p = PRICES[SMALL]
    cost = estimate_cost(t["prompt_tokens"], t["completion_tokens"], p["input"], p["output"])
    cost_per_1k = (cost / max(t["calls"], 1)) * 1000
    print(f"accuracy: {acc:.2f} ({hits}/{len(sample_rows)})")
    print(f"tokens: {t['tokens']:,} (prompt {t['prompt_tokens']:,} + completion {t['completion_tokens']:,}) for {t['calls']} calls")
    print(f"estimated cost per 1,000 tickets on {SMALL}: ${cost_per_1k:.2f}")
    return {"accuracy": acc, "hits": hits, "total": len(sample_rows), "tokens": t, "cost_per_1k": cost_per_1k}


if __name__ == "__main__":
    from dataset import load_datasets

    _, sample, _, _ = load_datasets()
    run_baseline(sample)
