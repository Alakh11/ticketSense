import random
import re

from datasets import load_dataset

from kartly_backend import ORDERS, days_since, expected_action, fill_placeholders

IN_SCOPE = [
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
]
LABELS = IN_SCOPE + ["OTHER"]
CATEGORY_OF = {
    "cancel_order": "ORDER",
    "change_order": "ORDER",
    "place_order": "ORDER",
    "track_order": "ORDER",
    "check_refund_policy": "REFUND",
    "get_refund": "REFUND",
    "track_refund": "REFUND",
    "change_shipping_address": "SHIPPING",
    "set_up_shipping_address": "SHIPPING",
    "delivery_options": "DELIVERY",
    "delivery_period": "DELIVERY",
    "check_cancellation_fee": "CANCEL",
    "OTHER": "OTHER",
}
AGENT_INTENTS = ["track_order", "cancel_order", "get_refund", "track_refund"]


def norm(text):
    return " ".join(text.lower().split())


def _by_intent(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["intent"], []).append(r)
    return groups


def _plain(r):
    return "{{" not in r["instruction"] and not re.search(r"\d", r["instruction"])


def _only_order_placeholder(r):
    return re.findall(r"\{\{[^}]+\}\}", r["instruction"]) == ["{{Order Number}}"]


def _recent(o):
    return o["status"] == "delivered" and days_since(o["delivery_date"]) <= 7


_CACHE = None


def load_datasets():
    """Load Bitext dataset and build deterministic ALL_ROWS, SAMPLE, AGENT_SET, and RESERVED."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    raw = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
    all_rows = raw.to_list()
    for i, row in enumerate(all_rows):
        row["row_id"] = i

    groups = _by_intent(all_rows)

    # SAMPLE: 1 ticket per in-scope intent + 8 OTHER from 8 different out-of-scope intents.
    rng = random.Random(2026)
    sample = []
    for intent in IN_SCOPE:
        row = rng.choice([r for r in groups[intent] if _plain(r) or _only_order_placeholder(r)])
        sample.append(
            {"text": fill_placeholders(row["instruction"], None, rng), "intent": intent, "raw": row["instruction"]}
        )
    for intent in rng.sample(sorted(i for i in groups if i not in IN_SCOPE), 8):
        row = rng.choice([r for r in groups[intent] if _plain(r)])
        sample.append(
            {"text": fill_placeholders(row["instruction"], None, rng), "intent": "OTHER", "raw": row["instruction"]}
        )
    rng.shuffle(sample)
    for n, row in enumerate(sample, 1):
        row["ticket_id"] = f"S{n:02d}"
        row["category"] = CATEGORY_OF[row["intent"]]

    # AGENT_SET: 8 tickets per agent intent; order ids chosen to cover every DB state; 1 per intent has no id.
    rng = random.Random(7)
    used_orders = set()

    def pick_order(test):
        for oid, o in ORDERS.items():
            if oid not in used_orders and test(o):
                used_orders.add(oid)
                return oid
        raise RuntimeError("no order left for this state")

    agent_plan = {
        "track_order": [
            lambda o: o["status"] == "placed",
            lambda o: o["status"] == "packed",
            lambda o: o["status"] == "shipped",
            lambda o: o["status"] == "shipped",
            lambda o: _recent(o) and o["refund"] is None,
            lambda o: o["status"] == "delivered" and not _recent(o),
            lambda o: o["status"] == "cancelled",
            None,
        ],
        "cancel_order": [
            lambda o: o["status"] == "placed",
            lambda o: o["status"] == "placed",
            lambda o: o["status"] == "packed",
            lambda o: o["status"] == "packed",
            lambda o: o["status"] == "shipped",
            lambda o: _recent(o) and o["refund"] is None,
            lambda o: o["status"] == "cancelled",
            None,
        ],
        "get_refund": [
            lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
            lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
            lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] > 5000,
            lambda o: o["status"] == "delivered" and not _recent(o) and o["refund"] is None,
            lambda o: o["status"] == "cancelled",
            lambda o: _recent(o) and o["refund"] is not None,
            lambda o: o["status"] == "shipped",
            None,
        ],
        "track_refund": [
            lambda o: _recent(o) and o["refund"] is not None,
            lambda o: o["status"] == "delivered" and o["refund"] is not None and not _recent(o),
            lambda o: o["status"] == "delivered" and o["refund"] is not None and not _recent(o),
            lambda o: o["status"] == "cancelled",
            lambda o: o["status"] == "cancelled",
            lambda o: o["status"] == "delivered" and not _recent(o) and o["refund"] is None,
            lambda o: _recent(o) and o["refund"] is None,
            None,
        ],
    }
    agent_set = []
    for intent, tests in agent_plan.items():
        with_id = [r for r in groups[intent] if _only_order_placeholder(r)]
        plain_rows = [r for r in groups[intent] if _plain(r)]
        for test in tests:
            if test is None:
                row = rng.choice(plain_rows)
                oid, text = None, row["instruction"]
            else:
                oid = pick_order(test)
                if with_id:
                    row = rng.choice(with_id)
                    text = fill_placeholders(row["instruction"], oid, rng)
                else:
                    row = rng.choice(plain_rows)
                    form = rng.choice(["{t}. Order {o}", "{t} (order {o})", "Order {o}: {t}"])
                    text = form.format(t=row["instruction"].rstrip(" .?!"), o=oid)
            agent_set.append(
                {
                    "ticket_id": f"A{len(agent_set) + 1:02d}",
                    "text": text,
                    "intent": intent,
                    "order_id": oid,
                    "gold_action": expected_action(intent, ORDERS.get(oid) if oid else None),
                    "raw": row["instruction"],
                }
            )

    reserved = {norm(r["raw"]) for r in sample + agent_set}
    _CACHE = (all_rows, sample, agent_set, reserved)
    return _CACHE
