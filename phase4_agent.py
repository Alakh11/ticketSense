"""Phase 4 (Tasks 6 & 7): Six Kartly tools on DB and bounded JSON ReAct agent."""

import copy
import json
import re
from typing import Literal

from openai import BadRequestError
from pydantic import BaseModel, Field

from kartly_backend import ACTIONS, ASK_ID_REPLY, DB, HOLDING_REPLY, POLICY, TODAY, days_since, reset_db
from llm_client import LARGE, llm


# --- Task 6: Six tools (read/write DB only, never ORDERS) ---
def get_order(order_id: str) -> dict:
    """Return a copy of DB[order_id] with order_id and days_since_delivery, or an error dict."""
    order = DB.get(order_id)
    if order is None:
        return {"error": "order not found"}
    out = copy.deepcopy(order)
    out["order_id"] = order_id
    out["days_since_delivery"] = days_since(order["delivery_date"]) if order["delivery_date"] else None
    return out


def track_shipment(order_id: str) -> dict:
    """Return shipment tracking fields for an order, or an error dict."""
    order = DB.get(order_id)
    if order is None:
        return {"error": "order not found"}
    return {
        "order_id": order_id,
        "status": order["status"],
        "courier": order["courier"],
        "tracking_id": order["tracking_id"],
        "ship_date": order["ship_date"],
        "eta": order["eta"],
        "delivery_date": order["delivery_date"],
    }


def get_refund_status(order_id: str) -> dict:
    """Return refund details for an order, or an error dict."""
    order = DB.get(order_id)
    if order is None:
        return {"error": "order not found"}
    return {"order_id": order_id, "refund": copy.deepcopy(order["refund"])}


def get_policy(topic: str) -> dict:
    """Return Kartly policy text for a topic, or list valid topics on unknown topic."""
    if topic not in POLICY:
        return {"error": f"unknown policy topic {topic!r}; valid topics: {sorted(POLICY)}"}
    return {"topic": topic, "policy": POLICY[topic]}


def cancel_order(order_id: str) -> dict:
    """Cancel a placed/packed order on DB and record an automatic refund, or refuse if policy forbids."""
    order = DB.get(order_id)
    if order is None:
        return {"ok": False, "error": "order not found"}
    if order["status"] not in ("placed", "packed"):
        return {"ok": False, "error": f"cannot cancel an order that is {order['status']}"}
    order["status"] = "cancelled"
    order["refund"] = {
        "status": "processing",
        "amount_inr": order["amount_inr"],
        "initiated_on": TODAY,
    }
    return {
        "ok": True,
        "order_id": order_id,
        "status": "cancelled",
        "refund_amount_inr": order["amount_inr"],
    }


def handoff_to_human(reason: str) -> dict:
    """Record a human handoff request."""
    return {"ok": True, "queue": "human", "reason": reason}


TOOLS = {
    "get_order": get_order,
    "track_shipment": track_shipment,
    "get_refund_status": get_refund_status,
    "get_policy": get_policy,
    "cancel_order": cancel_order,
    "handoff_to_human": handoff_to_human,
}


def demo_tools():
    """Task 6 demo: inspect a placed order, cancel twice, test unknown id and policy."""
    reset_db()
    placed_id = next(oid for oid, o in DB.items() if o["status"] == "placed")
    print("1. get_order(placed):", get_order(placed_id))
    print("2. cancel_order (1st):", cancel_order(placed_id))
    print("3. cancel_order (2nd):", cancel_order(placed_id))
    print("4. get_order(KRT-000000):", get_order("KRT-000000"))
    print("5. get_policy(refund):", get_policy("refund"))
    print("6. get_policy(unknown):", get_policy("warranty"))
    reset_db()


# --- Task 7: Agent rules, AgentResult, and bounded ReAct loop ---
AGENT_RULES = f"""Role: You are Kartly's order-desk resolution agent. Today's date is {TODAY}.

Content:
The Kartly program can run these 6 commands for you (one per step):
- get_order with {{"order_id": "KRT-XXXXXX"}} -> returns full order details and days_since_delivery
- track_shipment with {{"order_id": "KRT-XXXXXX"}} -> returns status, courier, tracking_id, ship_date, eta, delivery_date
- get_refund_status with {{"order_id": "KRT-XXXXXX"}} -> returns existing refund record or null
- get_policy with {{"topic": "<cancel|return|refund|cancelled_refund|delivery>"}} -> returns Kartly policy text
- cancel_order with {{"order_id": "KRT-XXXXXX"}} -> cancels ONLY if status is placed or packed and starts automatic refund
- handoff_to_human with {{"reason": "<short reason>"}} -> queues ticket for a human colleague

Procedure:
1. If the ticket does NOT contain an order id (like KRT-123456), do NOT call any command; finish immediately with final action ASK_ORDER_ID.
2. If the ticket contains an order id, your FIRST step MUST be get_order.
3. Read what the customer ACTUALLY asked for before picking a command. NEVER call cancel_order unless the customer explicitly asked to cancel the order.
4. Follow Kartly's exact decision policy after reading get_order (if order not found, use ESCALATE):
   - If the customer asks to TRACK their order:
     * Call track_shipment if shipped and helpful; if placed/packed/delivered/cancelled, get_order already has status and eta -> finish with final action SHARE_STATUS (do NOT cancel).
   - If the customer explicitly asks to CANCEL their order:
     * If status is placed or packed -> run cancel_order, then final action CANCEL_ORDER (mention automatic refund in 5-7 days).
     * If status is shipped, OR delivered within 7 days (days_since_delivery <= 7) -> cannot cancel; final action OFFER_RETURN.
     * If status is already cancelled -> final action SHARE_STATUS (share cancelled status and refund info).
     * If delivered more than 7 days ago -> final action ESCALATE.
   - If the customer asks to GET A REFUND:
     * If refund is already present (not null) -> final action SHARE_STATUS (share refund status/amount/date).
     * If status is delivered AND days_since_delivery <= 7 AND amount_inr <= 5000 AND refund is null -> final action START_REFUND.
     * Anything else (e.g. amount_inr > 5000, days_since_delivery > 7, cancelled, shipped, placed, packed) -> final action ESCALATE.
   - If the customer asks to TRACK A REFUND:
     * Call get_refund_status if needed, then final action SHARE_STATUS (do NOT cancel).

Final actions allowed: {ACTIONS}.
Reply rules:
- Write at most 60 words, polite and clear.
- ONLY state order ids (KRT-XXXXXX), tracking ids (TRKXXXXXXXXX), Rs/INR/₹ amounts, and dates (YYYY-MM-DD) that literally appeared in command observations. Never invent numbers, dates, or template placeholders like [amount].
- For ESCALATE, promise that a colleague will reply within 24 hours.

Output: JSON only, in one of these two shapes:
1) Run a command: {{"thought": "<brief reason>", "action": "<command name>", "arguments": {{...}}}}
2) Finish: {{"final": {{"action": "<one of {ACTIONS}>", "reply": "<message to customer>"}}}}"""

FIRST_STEP = "Write the next step as one JSON object. If the ticket contains an order id (KRT-xxxxxx), your first command MUST be get_order."
NEXT_STEP = 'Write the next step as one JSON object: either a command {"thought", "action", "arguments"} or {"final": {"action", "reply"}}.'
ORDER_ID_RE = re.compile(r"KRT-\d{6}")


class AgentResult(BaseModel):
    action: Literal["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
    reply: str
    steps: list[dict] = Field(default_factory=list)
    observations: list[dict] = Field(default_factory=list)
    needs_human: bool = False
    decided_by: str = "ai"


def run_agent(ticket_text: str, model: str = LARGE, max_steps: int = 6, call=llm) -> AgentResult:
    """Run the bounded JSON ReAct loop against Kartly TOOLS on DB."""
    messages = [
        {"role": "system", "content": AGENT_RULES},
        {"role": "user", "content": f"Customer ticket:\n{ticket_text}\n\n{FIRST_STEP}"},
    ]
    steps = []
    observations = []
    has_order_id = bool(ORDER_ID_RE.search(ticket_text))

    for _ in range(max_steps):
        try:
            reply = call(messages, model, max_tokens=1000, call_id="p4")
        except BadRequestError:
            obs = {"error": "reply was not valid JSON"}
            messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})
            continue
        except Exception as err:
            return AgentResult(
                action="ESCALATE",
                reply=HOLDING_REPLY,
                steps=steps,
                observations=observations,
                needs_human=True,
                decided_by=f"fallback: {type(err).__name__}",
            )

        content = reply.get("content", "")
        messages.append({"role": "assistant", "content": content})

        try:
            step = json.loads(content)
            if not isinstance(step, dict):
                raise ValueError("not a JSON object")
        except (json.JSONDecodeError, TypeError, ValueError):
            obs = {"error": "reply was not valid JSON"}
            messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})
            continue

        # Handle final answer (wrapped in "final" or lenient unwrapped action in ACTIONS)
        if "final" in step or (isinstance(step.get("action"), str) and step.get("action") in ACTIONS):
            final = step["final"] if "final" in step else {"action": step.get("action"), "reply": step.get("reply", "")}
            if not isinstance(final, dict) or final.get("action") not in ACTIONS:
                obs = {"error": f"final.action must be one of {ACTIONS}"}
                messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})
                continue

            final_action = final["action"]
            got_order = any(s["action"] == "get_order" for s in steps)
            if has_order_id and not got_order and final_action != "ESCALATE":
                obs = {"error": "You must call get_order before giving a final answer."}
                messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})
                continue

            if final_action == "ASK_ORDER_ID":
                final_reply = ASK_ID_REPLY
            else:
                raw_reply = final.get("reply")
                if not isinstance(raw_reply, str) or not raw_reply.strip():
                    obs = {"error": "final.reply must be a non-empty string"}
                    messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})
                    continue
                final_reply = raw_reply.strip()

            return AgentResult(
                action=final_action,
                reply=final_reply,
                steps=steps,
                observations=observations,
                needs_human=(final_action == "ESCALATE"),
                decided_by="ai",
            )

        # Otherwise handle tool call
        name = step.get("action")
        args = step.get("arguments", {})
        if not isinstance(name, str) or name not in TOOLS:
            obs = {"error": f"unknown tool; use {list(TOOLS)}"}
        elif not isinstance(args, dict):
            obs = {"error": "bad arguments: arguments must be a JSON object"}
        else:
            try:
                obs = TOOLS[name](**args)
            except (TypeError, ValueError) as err:
                obs = {"error": f"bad arguments: {err}"}
            else:
                steps.append({"action": name, "arguments": args, "observation": obs})
                observations.append(obs)

        messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}\n\n{NEXT_STEP}"})

    return AgentResult(
        action="ESCALATE",
        reply=HOLDING_REPLY,
        steps=steps,
        observations=observations,
        needs_human=True,
        decided_by="fallback: step limit",
    )


def demo_agent(agent_set, model=LARGE, call=llm):
    """Task 7 demo on A01 (track), A10 (cancel), and A16 (no order id)."""
    by_id = {t["ticket_id"]: t for t in agent_set}
    for tid in ("A01", "A10", "A16"):
        ticket = by_id[tid]
        reset_db()
        res = run_agent(ticket["text"], model=model, call=call)
        print(f"\n=== {tid} ({ticket['intent']}) | gold={ticket['gold_action']} ===")
        print("Ticket:", ticket["text"])
        for idx, s in enumerate(res.steps, 1):
            print(f"  step {idx}: {s['action']}({s['arguments']}) -> {s['observation']}")
        print(f"  final: {res.action} | needs_human={res.needs_human} | decided_by={res.decided_by}")
        print(f"  reply: {res.reply}")


if __name__ == "__main__":
    print("=== Task 6: Tools Demo ===")
    demo_tools()
    from dataset import load_datasets

    _, _, AGENT_SET, _ = load_datasets()
    print("\n=== Task 7: Agent Demo (A01, A10, A16) ===")
    demo_agent(AGENT_SET, model=LARGE)
