import time

from helpers import print_table
from kartly_backend import ORDERS, TODAY
from llm_client import CACHE, LARGE, SMALL, _groq_key
from phase6_api import make_app

START_TIME = time.time()
app = make_app()


def verify_part0(load_hf=False):
    print(f"SMALL = {SMALL}   LARGE = {LARGE}")
    print(f"Groq key configured: {'yes (not printed)' if _groq_key else 'NO — add GROQ_API_KEY to .env'}")
    print(f"cache: {len(CACHE)} saved answers")

    print(f"ORDERS: {len(ORDERS)} orders, TODAY = {TODAY}")
    by_status = {}
    for o in ORDERS.values():
        by_status[o["status"]] = by_status.get(o["status"], 0) + 1
    print("  by status:", by_status)
    for oid in list(ORDERS)[:3]:
        print(" ", oid, ORDERS[oid])

    if load_hf:
        from dataset import load_datasets

        all_rows, sample, agent_set, reserved = load_datasets()
        print(f"ALL_ROWS: {len(all_rows):,} tickets")
        print(f"SAMPLE: {len(sample)} tickets   AGENT_SET: {len(agent_set)} tickets   RESERVED: {len(reserved)} texts")
        gold = {}
        for t in agent_set:
            gold[t["gold_action"]] = gold.get(t["gold_action"], 0) + 1
        print("AGENT_SET gold actions:", gold)
        print_table(sample[:4], ["ticket_id", "intent", "text"], width=70)


if __name__ == "__main__":
    verify_part0(load_hf=False)
