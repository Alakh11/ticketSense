
import random

from dataset import CATEGORY_OF, IN_SCOPE, LABELS, load_datasets, norm
from helpers import print_table
from kartly_backend import fill_placeholders


def to_label(bitext_intent: str) -> str:
    """Keep the 12 in-scope intents and map every other Bitext intent to OTHER."""
    return bitext_intent if bitext_intent in IN_SCOPE else "OTHER"


def build_splits(all_rows, reserved, seed: int = 42):
    """Build stratified, duplicate-free, non-overlapping DEV (30), TEST (60), and POOL (30) splits."""
    rng = random.Random(seed)
    seen = set(reserved)
    pools = {label: [] for label in LABELS}

    for row in all_rows:
        key = norm(row["instruction"])
        if key in seen:
            continue
        seen.add(key)
        pools[to_label(row["intent"])].append(row)

    raw_splits = {"DEV": [], "TEST": [], "POOL": []}
    for label in LABELS:
        rows = pools[label]
        rng.shuffle(rows)
        n_dev, n_test, n_pool = (6, 12, 6) if label == "OTHER" else (2, 4, 2)
        raw_splits["DEV"].extend(rows[:n_dev])
        raw_splits["TEST"].extend(rows[n_dev : n_dev + n_test])
        raw_splits["POOL"].extend(rows[n_dev + n_test : n_dev + n_test + n_pool])

    # Verify zero overlap on normalized original instruction text and none in RESERVED
    raw_sets = {name: {norm(r["instruction"]) for r in rows} for name, rows in raw_splits.items()}
    assert not (raw_sets["DEV"] & raw_sets["TEST"]), "Overlap between DEV and TEST!"
    assert not (raw_sets["DEV"] & raw_sets["POOL"]), "Overlap between DEV and POOL!"
    assert not (raw_sets["TEST"] & raw_sets["POOL"]), "Overlap between TEST and POOL!"
    for name, s in raw_sets.items():
        assert not (s & reserved), f"RESERVED row leaked into {name}!"

    splits = {}
    for name, rows in raw_splits.items():
        formatted = []
        for idx, r in enumerate(rows, 1):
            label = to_label(r["intent"])
            formatted.append(
                {
                    "ticket_id": f"{name}-{idx:02d}",
                    "text": fill_placeholders(r["instruction"], None, rng),
                    "intent": label,
                    "category": CATEGORY_OF[label],
                    "bitext_intent": r["intent"],
                }
            )
        splits[name] = formatted

    dev, test, pool = splits["DEV"], splits["TEST"], splits["POOL"]
    assert len(dev) == 30 and len(test) == 60 and len(pool) == 30, (len(dev), len(test), len(pool))
    text_sets = [{norm(r["text"]) for r in s} for s in (dev, test, pool)]
    assert not (text_sets[0] & text_sets[1] or text_sets[0] & text_sets[2] or text_sets[1] & text_sets[2]), "Text overlap!"
    return dev, test, pool


def print_split_summary(dev, test, pool):
    """Print label x split count table and 3 example DEV rows."""
    table = []
    for label in LABELS:
        table.append(
            {
                "label": label,
                "DEV": sum(1 for r in dev if r["intent"] == label),
                "TEST": sum(1 for r in test if r["intent"] == label),
                "POOL": sum(1 for r in pool if r["intent"] == label),
            }
        )
    table.append({"label": "total", "DEV": len(dev), "TEST": len(test), "POOL": len(pool)})
    print_table(table, ["label", "DEV", "TEST", "POOL"], title="Split counts by label")
    print("\n3 example DEV rows:")
    print_table(dev[:3], ["ticket_id", "intent", "category", "text"], width=70)


if __name__ == "__main__":
    all_rows, _, _, reserved = load_datasets()
    DEV, TEST, POOL = build_splits(all_rows, reserved, seed=42)
    print_split_summary(DEV, TEST, POOL)
