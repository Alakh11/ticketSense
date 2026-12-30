import json

from llm_client import LARGE, SMALL, USAGE
PRICES = {
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}


def estimate_cost(input_tokens, output_tokens, input_price, output_price):
    """Cost = tokens x price per 1M tokens."""
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def tokens_for(call_id_prefix, live_only=False):
    """Add up USAGE rows whose call_id starts with the prefix. live_only=True skips cached answers."""
    rows = [
        u
        for u in USAGE
        if str(u["call_id"] or "").startswith(call_id_prefix) and not (live_only and u["cached"])
    ]
    return {
        "calls": len(rows),
        "prompt_tokens": sum(u["prompt_tokens"] for u in rows),
        "completion_tokens": sum(u["completion_tokens"] for u in rows),
        "tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows),
    }


def percentile(values, p):
    """p-th percentile (0-100) of a list of numbers, nearest-rank method."""
    values = sorted(values)
    if not values:
        return 0.0
    rank = max(1, min(len(values), -(-p * len(values) // 100)))
    return values[rank - 1]


def print_table(rows, columns=None, title=None, width=48):
    """Print a list of dicts as a fixed-width text table."""
    if title:
        print(title)
    if not rows:
        print("(no rows)")
        return
    columns = columns or list(rows[0].keys())

    def fmt(v):
        if isinstance(v, float):
            text = f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"
        else:
            text = str(v)
        return text if len(text) <= width else text[: width - 1] + "…"

    cells = [[fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max([len(str(c))] + [len(row[i]) for row in cells]) for i, c in enumerate(columns)]
    print("  ".join(str(c).ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


LOG_LINES = []
SHOW_LOGS = True


def log_json(**fields):
    """One structured JSON log line. Never put ticket text, names or keys in a log line."""
    line = json.dumps(fields, ensure_ascii=False)
    LOG_LINES.append(line)
    if SHOW_LOGS:
        print(line)


def run_tests(tests):
    """Run test functions (plain asserts, like pytest). Returns (passed, total)."""
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"PASS  {test.__name__}")
        except Exception as err:
            print(f"FAIL  {test.__name__}: {type(err).__name__}: {err}")
    print(f"{passed}/{len(tests)} tests passed")
    return passed, len(tests)


def budget_report():
    """Tokens sent to Groq so far in this session (cache hits excluded), per model."""
    for model in (SMALL, LARGE):
        rows = [u for u in USAGE if u["model"] == model and u["live"] and not u["cached"]]
        used = sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)
        print(f"{model:22s} {len(rows):4d} live calls  {used:>8,} tokens  (free plan: 200,000 per day)")
