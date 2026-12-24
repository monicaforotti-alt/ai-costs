import argparse
import json
import sys
from dataclasses import dataclass, asdict
from typing import Optional

M = 1_000_000
PRICES_COLLECTED = "16 Dec 2026"


# --- Price table: USD per 1M tokens -----------------------------------------
@dataclass(frozen=True)
class Price:
    provider: str
    input: float          # uncached input
    cached_input: float   # cache read
    output: float
    batch_input: float
    batch_output: float


PRICES: dict[str, Price] = {
    "gpt-6.3-astra":     Price("OpenAI",     8.00, 0.40,  40.00, 4.00, 20.00),
    "gpt-6.2-sol":       Price("OpenAI",     2.00, 0.10,  10.00, 1.00,  5.00),
    "gpt-6.1-terra":     Price("OpenAI",     1.00, 0.05,   5.00, 0.50,  2.50),
    "gpt-6-luna":        Price("OpenAI",     0.10, 0.01,   0.50, 0.05,  0.25),
    "claude-fable-5.2":  Price("Anthropic",  8.00, 0.20,  40.00, 4.00, 20.00),
    "claude-opus-5.5":   Price("Anthropic",  4.00, 0.20,  20.00, 2.00, 10.00),
    "claude-sonnet-5.5": Price("Anthropic",  2.00, 0.10,  10.00, 1.00,  5.00),
    "claude-haiku-5.5":  Price("Anthropic",  0.10, 0.01,   0.50, 0.05,  0.25),
    "gemini-4-carbon":   Price("Google",     4.00, 0.20,  20.00, 2.00, 10.00),
    "gemini-4-neon":     Price("Google",     3.00, 0.15,  15.00, 1.50,  7.50),
    "gemini-4-hydrogen": Price("Google",     1.50, 0.075,  7.50, 0.75,  3.75),
}
# Caveat: claude-haiku-5.5 rates apply to prompts up to 100k tokens.
# Batch rates are the vendors' published batch rates (roughly 50% of standard).


# --- Workload definition ----------------------------------------------------
@dataclass
class Workload:
    name: str
    model: str
    requests_per_day: int
    input_tokens: int
    output_tokens: int
    cache_hit_rate: float = 0.0
    calls_per_request: float = 1.0
    batch: bool = False
    cheaper_model: Optional[str] = None


SAMPLE_SCENARIO = {
    "days_per_month": 30,
    "workloads": [
        {
            "name": "Support chatbot",
            "model": "claude-sonnet-5.5",
            "requests_per_day": 25000,
            "input_tokens": 6000,
            "output_tokens": 350,
            "cache_hit_rate": 0.6,
            "calls_per_request": 1.0,
            "cheaper_model": "claude-haiku-5.5",
        },
        {
            "name": "RAG answer bot",
            "model": "gpt-6.2-sol",
            "requests_per_day": 9000,
            "input_tokens": 14000,
            "output_tokens": 500,
            "cache_hit_rate": 0.3,
            "calls_per_request": 1.0,
            "cheaper_model": "gpt-6.1-terra",
        },
        {
            "name": "Code review agent",
            "model": "claude-opus-5.5",
            "requests_per_day": 1200,
            "input_tokens": 22000,
            "output_tokens": 1800,
            "cache_hit_rate": 0.2,
            "calls_per_request": 4.0,
            "cheaper_model": "claude-sonnet-5.5",
        },
        {
            "name": "Nightly doc tagging",
            "model": "gemini-4-hydrogen",
            "requests_per_day": 40000,
            "input_tokens": 3000,
            "output_tokens": 120,
            "cache_hit_rate": 0.0,
            "calls_per_request": 1.0,
            "batch": True,
        },
    ],
}


# --- Cost math --------------------------------------------------------------
def call_cost(price: Price, in_tok: float, out_tok: float,
              cache_hit: float, batch: bool) -> float:
    """USD cost of one model call."""
    cached = in_tok * cache_hit
    fresh = in_tok - cached
    if batch:
        # batch rates are already the discounted rates; the cache-read rate is
        # assumed to scale with the same ~50% discount
        return (fresh * price.batch_input
                + cached * price.cached_input * 0.5
                + out_tok * price.batch_output) / M
    return (fresh * price.input
            + cached * price.cached_input
            + out_tok * price.output) / M


def monthly_cost(w: Workload, days: int, *, model: Optional[str] = None,
                 in_tok: Optional[float] = None, out_tok: Optional[float] = None,
                 cache_hit: Optional[float] = None,
                 batch: Optional[bool] = None) -> float:
    price = PRICES[model or w.model]
    cost_per_call = call_cost(
        price,
        w.input_tokens if in_tok is None else in_tok,
        w.output_tokens if out_tok is None else out_tok,
        w.cache_hit_rate if cache_hit is None else cache_hit,
        w.batch if batch is None else batch,
    )
    return cost_per_call * w.calls_per_request * w.requests_per_day * days


# --- Scenario loading -------------------------------------------------------
def load_workload(raw: dict) -> Workload:
    missing = [k for k in ("name", "model", "requests_per_day",
                           "input_tokens", "output_tokens") if k not in raw]
    if missing:
        raise ValueError(f"workload {raw.get('name', '?')!r} is missing: {', '.join(missing)}")

    model = raw["model"]
    if model not in PRICES:
        raise ValueError(f"unknown model {model!r}. Try --list-models")

    cheaper = raw.get("cheaper_model")
    if cheaper is not None and cheaper not in PRICES:
        raise ValueError(f"unknown cheaper_model {cheaper!r} in {raw['name']!r}")

    hit = float(raw.get("cache_hit_rate", 0.0))
    if not 0.0 <= hit <= 1.0:
        raise ValueError(f"cache_hit_rate must be 0..1 in {raw['name']!r}")

    return Workload(
        name=raw["name"],
        model=model,
        requests_per_day=int(raw["requests_per_day"]),
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        cache_hit_rate=hit,
        calls_per_request=float(raw.get("calls_per_request", 1.0)),
        batch=bool(raw.get("batch", False)),
        cheaper_model=cheaper,
    )


def load_scenario(path: Optional[str]) -> dict:
    if path is None:
        return SAMPLE_SCENARIO
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --- Levers -----------------------------------------------------------------
def compute_levers(w: Workload, days: int, cache_target: float,
                   trim_pct: float) -> dict[str, float]:
    """Estimated monthly saving for each lever, measured against the baseline."""
    base = monthly_cost(w, days)
    levers: dict[str, float] = {}
    levers[f"Prompt caching -> {cache_target:.0%} hit rate"] = (
        base - monthly_cost(w, days, cache_hit=max(w.cache_hit_rate, cache_target)))
    levers[f"Trim input prompt by {trim_pct:.0%}"] = (
        base - monthly_cost(w, days, in_tok=w.input_tokens * (1 - trim_pct)))
    if not w.batch:
        levers["Move eligible traffic to Batch API"] = (
            base - monthly_cost(w, days, batch=True))
    if w.cheaper_model:
        levers[f"Downgrade model to {w.cheaper_model}"] = (
            base - monthly_cost(w, days, model=w.cheaper_model))
    return levers


def optimistic_cost(w: Workload, days: int, cache_target: float,
                    trim_pct: float) -> float:
    """Trim + caching applied, same model (no downgrade, no batch)."""
    return monthly_cost(
        w, days,
        in_tok=w.input_tokens * (1 - trim_pct),
        cache_hit=max(w.cache_hit_rate, cache_target),
    )


# --- Reporting --------------------------------------------------------------
def render_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def line(cells):
        return "  ".join(
            str(c).ljust(w) if i == 0 else str(c).rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths))
        )

    out = [line(headers), "  ".join("-" * w for w in widths)]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


def money(x: float) -> str:
    return f"${x:,.0f}"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Estimate monthly LLM API spend and the savings from common FinOps levers.")
    ap.add_argument("scenario", nargs="?", help="JSON scenario file (default: built-in sample)")
    ap.add_argument("--days", type=int, default=None, help="days per month (default 30)")
    ap.add_argument("--cache-hit", type=float, default=0.80,
                    help="cache hit rate assumed for the caching lever (default 0.80)")
    ap.add_argument("--trim-pct", type=float, default=0.30,
                    help="fraction of input tokens removed by the trimming lever (default 0.30)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--list-models", action="store_true", help="print the price table and exit")
    args = ap.parse_args(argv)

    if args.list_models:
        rows = [[name, p.provider, f"{p.input:.2f}", f"{p.cached_input:.2f}",
                 f"{p.output:.2f}", f"{p.batch_input:.2f}"] for name, p in PRICES.items()]
        print(render_table(
            ["model", "provider", "/1M in", "/1M cached in", "/1M out", "/1M batch in"], rows))
        print(f"\nUSD per 1M tokens, collected {PRICES_COLLECTED}. Edit PRICES to update.")
        return 0

    for label, val in (("--cache-hit", args.cache_hit), ("--trim-pct", args.trim_pct)):
        if not 0.0 <= val <= 1.0:
            ap.error(f"{label} must be between 0 and 1")

    try:
        data = load_scenario(args.scenario)
        workloads = [load_workload(w) for w in data["workloads"]]
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not workloads:
        print("error: scenario has no workloads", file=sys.stderr)
        return 2

    days = args.days or int(data.get("days_per_month", 30))
    if days <= 0:
        print("error: days must be positive", file=sys.stderr)
        return 2

    results = []
    for w in workloads:
        cost = monthly_cost(w, days)
        calls = w.calls_per_request * w.requests_per_day * days
        results.append({
            "workload": w,
            "monthly_usd": cost,
            "calls_per_month": calls,
            "input_tokens_month": calls * w.input_tokens,
            "output_tokens_month": calls * w.output_tokens,
        })

    total = sum(r["monthly_usd"] for r in results)

    # ---- JSON path ----
    if args.json:
        payload = {
            "days_per_month": days,
            "prices_collected": PRICES_COLLECTED,
            "total_monthly_usd": round(total, 2),
            "total_annual_usd": round(total * 12, 2),
            "workloads": [
                {
                    **{k: v for k, v in asdict(r["workload"]).items()},
                    "monthly_usd": round(r["monthly_usd"], 2),
                    "share": round(r["monthly_usd"] / total, 4) if total else 0.0,
                    "calls_per_month": round(r["calls_per_month"]),
                }
                for r in results
            ],
            "levers": {
                w.name: {k: round(v, 2) for k, v in
                         compute_levers(w, days, args.cache_hit, args.trim_pct).items()}
                for w in workloads
            },
            "optimized_monthly_usd": round(
                sum(optimistic_cost(w, days, args.cache_hit, args.trim_pct) for w in workloads), 2),
        }
        print(json.dumps(payload, indent=2))
        return 0

    # ---- Human-readable report ----
    print("=" * 78)
    print("AI COST SIMULATOR — monthly estimate")
    print(f"days/month: {days}   prices collected: {PRICES_COLLECTED}   workloads: {len(workloads)}")
    print("=" * 78)

    rows = [[
        r["workload"].name,
        r["workload"].model,
        f"{r['calls_per_month']:,.0f}",
        f"{r['input_tokens_month'] / M:,.1f}M",
        f"{r['output_tokens_month'] / M:,.1f}M",
        money(r["monthly_usd"]),
        f"{r['monthly_usd'] / total:>5.1%}" if total else "-",
    ] for r in results]
    rows.append(["TOTAL", "", "", "", "", money(total), "100.0%"])
    print(render_table(
        ["workload", "model", "calls/mo", "in tokens", "out tokens", "$/month", "share"],
        rows))

    top = max(results, key=lambda r: r["monthly_usd"])
    print(f"\nBiggest driver: {top['workload'].name} "
          f"({money(top['monthly_usd'])}/mo, {top['monthly_usd'] / total:.0%} of spend)")
    print(f"Annual run-rate: {money(total * 12)}")

    print("\n" + "-" * 78)
    print("SAVINGS LEVERS (each measured alone against the baseline)")
    print("-" * 78)

    lever_totals: dict[str, float] = {}
    for w in workloads:
        base = monthly_cost(w, days)
        for lever, saving in compute_levers(w, days, args.cache_hit, args.trim_pct).items():
            if saving <= 0:
                continue
            lever_totals[lever] = lever_totals.get(lever, 0.0) + saving
            pct = saving / base if base else 0.0
            print(f"  {money(saving):>10}  ({pct:>4.0%} of this workload)   {w.name}: {lever}")

    if lever_totals:
        print("\n  Totals by lever:")
        for lever, saving in sorted(lever_totals.items(), key=lambda kv: -kv[1]):
            print(f"    {money(saving):>10} /mo   {saving / total:>4.0%} of total — {lever}")

    optimized = sum(optimistic_cost(w, days, args.cache_hit, args.trim_pct) for w in workloads)
    saved = total - optimized
    print("\n" + "-" * 78)
    print(f"COMBINED (prompt trimming + caching, same models)")
    print(f"  baseline  {money(total):>10} /mo")
    print(f"  optimized {money(optimized):>10} /mo   (save {money(saved)}/mo, "
          f"{saved / total:.0%}, {money(saved * 12)}/yr)")
    print("-" * 78)
    print("Note: these are estimates from list prices and assumed token counts.")
    print("Validate token counts against real usage data before committing a budget.")
    return 0


# ---------------------------------------------------------------------------
# Jupyter-friendly entry point
# ---------------------------------------------------------------------------
# Just call main() or main([...]) from a cell.
# Examples:
#   main()
#   main(["--list-models"])
#   main(["--json"])
#   main(["--days", "22", "--cache-hit", "0.9"])
#   main(["path/to/scenario.json"])
#
# When you later turn this into a script, replace the block below with:
#   if __name__ == "__main__":
#       raise SystemExit(main())

if __name__ == "__main__":
    # Detect Jupyter so kernel flags (-f etc.) don't break argparse
    if "ipykernel" in sys.modules or "IPython" in sys.modules:
        raise SystemExit(main([]))
    raise SystemExit(main())
