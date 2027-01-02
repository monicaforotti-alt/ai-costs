#!/usr/bin/env python3
"""AI cost calculator.

Usage:
    python ai_cost_calculator.py                 # example values
    python ai_cost_calculator.py config.json     # override any value
    python ai_cost_calculator.py --template      # print a config template
"""
import json
import math
import sys

# All values are illustrative assumptions: replace them with your own.
DEFAULTS = {
    "currency": "CHF",
    # 1. Use case
    "use_case": "Support ticket assistant",
    "users": 50,
    "annual_benefit": 250_000,       # at year-1 volume
    # 2. Volume
    "requests_per_month": 40_000,
    "input_tokens": 3_000,           # per request
    "output_tokens": 500,
    "seats": 50,
    "annual_growth": 0.20,
    # 3. Delivery model: "api", "saas" or "self_hosted"
    "model": "api",
    # 4. Usage prices
    "input_price_per_million": 3.0,
    "output_price_per_million": 15.0,
    "seat_price_month": 30.0,
    "gpu_hours_month": 730,
    "gpu_hourly_rate": 2.5,
    "hardware_cost": 0,              # amortised if > 0 (replaces GPU rental)
    "amortisation_months": 36,
    "power_month": 0,
    # 5. One-off costs
    "one_off": {"data_preparation": 20_000, "integration": 15_000,
                "development": 30_000, "security_legal": 8_000,
                "training": 7_000},
    # 6. Recurring costs (per month, besides usage)
    "recurring_month": {"infrastructure": 800, "monitoring": 300,
                        "maintenance": 1_500, "support": 500,
                        "human_review": 2_000, "compliance": 250},
    # 7. TCO
    "years": 3,
    "contingency": 0.20,
    # 8. Outcomes (e.g. tickets resolved)
    "outcomes_per_month": 8_000,
    # 9. Pilot actuals (monthly), and alert threshold
    "pilot_actuals": {},             # e.g. {"requests_per_month": 52000}
    "alert_threshold": 0.15,
}


def load_config(path=None):
    cfg = json.loads(json.dumps(DEFAULTS))  # deep copy
    if path:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        unknown = set(user) - set(cfg)
        if unknown:
            sys.exit(f"Unknown settings: {', '.join(sorted(unknown))}")
        cfg.update(user)
    if cfg["model"] not in ("api", "saas", "self_hosted"):
        sys.exit('model must be "api", "saas" or "self_hosted"')
    validate(cfg)
    return cfg


def validate(cfg):
    """Stop on negative, non-numeric or out-of-range settings."""
    for key, default in DEFAULTS.items():
        value = cfg[key]
        if isinstance(default, (int, float)):
            items = {key: value}
        elif key in ("one_off", "recurring_month", "pilot_actuals"):
            if not isinstance(value, dict):
                sys.exit(f"{key} must be a group of name/value pairs")
            items = {f"{key}.{k}": v for k, v in value.items()}
        else:
            continue
        for name, v in items.items():
            minimum = -0.99 if name == "annual_growth" else 0
            if (isinstance(v, bool) or not isinstance(v, (int, float))
                    or v < minimum):
                sys.exit(f"{name} must be a number >= {minimum}")
    if not isinstance(cfg["years"], int) or cfg["years"] < 1:
        sys.exit("years must be a whole number >= 1")
    if cfg["amortisation_months"] <= 0:
        sys.exit("amortisation_months must be greater than 0")


def monthly_usage(c, growth=1.0):
    """Monthly usage cost; growth scales volume relative to year 1."""
    if c["model"] == "api":
        per_request = (c["input_tokens"] * c["input_price_per_million"]
                       + c["output_tokens"] * c["output_price_per_million"]) / 1e6
        return c["requests_per_month"] * growth * per_request
    if c["model"] == "saas":
        return math.ceil(c["seats"] * growth) * c["seat_price_month"]
    # Self-hosted: capacity grows with volume
    if c["hardware_cost"] > 0:
        base = c["hardware_cost"] / c["amortisation_months"]
    else:
        base = c["gpu_hours_month"] * c["gpu_hourly_rate"]
    return (base + c["power_month"]) * growth


def calculate(c):
    one_off = sum(c["one_off"].values())
    recurring = sum(c["recurring_month"].values())
    buffer = 1 + c["contingency"]
    years = []
    cumulative = -one_off * buffer
    payback = None
    month = 0
    for y in range(c["years"]):
        growth = (1 + c["annual_growth"]) ** y
        usage = monthly_usage(c, growth) * 12
        fixed = recurring * 12
        first = one_off if y == 0 else 0
        cost = (usage + fixed + first) * buffer
        benefit = c["annual_benefit"] * growth
        years.append({"year": y + 1, "one_off": first, "usage": usage,
                      "recurring": fixed, "total": cost, "benefit": benefit})
        net_month = (benefit - (usage + fixed) * buffer) / 12
        for _ in range(12):
            month += 1
            cumulative += net_month
            if payback is None and cumulative >= 0:
                payback = month
    tco = sum(r["total"] for r in years)
    benefit = sum(r["benefit"] for r in years)
    outcomes = sum(c["outcomes_per_month"] * 12 * (1 + c["annual_growth"]) ** y
                   for y in range(c["years"]))
    return {"years": years, "tco": tco, "benefit": benefit,
            "roi": (benefit - tco) / tco if tco else None,
            "cost_per_outcome": tco / outcomes if outcomes else None,
            "payback": payback}


def track(c):
    """Step 9: compare pilot actuals with the assumptions."""
    alerts = []
    for key, actual in c["pilot_actuals"].items():
        planned = c.get(key)
        if not isinstance(planned, (int, float)) or not planned:
            alerts.append(f"{key}: no numeric estimate to compare with")
            continue
        diff = (actual - planned) / planned
        status = "ALERT" if abs(diff) > c["alert_threshold"] else "ok"
        alerts.append(f"{key}: planned {planned:,}, actual {actual:,} "
                      f"({diff:+.0%}) {status}")
    return alerts


def compare_costs(c):
    """Budget vs actual in money: recalculate with the measured values."""
    actual = {k: v for k, v in c["pilot_actuals"].items()
              if isinstance(c.get(k), (int, float))}
    if not actual:
        return []
    a = {**c, **actual}
    fixed = sum(c["recurring_month"].values())
    return [("Usage cost / month", monthly_usage(c), monthly_usage(a)),
            ("Run cost / month", monthly_usage(c) + fixed,
             monthly_usage(a) + fixed),
            (f"TCO ({c['years']} years)", calculate(c)["tco"],
             calculate(a)["tco"])]


def report(c, r):
    cur = c["currency"]
    print(f"\nUse case: {c['use_case']} | {c['users']} users | {c['model']}")
    print(f"Monthly usage cost (year 1): {cur} {monthly_usage(c):,.0f}\n")
    print(f"{'Year':<6}{'One-off':>12}{'Usage':>12}{'Recurring':>12}"
          f"{'Total*':>12}{'Benefit':>12}")
    for y in r["years"]:
        print(f"{y['year']:<6}{y['one_off']:>12,.0f}{y['usage']:>12,.0f}"
              f"{y['recurring']:>12,.0f}{y['total']:>12,.0f}{y['benefit']:>12,.0f}")
    print(f"* includes {c['contingency']:.0%} contingency\n")
    print(f"TCO ({c['years']} years): {cur} {r['tco']:,.0f}")
    print(f"Total benefit:  {cur} {r['benefit']:,.0f}")
    if r["roi"] is not None:
        print(f"ROI:            {r['roi']:.0%}")
    if r["cost_per_outcome"] is not None:
        print(f"Cost/outcome:   {cur} {r['cost_per_outcome']:.2f}")
    print("Payback:        " + (f"month {r['payback']}" if r["payback"]
                                else "not within the period"))
    alerts = track(c)
    print("\nPilot tracking:")
    print("\n".join(f"  {a}" for a in alerts) or "  no actuals yet")
    rows = compare_costs(c)
    if rows:
        print(f"\nBudget vs actual ({cur}):")
        print(f"  {'':<20}{'Budget':>12}{'Actual':>12}{'Variance':>12}")
        for label, budget, actual in rows:
            diff = actual - budget
            over = budget and abs(diff / budget) > c["alert_threshold"]
            pct = f" ({diff / budget:+.0%})" if budget else ""
            print(f"  {label:<20}{budget:>12,.0f}{actual:>12,.0f}"
                  f"{diff:>+12,.0f}{pct}{' ALERT' if over else ''}")


def main():
    # Jupyter adds its own arguments ("-f ..."), so ignore them there
    args = [] if "ipykernel" in sys.modules else sys.argv[1:]
    if args == ["--template"]:
        print(json.dumps(DEFAULTS, indent=2))
        return
    cfg = load_config(args[0] if args else None)
    report(cfg, calculate(cfg))


if __name__ == "__main__":
    main()
