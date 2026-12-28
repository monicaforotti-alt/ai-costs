# AI Cost Calculator and Cost Optimization

Helps small companies and startups estimate, track and optimise the cost of AI: usage, one-off and recurring costs, TCO, ROI, payback and pilot tracking.

Planned: optimisation scenarios comparing models, token use and delivery options (API, SaaS, self-hosted).It estimates the cost of AI for small companies and start ups: usage, one-off and recurring costs, TCO, ROI, payback and pilot tracking. the goal is  triying  to optimize them. 

Python 3.8+, no extra libraries.

**All default values are invented examples. Replace them with your own.**

## Run

    python ai_cost_calculator.py                 # example values
    python ai_cost_calculator.py --template      # show all settings
    cp config.example.json config.json           # then edit it
    python ai_cost_calculator.py config.json

## Settings

- `model`: `api`, `saas` or `self_hosted`
- `one_off`, `recurring_month`: your entries replace the whole group, so list every item
- `pilot_actuals`: measured monthly values, flagged if they differ by more than `alert_threshold`

## Example output

    TCO (3 years): CHF 361,715
    ROI:            152%
    Payback:        month 8

## Test

    python -m unittest discover -s tests
