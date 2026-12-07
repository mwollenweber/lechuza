#!/usr/bin/env bash
# What Lechuza costs, to compare with the estimate in docs/DEPLOY.md.
# Prints the month-to-date spend tagged Project=lechuza by service, the
# daily run rate projected to a month, last month's total, and what the
# lechuza-monthly budget sees. Cost Explorer charges $0.01 per request
# (four here) and lags by up to a day.
#   infra/aws/costs.sh            this month
#   infra/aws/costs.sh 2026-11    a past month
# Tag numbers need Project activated as a cost allocation tag; costs from
# before activation stay untagged.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

ESTIMATE=33.50
account="$(aws sts get-caller-identity --query Account --output text)"

read -r start end prev days <<<"$(MONTH="${1:-}" python3 - <<'PY'
import calendar, datetime, os
today = datetime.date.today()
m = os.environ["MONTH"]
first = datetime.date.fromisoformat(m + "-01") if m else today.replace(day=1)
days = calendar.monthrange(first.year, first.month)[1]
end = min(today + datetime.timedelta(days=1), first + datetime.timedelta(days=days))
prev = (first - datetime.timedelta(days=1)).replace(day=1)
print(first, end, prev, days)
PY
)"

tag_filter='{"Tags":{"Key":"Project","Values":["lechuza"]}}'

status="$(aws ce list-cost-allocation-tags --tag-keys Project \
  --query 'CostAllocationTags[0].Status' --output text 2>/dev/null || echo unknown)"
[ "$status" = "Active" ] ||
  echo "warning: cost allocation tag Project is $status; the tagged numbers below will read zero" >&2

echo "== Lechuza (Project=lechuza), $start to $end, by service"
aws ce get-cost-and-usage --time-period "Start=$start,End=$end" --granularity MONTHLY \
  --metrics UnblendedCost --filter "$tag_filter" --group-by Type=DIMENSION,Key=SERVICE \
  --output json | python3 -c '
import json, sys
groups = json.load(sys.stdin)["ResultsByTime"][0]["Groups"]
rows = sorted(((g["Keys"][0], float(g["Metrics"]["UnblendedCost"]["Amount"])) for g in groups), key=lambda r: -r[1])
for name, amount in rows:
    if amount >= 0.005:
        print(f"  {amount:8.2f}  {name}")
print(f"  {sum(a for _, a in rows):8.2f}  total")
'

echo "== Run rate (last 3 complete days, projected to $days days; estimate \$$ESTIMATE)"
rate_start="$(python3 -c "import datetime; print(datetime.date.fromisoformat('$end') - datetime.timedelta(days=4))")"
rate_end="$(python3 -c "import datetime; print(datetime.date.fromisoformat('$end') - datetime.timedelta(days=1))")"
aws ce get-cost-and-usage --time-period "Start=$rate_start,End=$rate_end" --granularity DAILY \
  --metrics UnblendedCost --filter "$tag_filter" --output json | DAYS="$days" ESTIMATE="$ESTIMATE" python3 -c '
import json, os, sys
daily = [float(d["Total"]["UnblendedCost"]["Amount"]) for d in json.load(sys.stdin)["ResultsByTime"]]
for amount in daily:
    print(f"  {amount:8.2f}  per day")
month = sum(daily) / max(len(daily), 1) * int(os.environ["DAYS"])
est = float(os.environ["ESTIMATE"])
print(f"  {month:8.2f}  per month ({(month - est) / est:+.0%} against the estimate)")
'

echo "== Lechuza last month ($prev)"
aws ce get-cost-and-usage --time-period "Start=$prev,End=$start" --granularity MONTHLY \
  --metrics UnblendedCost --filter "$tag_filter" \
  --query 'ResultsByTime[0].Total.UnblendedCost.Amount' --output text |
  python3 -c 'import sys; print(f"  {float(sys.stdin.read()):8.2f}  total")'

echo "== Budget lechuza-monthly (as AWS sees it, refreshed a few times a day)"
aws budgets describe-budget --account-id "$account" --budget-name lechuza-monthly --output json |
  python3 -c '
import json, sys
b = json.load(sys.stdin)["Budget"]
spend = b.get("CalculatedSpend", {})
rows = [
    ("limit", b["BudgetLimit"]["Amount"]),
    ("actual", spend.get("ActualSpend", {}).get("Amount", 0)),
    ("forecast", spend.get("ForecastedSpend", {}).get("Amount", 0)),
]
for label, amount in rows:
    print(f"  {float(amount):8.2f}  {label}")
if not b.get("CostFilters") and not b.get("FilterExpression"):
    print("  warning: the budget has no filter, so it counts the whole account")
'
