# A cost guard: email at 80% of the monthly budget spent and when the
# forecast passes it. The first two budgets in an account are free.
resource "aws_budgets_budget" "monthly" {
  count        = var.budget_email != "" && var.budget_monthly_usd > 0 ? 1 : 0
  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.budget_monthly_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  # Count only this stack, not the rest of the account. Matches the
  # Project default tag; needs Project activated as a cost allocation tag
  # (see docs/DEPLOY.md).
  cost_filter {
    name   = "TagKeyValue"
    values = ["user:Project$lechuza"]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_email]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_email]
  }
}
