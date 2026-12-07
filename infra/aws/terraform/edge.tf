# Edge sites: boxes on other networks run the edge image and post to the
# agent API. They pull the image from ECR with one pull-only IAM user whose
# access key goes in each site's .env (infra/edge/README.md). The key can
# read this one repository and nothing else.

resource "aws_ecr_repository" "edge" {
  name                 = "${var.name}/edge"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

# The image is multi-arch: each tag points at an index whose per-platform
# images are untagged, so only tagged images are counted; expiring untagged
# ones could break an index still in use.
resource "aws_ecr_lifecycle_policy" "edge" {
  repository = aws_ecr_repository.edge.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last ten tagged images"
      selection = {
        tagStatus      = "tagged"
        tagPatternList = ["*"]
        countType      = "imageCountMoreThan"
        countNumber    = 10
      }
      action = { type = "expire" }
    }]
  })
}

resource "aws_iam_user" "edge_pull" {
  name = "${var.name}-edge-pull"
}

data "aws_iam_policy_document" "edge_pull" {
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid       = "EdgePull"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = [aws_ecr_repository.edge.arn]
  }
}

resource "aws_iam_user_policy" "edge_pull" {
  name   = "${var.name}-edge-pull"
  user   = aws_iam_user.edge_pull.name
  policy = data.aws_iam_policy_document.edge_pull.json
}

# --- Edge logs ---------------------------------------------------------------
# Each site may ship its edge log to one log group, in a stream named after
# the site (infra/edge/compose.logs.yml). Every site listed in
# edge_log_sites gets its own IAM user that can write that one stream and
# read nothing, so a box that is lost or retired is cut off alone. Access
# keys are made by hand (infra/edge/README.md) and never enter the state.

resource "aws_cloudwatch_log_group" "edge" {
  name              = "/${var.name}/edge"
  retention_in_days = var.edge_log_retention_days
}

resource "aws_iam_user" "edge_logs" {
  for_each = toset(var.edge_log_sites)
  name     = "${var.name}-edge-logs-${each.key}"
}

data "aws_iam_policy_document" "edge_logs" {
  for_each = toset(var.edge_log_sites)

  statement {
    sid       = "WriteOwnStream"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.edge.arn}:log-stream:${each.key}"]
  }

  # Stream names only; some shipper versions look their stream up.
  statement {
    sid       = "ListStreams"
    actions   = ["logs:DescribeLogStreams"]
    resources = ["${aws_cloudwatch_log_group.edge.arn}:*"]
  }
}

resource "aws_iam_user_policy" "edge_logs" {
  for_each = aws_iam_user.edge_logs
  name     = each.value.name
  user     = each.value.name
  policy   = data.aws_iam_policy_document.edge_logs[each.key].json
}
