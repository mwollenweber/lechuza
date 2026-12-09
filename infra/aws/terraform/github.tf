# Deploys from GitHub Actions: .github/workflows/deploy.yml assumes this role
# through GitHub's OIDC provider, with no stored AWS keys. Only runs on main
# may assume it, so a pull request or another branch cannot deploy. It may
# push the api and worker images and run commands on the host through
# Session Manager, which is root on the host; it cannot read Terraform state.
#
# The account has one GitHub provider for every project in it; if another
# project creates it first, import it here instead of creating a second.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_assume" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repo}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "github_deploy" {
  name                 = "${var.name}-github-deploy"
  assume_role_policy   = data.aws_iam_policy_document.github_assume.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "github_deploy" {
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushAppImages"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    # Not the edge repository: what the sites pull is written only by the
    # edge release role below.
    resources = [for r in aws_ecr_repository.app : r.arn]
  }

  statement {
    sid     = "RunOnHost"
    actions = ["ssm:SendCommand"]
    resources = [
      aws_instance.host.arn,
      "arn:aws:ssm:${var.region}::document/AWS-RunShellScript",
    ]
  }

  # GetCommandInvocation takes no resource-level permissions.
  statement {
    sid       = "ReadCommandResult"
    actions   = ["ssm:GetCommandInvocation"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "github_deploy" {
  name   = "${var.name}-github-deploy"
  role   = aws_iam_role.github_deploy.id
  policy = data.aws_iam_policy_document.github_deploy.json
}

# --- Edge release -------------------------------------------------------------
# .github/workflows/release-edge.yml pushes the edge image and moves its
# stable tag, which sites with automatic updates pull and run beside the
# camera credentials (infra/edge/README.md). This role is the only GitHub
# role that may write to the edge repository, and it trusts one thing: a job
# running in the repository's edge-release environment. That environment
# requires a reviewer's approval and allows only main
# (infra/aws/github-environment.sh), so a merge alone, or a workflow on
# another branch, cannot change what the sites run.
#
# Create the environment before applying this role: GitHub makes one a job
# names when it does not exist, with no protection, and the subject below
# would then match any branch's job.

data "aws_iam_policy_document" "github_edge_release_assume" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repo}:environment:edge-release"]
    }
  }
}

resource "aws_iam_role" "github_edge_release" {
  name                 = "${var.name}-github-edge-release"
  assume_role_policy   = data.aws_iam_policy_document.github_edge_release_assume.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "github_edge_release" {
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushEdgeImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.edge.arn]
  }
}

resource "aws_iam_role_policy" "github_edge_release" {
  name   = "${var.name}-github-edge-release"
  role   = aws_iam_role.github_edge_release.id
  policy = data.aws_iam_policy_document.github_edge_release.json
}
