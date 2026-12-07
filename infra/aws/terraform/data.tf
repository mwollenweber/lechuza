# Postgres, the crops bucket, the queues and the secrets.

# --- RDS Postgres 16 with pgvector -----------------------------------------

resource "random_password" "db" {
  length  = 32
  special = false # goes into a URL; alphanumerics avoid escaping
}

resource "aws_db_subnet_group" "main" {
  name       = var.name
  subnet_ids = aws_subnet.private[*].id
}

resource "aws_db_parameter_group" "main" {
  name   = "${var.name}-pg16"
  family = "postgres16"

  parameter {
    name         = "rds.force_ssl"
    value        = "1"
    apply_method = "pending-reboot" # how RDS records it; avoids a perpetual diff
  }
}

resource "aws_db_instance" "main" {
  identifier     = var.name
  engine         = "postgres"
  engine_version = "16"
  instance_class = var.db_instance_class

  allocated_storage     = var.db_allocated_storage_gb
  max_allocated_storage = var.db_allocated_storage_gb * 4
  storage_type          = "gp3"
  storage_encrypted     = true

  db_name  = "lechuza"
  username = "lechuza"
  password = random_password.db.result

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.db.id]
  parameter_group_name   = aws_db_parameter_group.main.name
  publicly_accessible    = false
  multi_az               = false

  backup_retention_period    = var.db_backup_retention_days
  backup_window              = "08:00-08:30" # 3-3:30am Central
  maintenance_window         = "sun:08:30-sun:09:30"
  auto_minor_version_upgrade = true
  copy_tags_to_snapshot      = true

  deletion_protection       = true
  skip_final_snapshot       = false
  final_snapshot_identifier = "${var.name}-final"
}

locals {
  database_url = "postgresql+psycopg://${aws_db_instance.main.username}:${random_password.db.result}@${aws_db_instance.main.address}:${aws_db_instance.main.port}/${aws_db_instance.main.db_name}?sslmode=require"
}

# --- S3: crops and enrollment photos ---------------------------------------
# Objects live under crops/ and enroll/; retention is per camera and done by
# the nightly job, so there is no expiry lifecycle on those prefixes. ops/
# holds one-off database dumps during migration and expires after a day.

data "aws_caller_identity" "current" {}

resource "aws_s3_bucket" "crops" {
  bucket = "${var.name}-crops-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "crops" {
  bucket                  = aws_s3_bucket.crops.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "crops" {
  bucket = aws_s3_bucket.crops.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

# SSE-S3 rather than SSE-KMS: no per-request KMS charges and no key to pay for.
resource "aws_s3_bucket_server_side_encryption_configuration" "crops" {
  bucket = aws_s3_bucket.crops.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "crops" {
  bucket = aws_s3_bucket.crops.id

  rule {
    id     = "ops-scratch"
    status = "Enabled"
    filter {
      prefix = "ops/"
    }
    expiration {
      days = 1
    }
  }

  rule {
    id     = "abort-multipart"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# Browsers load crops and edges upload them through presigned URLs that go
# straight to S3. Uploads come from every site, so PUT is open (a presigned
# URL is still required). While the UI is home-only, reads and deletes are
# refused from anywhere else, so a leaked URL is useless off the LAN. The
# host reaches S3 through the gateway endpoint.
data "aws_iam_policy_document" "crops" {
  statement {
    sid       = "DenyInsecureTransport"
    effect    = "Deny"
    actions   = ["s3:*"]
    resources = [aws_s3_bucket.crops.arn, "${aws_s3_bucket.crops.arn}/*"]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }

  dynamic "statement" {
    for_each = var.restrict_bucket_to_allowed_cidrs ? [1] : []
    content {
      sid       = "DenyObjectReadsOutsideHomeAndVpc"
      effect    = "Deny"
      actions   = ["s3:GetObject", "s3:DeleteObject"]
      resources = ["${aws_s3_bucket.crops.arn}/*"]
      principals {
        type        = "*"
        identifiers = ["*"]
      }
      condition {
        test     = "NotIpAddress"
        variable = "aws:SourceIp"
        values   = var.allowed_cidrs
      }
      condition {
        test     = "StringNotEquals"
        variable = "aws:SourceVpce"
        values   = [aws_vpc_endpoint.s3.id]
      }
    }
  }
}

resource "aws_s3_bucket_policy" "crops" {
  bucket     = aws_s3_bucket.crops.id
  policy     = data.aws_iam_policy_document.crops.json
  depends_on = [aws_s3_bucket_public_access_block.crops]
}

# --- SQS ---------------------------------------------------------------------

resource "aws_sqs_queue" "face_dlq" {
  name                      = "face-match-dlq"
  message_retention_seconds = 1209600
  sqs_managed_sse_enabled   = true
}

resource "aws_sqs_queue" "face" {
  name                       = "face-match"
  visibility_timeout_seconds = 120
  receive_wait_time_seconds  = 20
  sqs_managed_sse_enabled    = true
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.face_dlq.arn
    maxReceiveCount     = 3
  })
}

# --- Secrets -----------------------------------------------------------------
# Same names as LocalStack. Terraform owns lechuza/worker outright (it holds
# only DATABASE_URL). lechuza/api also carries the agent key, the first
# admin's password and alert credentials, which stay out of Terraform state:
# infra/aws/put-secrets.sh writes it from .env plus the database URL here.

resource "aws_secretsmanager_secret" "api" {
  name                    = "${var.name}/api"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret" "worker" {
  name                    = "${var.name}/worker"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret_version" "worker" {
  secret_id     = aws_secretsmanager_secret.worker.id
  secret_string = jsonencode({ DATABASE_URL = local.database_url })
}
