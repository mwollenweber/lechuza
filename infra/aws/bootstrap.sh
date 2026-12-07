#!/usr/bin/env bash
# Once per account: create the Terraform state bucket and initialise
# Terraform against it. Safe to re-run.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

region="${AWS_REGION:-us-east-1}"
account="$(aws sts get-caller-identity --query Account --output text)"
bucket="lechuza-tfstate-$account"

if ! aws s3api head-bucket --bucket "$bucket" 2>/dev/null; then
  echo "creating $bucket"
  aws s3api create-bucket --bucket "$bucket" --region "$region" >/dev/null
  aws s3api put-public-access-block --bucket "$bucket" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-versioning --bucket "$bucket" --versioning-configuration Status=Enabled
  aws s3api put-bucket-encryption --bucket "$bucket" --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
fi

terraform -chdir="$TF_DIR" init -backend-config="bucket=$bucket"
[ -f "$TF_DIR/terraform.tfvars" ] || echo "next: cp $TF_DIR/terraform.tfvars.example $TF_DIR/terraform.tfvars and edit it"
