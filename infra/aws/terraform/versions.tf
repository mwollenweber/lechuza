# State lives in S3 with S3-native locking (Terraform 1.10+), no DynamoDB.
# The bucket is created once by infra/aws/bootstrap.sh and passed at init:
#   terraform init -backend-config="bucket=lechuza-tfstate-<account-id>"
terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  backend "s3" {
    key          = "lechuza/aws.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project   = "lechuza"
      ManagedBy = "terraform"
    }
  }
}
