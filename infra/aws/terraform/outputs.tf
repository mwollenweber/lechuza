# Read by the infra/aws scripts and infra/edge/build.sh through tf_load in
# infra/aws/lib.sh, and by the Deploy workflow through LECHUZA_TF_OUTPUTS,
# which infra/aws/github-vars.sh publishes. Actions prints that variable in
# its logs, so keep addresses and anything else private out of the outputs.

output "region" {
  value = var.region
}

output "host_ip" {
  description = "Elastic IP; point the Cloudflare A record (DNS only, not proxied) here."
  value       = aws_eip.host.public_ip
}

output "instance_id" {
  value = aws_instance.host.id
}

output "site" {
  description = "Address Caddy serves; the edge's api.url is https://<site>."
  value       = var.domain != "" ? var.domain : aws_eip.host.public_ip
}

output "tls_issuer" {
  description = "Caddy's certificate issuer: acme (Let's Encrypt) once a domain is set, else internal."
  value       = var.domain != "" ? "acme" : "internal"
}

output "cidrs_parameter" {
  description = "Parameter Store name of the address lists Caddy enforces. The host reads it during a deploy; the lists themselves are not outputs, so they stay out of LECHUZA_TF_OUTPUTS and the Actions logs."
  value       = aws_ssm_parameter.cidrs.name
}

output "public_image_gb_per_day" {
  description = "The API's PUBLIC_IMAGE_GB_PER_DAY; deploy.sh writes it to the host."
  value       = var.public_image_gb_per_day
}

output "ga_measurement_id" {
  description = "The API's LECHUZA_GA_ID; deploy.sh writes it to the host."
  value       = var.ga_measurement_id
}

output "geocoder_url" {
  description = "The API's LECHUZA_GEOCODER_URL; deploy.sh writes it to the host."
  value       = var.geocoder_url
}

output "bucket" {
  value = aws_s3_bucket.crops.bucket
}

output "face_queue" {
  value = aws_sqs_queue.face.name
}

output "ecr_registry" {
  value = split("/", aws_ecr_repository.app["api"].repository_url)[0]
}

output "ecr_api" {
  value = aws_ecr_repository.app["api"].repository_url
}

output "ecr_caddy" {
  value = aws_ecr_repository.app["caddy"].repository_url
}

output "ecr_edge" {
  value = aws_ecr_repository.edge.repository_url
}

output "edge_pull_user" {
  value = aws_iam_user.edge_pull.name
}

output "edge_log_group" {
  value = aws_cloudwatch_log_group.edge.name
}

output "edge_log_users" {
  description = "IAM user per site that ships its log; make each an access key by hand."
  value       = { for site, user in aws_iam_user.edge_logs : site => user.name }
}

output "ecr_worker" {
  value = aws_ecr_repository.app["worker"].repository_url
}

output "log_group" {
  value = aws_cloudwatch_log_group.app.name
}

output "api_secret_id" {
  value = aws_secretsmanager_secret.api.name
}

output "worker_secret_id" {
  value = aws_secretsmanager_secret.worker.name
}

output "db_address" {
  value = aws_db_instance.main.address
}

output "database_url" {
  value     = local.database_url
  sensitive = true
}

output "github_deploy_role_arn" {
  description = "Role .github/workflows/deploy.yml assumes; infra/aws/github-vars.sh stores it in the repo."
  value       = aws_iam_role.github_deploy.arn
}

output "github_edge_release_role_arn" {
  description = "Role .github/workflows/release-edge.yml assumes from the edge-release environment, after approval."
  value       = aws_iam_role.github_edge_release.arn
}
