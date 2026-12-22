variable "region" {
  description = "AWS region for everything."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Prefix for resource names."
  type        = string
  default     = "lechuza"
}

variable "allowed_cidrs" {
  description = "CIDRs that may use the UI in full (view, sign in, change things) and read crops straight from the bucket. Caddy and the bucket enforce it. The home IP as x.x.x.x/32."
  type        = list(string)

  validation {
    condition     = length(var.allowed_cidrs) > 0
    error_message = "Name at least one CIDR; the UI shows faces to anyone who can reach it."
  }
}

variable "public_cidrs" {
  description = "CIDRs that may view the UI and nothing else: Caddy answers them GET and HEAD only and never the sign-in page, and the API sends them images itself, so they need no access to the bucket. Empty keeps the UI home-only; [\"0.0.0.0/0\"] opens it to everyone."
  type        = list(string)
  default     = []
}

variable "public_image_gb_per_day" {
  description = "Gigabytes of images the API may send visitors who are not signed in, per UTC day; 0 sends them none. One address gets at most a twentieth of it. Transfer out is billed, about $0.09 a gigabyte."
  type        = number
  default     = 20
}

variable "ga_measurement_id" {
  description = "Google Analytics 4 measurement ID (G-XXXXXXXXXX) for the pages visitors see; empty sends Google nothing. Signed-in accounts are never counted. Defaults to lechuza's own stream in the Perdido Institute GA account."
  type        = string
  default     = "G-7PREXY6S71"

  validation {
    condition     = var.ga_measurement_id == "" || can(regex("^G-[A-Z0-9]{4,20}$", var.ga_measurement_id))
    error_message = "ga_measurement_id must be empty or look like G-XXXXXXXXXX."
  }
}

variable "geocoder_url" {
  description = "Search endpoint of the Nominatim server that looks up a street address an admin types on a camera form, such as https://nominatim.openstreetmap.org/search. Empty sends addresses nowhere, and the forms take a latitude and longitude only. The public server has a usage policy, https://operations.osmfoundation.org/policies/nominatim/, which asks that no personal data be sent."
  type        = string
  default     = ""

  validation {
    condition     = var.geocoder_url == "" || can(regex("^https://[A-Za-z0-9.-]+(:[0-9]+)?/[A-Za-z0-9._~/-]+$", var.geocoder_url))
    error_message = "geocoder_url must be empty or an https:// URL with a path and no query, such as https://nominatim.openstreetmap.org/search."
  }
}

variable "agent_cidrs" {
  description = "CIDRs that may reach the agent API (/v1/agent/*): the public IP of every edge site, as x.x.x.x/32. Empty means allowed_cidrs. Caddy enforces it; each agent still needs its key."
  type        = list(string)
  default     = []
}

variable "restrict_bucket_to_allowed_cidrs" {
  description = "Deny object reads on the crops bucket except from allowed_cidrs and the VPC. Leave on when the UI opens to the public: visitors get images from the API, which reads the bucket through the VPC endpoint, and a presigned URL is useless anywhere else."
  type        = bool
  default     = true
}

variable "domain" {
  description = "Hostname the UI is served on (DNS-only A record in Cloudflare to the Elastic IP). Empty serves on the IP with Caddy's internal CA; set, Caddy gets a Let's Encrypt certificate."
  type        = string
  default     = ""
}

variable "instance_type" {
  description = "Graviton instance for the API, the face worker and Caddy."
  type        = string
  default     = "t4g.small"
}

variable "db_instance_class" {
  description = "RDS instance class."
  type        = string
  default     = "db.t4g.micro"
}

variable "db_allocated_storage_gb" {
  description = "RDS gp3 storage; autoscales up to four times this."
  type        = number
  default     = 20
}

variable "db_backup_retention_days" {
  description = "RDS automated backup retention."
  type        = number
  default     = 7
}

variable "log_retention_days" {
  description = "CloudWatch log retention for the containers."
  type        = number
  default     = 14
}

variable "edge_log_sites" {
  description = "Site ids of the edge boxes that ship their log to CloudWatch, one IAM user and one log stream each. Use the agent's site id."
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for s in var.edge_log_sites : can(regex("^[a-z0-9][a-z0-9-]{0,39}$", s))])
    error_message = "Site ids are lower-case letters, digits and hyphens, at most 40 characters."
  }
}

variable "edge_log_retention_days" {
  description = "CloudWatch log retention for the edge sites' logs."
  type        = number
  default     = 14
}

variable "budget_monthly_usd" {
  description = "Monthly cost budget; alerts at 80% actual and 100% forecast. Zero disables."
  type        = number
  default     = 50
}

variable "budget_email" {
  description = "Where budget alerts go. Empty disables the budget."
  type        = string
  default     = ""
}

variable "github_repo" {
  description = "The GitHub repository whose main branch may deploy (.github/workflows/deploy.yml), as its OIDC tokens name it: owner@owner-id/name@repo-id, from `gh api repos/OWNER/NAME/actions/oidc/customization/sub` (sub_claim_prefix). The ids keep matching if the repository is renamed."
  type        = string
  default     = "mwollenweber@300283/lechuza@1446036080"
}
