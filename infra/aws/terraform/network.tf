# One VPC, two AZs. The host sits in a public subnet with its own public IP
# so nothing needs a NAT gateway (~$32/month). RDS sits in private subnets
# with no route out. S3 traffic from the host goes through a free gateway
# endpoint.

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  azs = slice(data.aws_availability_zones.available.names, 0, 2)
}

resource "aws_vpc" "main" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = var.name }
}

resource "aws_subnet" "public" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  availability_zone = local.azs[count.index]
  cidr_block        = cidrsubnet(aws_vpc.main.cidr_block, 8, count.index)
  tags              = { Name = "${var.name}-public-${count.index}" }
}

resource "aws_subnet" "private" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  availability_zone = local.azs[count.index]
  cidr_block        = cidrsubnet(aws_vpc.main.cidr_block, 8, 10 + count.index)
  tags              = { Name = "${var.name}-private-${count.index}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
  tags = { Name = "${var.name}-public" }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.name}-private" }
}

resource "aws_route_table_association" "private" {
  count          = 2
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.main.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.public.id, aws_route_table.private.id]
  tags              = { Name = "${var.name}-s3" }
}

# The host: 443 from anywhere; Caddy decides by path and address. The agent
# API answers only agent_cidrs (each edge also needs its key), and
# everything else, the UI included, only allowed_cidrs. Port 80 opens when a domain is set,
# for Let's Encrypt's HTTP-01 challenge and the redirect to HTTPS. No SSH:
# shell access is through Session Manager.
resource "aws_security_group" "host" {
  name        = "${var.name}-host"
  description = "lechuza host: HTTPS from allowed CIDRs"
  vpc_id      = aws_vpc.main.id
}

resource "aws_vpc_security_group_ingress_rule" "host_https" {
  security_group_id = aws_security_group.host.id
  description       = "HTTPS; Caddy limits the agent API and the UI by address"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}

resource "aws_vpc_security_group_ingress_rule" "host_acme" {
  count             = var.domain == "" ? 0 : 1
  security_group_id = aws_security_group.host.id
  description       = "ACME HTTP-01 and redirect to HTTPS"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
}

resource "aws_vpc_security_group_egress_rule" "host_all" {
  security_group_id = aws_security_group.host.id
  description       = "Image pulls, AWS APIs, ACME, alert webhooks"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

# The address lists for Caddy's remote_ip matchers, space-separated, as the
# lines of the host's .env that carry them. The host reads this during a
# deploy (infra/aws/deploy.sh; its role may through
# AmazonSSMManagedInstanceCore), so the home and site IPs go from here to the
# host without passing through GitHub. Agents default to allowed_cidrs.
resource "aws_ssm_parameter" "cidrs" {
  name        = "/${var.name}/deploy/cidrs"
  description = "Who may use the UI, view it, and reach the agent API"
  type        = "String"
  value = join("\n", [
    "LECHUZA_ALLOWED_CIDRS=${join(" ", var.allowed_cidrs)}",
    "LECHUZA_PUBLIC_CIDRS=${join(" ", var.public_cidrs)}",
    "LECHUZA_AGENT_CIDRS=${join(" ", length(var.agent_cidrs) > 0 ? var.agent_cidrs : var.allowed_cidrs)}",
  ])
}

resource "aws_security_group" "db" {
  name        = "${var.name}-db"
  description = "lechuza RDS: Postgres from the host only"
  vpc_id      = aws_vpc.main.id
}

resource "aws_vpc_security_group_ingress_rule" "db_from_host" {
  security_group_id            = aws_security_group.db.id
  description                  = "Postgres from the host"
  referenced_security_group_id = aws_security_group.host.id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
}
