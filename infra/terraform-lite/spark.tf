# Dataproc Serverless networking: dedicated Private Google Access (PGA) subnet + internal firewall.
# Dataproc Serverless workers have no external IPs and require PGA + intra-subnet traffic for shuffle/heartbeats.
# Set `var.spark_subnetwork_uri` to reuse an existing enterprise or Shared VPC subnet instead.

locals {
  create_spark_network = trimspace(var.spark_subnetwork_uri) == ""
  effective_spark_subnetwork_uri = (
    local.create_spark_network
    ? google_compute_subnetwork.spark_subnet[0].id
    : trimspace(var.spark_subnetwork_uri)
  )
}

resource "google_compute_network" "spark_vpc" {
  count                   = local.create_spark_network ? 1 : 0
  project                 = var.project_id
  name                    = "mdk-spark-${var.environment}-vpc"
  auto_create_subnetworks = false
  description             = "Dedicated MDK VPC for Dataproc Serverless batches (${var.environment})"

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "spark_subnet" {
  count                    = local.create_spark_network ? 1 : 0
  project                  = var.project_id
  name                     = "mdk-spark-${var.environment}-subnet"
  region                   = var.region
  network                  = google_compute_network.spark_vpc[0].id
  ip_cidr_range            = var.spark_subnet_cidr
  private_ip_google_access = true
  description              = "Private Google Access subnet for Dataproc Serverless batches (${var.environment})"
}

resource "google_compute_firewall" "spark_internal" {
  count         = local.create_spark_network ? 1 : 0
  project       = var.project_id
  name          = "mdk-spark-${var.environment}-allow-internal"
  network       = google_compute_network.spark_vpc[0].id
  direction     = "INGRESS"
  source_ranges = [var.spark_subnet_cidr]
  description   = "Allow intra-subnet driver/executor shuffle and heartbeat traffic for Dataproc Serverless"

  allow {
    protocol = "tcp"
  }
  allow {
    protocol = "udp"
  }
  allow {
    protocol = "icmp"
  }
}
