# Turnkey Single-Project Lite Mode defaults to local Terraform state so `mdk infra up`
# works out-of-the-box without pre-provisioning a bootstrap state bucket.
# For multi-developer / CI environments, uncomment the GCS backend block below:
#
# terraform {
#   backend "gcs" {
#     bucket = "<YOUR_TFSTATE_BUCKET>"
#     prefix = "mdk-lite/state"
#   }
# }
