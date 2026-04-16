variable "region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "az_suffix" {
  description = "Availability zone suffix (a, b, c, etc.)"
  type        = string
  default     = "a"
}

variable "instance_type" {
  description = "EC2 instance type — must have Ada/Hopper GPU (compute cap >= 8.9)"
  type        = string
  default     = "g6.2xlarge"
}

variable "key_name" {
  description = "Name of the SSH key pair (must exist in AWS)"
  type        = string
  default     = "llmsys"
}

variable "ebs_size_gb" {
  description = "Size of persistent EBS data volume in GB"
  type        = number
  default     = 200
}
