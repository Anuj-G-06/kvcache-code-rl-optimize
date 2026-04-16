terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

# --- Data sources ---

data "aws_ami" "deep_learning" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning OSS Nvidia Driver AMI GPU PyTorch *Ubuntu 24.04*"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# --- Security group (persists across instance changes) ---

resource "aws_security_group" "thinking_rl" {
  name        = "thinking-rl-sg"
  description = "SSH access for thinking-rl experiments"

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "thinking-rl"
  }
}

# --- Persistent EBS volume (NEVER destroyed on instance change) ---

resource "aws_ebs_volume" "data" {
  availability_zone = "${var.region}${var.az_suffix}"
  size              = var.ebs_size_gb
  type              = "gp3"

  tags = {
    Name = "thinking-rl-data"
  }

  lifecycle {
    prevent_destroy = true
  }
}

# --- GPU instance (replaceable — change instance_type freely) ---

resource "aws_instance" "gpu" {
  ami                    = data.aws_ami.deep_learning.id
  instance_type          = var.instance_type
  key_name               = var.key_name
  vpc_security_group_ids = [aws_security_group.thinking_rl.id]
  availability_zone      = "${var.region}${var.az_suffix}"

  root_block_device {
    volume_size = 100
    volume_type = "gp3"
  }

  tags = {
    Name = "thinking-rl-gpu"
  }

  user_data = <<-EOF
    #!/bin/bash
    # Mount persistent data volume on boot
    mkdir -p /data
    # Wait for the attached EBS volume to appear
    for i in $(seq 1 30); do
      DEVICE=""
      # Check common device paths for attached EBS
      for dev in /dev/nvme1n1 /dev/xvdf /dev/sdf; do
        [ -b "$dev" ] && DEVICE="$dev" && break
      done
      [ -n "$DEVICE" ] && break
      sleep 2
    done
    if [ -z "$DEVICE" ]; then
      echo "ERROR: EBS data volume not found after 60s" >> /var/log/cloud-init-output.log
      exit 1
    fi
    # Format only on first use (preserves data on reattach)
    blkid "$DEVICE" || mkfs.ext4 "$DEVICE"
    mount "$DEVICE" /data
    chown ubuntu:ubuntu /data
    echo "$DEVICE /data ext4 defaults,nofail 0 2" >> /etc/fstab
    EOF

  # Allow instance replacement without blocking on EBS
  lifecycle {
    create_before_destroy = true
  }
}

# --- Attach EBS to instance (recreated when instance changes, volume persists) ---

resource "aws_volume_attachment" "data" {
  device_name                    = "/dev/sdf"
  volume_id                      = aws_ebs_volume.data.id
  instance_id                    = aws_instance.gpu.id
  stop_instance_before_detaching = true
}

# --- Outputs ---

output "instance_ip" {
  value = aws_instance.gpu.public_ip
}

output "instance_id" {
  value = aws_instance.gpu.id
}

output "volume_id" {
  value = aws_ebs_volume.data.id
}

output "ami_used" {
  value = data.aws_ami.deep_learning.id
}

output "ssh_command" {
  value = "ssh -i ~/.ssh/${var.key_name}.pem ubuntu@${aws_instance.gpu.public_ip}"
}
