# QEMU in a container, so that a user in the docker group can use /dev/kvm without any change to the host.
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends qemu-system-x86 qemu-utils cloud-image-utils && rm -rf /var/lib/apt/lists/*
