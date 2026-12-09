# Build environment for libmpfm_tensorflowlite_c.so (Linux arm64).
#
# An x86_64 Ubuntu 22.04 image with the aarch64 cross compiler. The cross
# compiler links against Ubuntu 22.04's arm64 glibc 2.35 and GCC 11
# libstdc++, so the runtime loads on systems that have those or newer.
# A newer base image raises that floor. See README.md.
#
# The platform is pinned, so a local arm64 ubuntu:22.04 (pulled to test
# the runtime under emulation) is not picked up as the base.
FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      binutils-aarch64-linux-gnu \
      ca-certificates \
      cmake \
      curl \
      g++ \
      g++-aarch64-linux-gnu \
      gcc \
      gcc-aarch64-linux-gnu \
      git \
      ninja-build \
      patch \
      python3 \
    && rm -rf /var/lib/apt/lists/*
