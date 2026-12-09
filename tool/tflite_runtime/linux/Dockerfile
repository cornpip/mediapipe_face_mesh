# Build environment for libmpfm_tensorflowlite_c.so (Linux arm64).
#
# An x86_64 Ubuntu 22.04 image with the aarch64 cross compiler (GCC 11). It
# links against Ubuntu 22.04's arm64 glibc and the libstdc++ of GCC 12, so
# the runtime needs GLIBC_2.34 and GLIBCXX_3.4.30. A newer base image raises
# that floor. See README.md.
#
# The platform is pinned so that a local arm64 ubuntu:22.04 image is not
# used as the base.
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
