FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
 build-essential \
 curl \
 ca-certificates \
 clang \
 git \
 libclang-dev \
 libopencv-dev \
 libssl-dev \
 llvm-dev \
 pkg-config \
 && apt-get -y clean \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH=/root/.cargo/bin:${PATH}
