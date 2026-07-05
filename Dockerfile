FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
 build-essential \
 pkg-config \
 curl \
 git \
 ca-certificates \
 libopencv-dev \
 && apt-get -y clean \
 && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | \
    sh -s -- -y --profile minimal
