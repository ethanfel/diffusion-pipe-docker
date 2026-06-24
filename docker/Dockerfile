FROM nvidia/cuda:12.9.1-devel-ubuntu24.04

LABEL org.opencontainers.image.source="https://github.com/ethanfel/diffusion-pipe-docker"
LABEL org.opencontainers.image.description="diffusion-pipe training image with the Prodigy+ (Schedule-Free) optimizer"

ENV DEBIAN_FRONTEND=noninteractive
# CUDA arch list for building native extensions (deepspeed ops, flash-attn).
# Includes 12.0 (Blackwell / RTX 50xx). See https://en.wikipedia.org/wiki/CUDA
ENV TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 12.0"

# System dependencies. nvcc comes from the -devel base image (needed by deepspeed/flash-attn).
RUN apt-get update && apt-get install --no-install-recommends -y \
    git \
    curl \
    build-essential \
    cmake \
    ninja-build \
    wget \
    python3.12 \
    python3-pip \
    python3-dev \
    python3-setuptools \
    python3-wheel \
    python3-venv \
    ffmpeg \
    tmux \
    htop \
    openssh-client \
    openssh-server \
    openssl \
    rsync \
    unzip \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Convenience alias.
RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /app

# ---------------------------------------------------------------------------- #
# Dependency layers come BEFORE the source clone so they are only rebuilt when
# the dependency manifests change, not on every code change.
# ---------------------------------------------------------------------------- #

# Install PyTorch first (large, rarely changes). torch is intentionally not in
# requirements.txt so the CUDA build can be chosen per hardware. We pin 2.11.0 + CUDA 12.9:
# it supports Blackwell (sm_120, e.g. RTX PRO 6000 / RTX 50xx) and is the newest torch that
# still has a matching torchaudio, which the bundled ComfyUI imports (there is no torchaudio 2.12).
RUN pip install --no-cache-dir --break-system-packages \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu129

WORKDIR /app/diffusion-pipe

# Python deps (only re-runs when requirements.txt changes). opencv-python-headless
# is added here (rather than the Debian python3-opencv) so pip manages numpy
# consistently; some model submodules import cv2.
COPY requirements.txt /app/diffusion-pipe/
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt opencv-python-headless

# Optional Flash Attention. Some models need it; it is not in requirements.txt
# because it compiles from source (slow, memory hungry). Disabled by default so
# the base image builds reliably; enable with --build-arg INSTALL_FLASH_ATTN=true.
# MAX_JOBS limits parallel nvcc jobs to avoid OOM during the compile.
ARG INSTALL_FLASH_ATTN=false
RUN if [ "$INSTALL_FLASH_ATTN" = "true" ]; then \
        MAX_JOBS=4 pip install --no-cache-dir --break-system-packages flash-attn --no-build-isolation ; \
    fi

# ---------------------------------------------------------------------------- #
# Source code comes LAST so code changes don't bust the dependency layers above.
# Cloned from git INSIDE the image (with submodules) and rsync'd in, preserving
# the requirements.txt already used by the cached pip layer. Bump CACHEBUST (or
# rely on the changing commit) to force a re-clone.
# ---------------------------------------------------------------------------- #
ARG CACHEBUST=1
ARG GIT_REPO=https://github.com/ethanfel/diffusion-pipe-docker.git
ARG GIT_COMMIT=prodigy
RUN echo "Cache bust: ${CACHEBUST}" && \
    git clone --branch ${GIT_COMMIT} --depth 1 --recursive --shallow-submodules ${GIT_REPO} /tmp/src && \
    rsync -a --delete \
        --exclude '.git' \
        --exclude 'requirements.txt' \
        /tmp/src/ /app/diffusion-pipe/ && \
    rm -rf /tmp/src

WORKDIR /app/diffusion-pipe

COPY docker/start.sh /start.sh
RUN chmod +x /start.sh

CMD ["/start.sh"]
