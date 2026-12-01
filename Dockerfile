# GPU image: CUDA runtime base, dependencies from environment.yaml only.
#   docker build --build-arg COMMIT=$(git rev-parse HEAD) -t temporal-knowledge-conflict .
#   docker run --gpus all -e HF_TOKEN -v /path/to/data:/workspace/data temporal-knowledge-conflict \
#       bash scripts/answers.sh
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=mambaorg/micromamba:2.0.5 /bin/micromamba /usr/local/bin/micromamba

WORKDIR /workspace
COPY environment.yaml .
RUN micromamba create -y -n tkc -f environment.yaml && micromamba clean -a -y
ENV PATH=/opt/conda/envs/tkc/bin:$PATH

COPY . .
ARG COMMIT
ENV TKC_COMMIT=$COMMIT
CMD ["bash"]
