# InferScope server image. UNTESTED: Docker is not installed on the machine this was written on,
# so this file has never been built. Build it somewhere with Docker and report any error.
#
# CPU image (default):
#   docker build -t inferscope .
#   docker run --rm -p 8000:8000 -v hf-cache:/models inferscope --model Qwen/Qwen2.5-0.5B-Instruct
# GPU image: start from a CUDA-enabled PyTorch image instead (pick a tag from Docker Hub that
# matches your driver) and run the container with `--gpus all` (needs NVIDIA Container Toolkit):
#   docker build --build-arg BASE=pytorch/pytorch:<tag> --build-arg TORCH_INDEX= -t inferscope-gpu .
ARG BASE=python:3.11-slim
FROM ${BASE}

# For the CPU image, install the small CPU-only PyTorch wheel (the default PyPI wheel on Linux
# bundles CUDA and is several GB). Set TORCH_INDEX to empty for a GPU base that already has torch.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

# Model files are downloaded at run time into /models; mount a volume there to keep them.
ENV HF_HOME=/models \
    PYTHONUNBUFFERED=1
RUN if [ -n "$TORCH_INDEX" ]; then pip install --no-cache-dir torch --index-url "$TORCH_INDEX"; fi \
 && pip install --no-cache-dir ".[serve]" \
 && useradd --create-home appuser && mkdir /models && chown appuser /models
USER appuser

EXPOSE 8000
# Python (not curl) so the slim image needs no extra packages.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# 0.0.0.0 inside the container so the published port works; the CLI default is 127.0.0.1.
ENTRYPOINT ["python", "-m", "inferscope", "serve", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--model", "Qwen/Qwen2.5-0.5B-Instruct", "--chat-template"]
