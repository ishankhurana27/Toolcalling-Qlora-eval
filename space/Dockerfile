# Hugging Face Docker Space: Gradio app + two llama-server processes (GGUF on CPU).
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv curl ca-certificates libgomp1 libcurl4t64 \
    && rm -rf /var/lib/apt/lists/*

# Official llama.cpp CPU build. It picks CPU kernels at runtime (DECISIONS.md 35).
ARG LLAMA_TAG=b13304
RUN curl -fsSL -o /tmp/llama.tgz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
    && mkdir -p /opt/llama && tar -xzf /tmp/llama.tgz -C /opt/llama --strip-components=1 && rm /tmp/llama.tgz
ENV LD_LIBRARY_PATH=/opt/llama

RUN python3 -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# Spaces run as uid 1000 (`ubuntu` in this image).
USER ubuntu
ENV HOME=/home/ubuntu PATH=/opt/venv/bin:$PATH PYTHONPATH=/home/ubuntu/app PYTHONUNBUFFERED=1
WORKDIR /home/ubuntu/app
COPY --chown=ubuntu . .
EXPOSE 7860
CMD ["bash", "start.sh"]
