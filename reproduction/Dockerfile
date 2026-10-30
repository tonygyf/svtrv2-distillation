FROM nvcr.io/nvidia/pytorch@sha256:b5541f591b87e68d3883040bfdbf89707bd6f80e2e38b95411c9ff3e1cb63eeb
COPY reproduction/requirements.txt /tmp/svtr-requirements.txt
RUN pip install --no-cache-dir -r /tmp/svtr-requirements.txt && \
    pip install --no-cache-dir --no-deps imgaug==0.4.0
ENV OMP_NUM_THREADS=8 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
