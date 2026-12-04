# The training image, as in hybrid-mup.def. Build from the repository root:
#   docker build -f container/Dockerfile -t hybrid-mup:latest .
FROM nvcr.io/nvidia/pytorch:25.02-py3

COPY container/requirements.txt container/constraints.txt container/install.sh container/test_install.py /opt/hybrid-mup/
RUN bash /opt/hybrid-mup/install.sh /opt/hybrid-mup/requirements.txt /opt/hybrid-mup/constraints.txt --with-mamba \
 && python /opt/hybrid-mup/test_install.py --import-only

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 CUDA_MODULE_LOADING=LAZY NCCL_DEBUG=WARN \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Run with --user, the container has no account for the uid: without a writable HOME and a user
# name, Triton has no cache directory and importing flash-linear-attention fails (its
# torch.compile asks for the user name). Apptainer runs as the host user and needs neither.
ENV HOME=/tmp USER=hybrid-mup
