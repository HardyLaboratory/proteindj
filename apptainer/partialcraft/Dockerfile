# PartialCraft container, PyRosetta stack — OCI route.
#
# The same recipe ../partialcraft.def builds: both call build_env_core.sh and
# build_env_app.sh, so the apptainer image and the OCI image cannot drift apart. Use this
# one when you want a registry image (and `apptainer pull docker://…` on the cluster)
# rather than a .sif built on the cluster itself.
#
# Build on linux/amd64. On Apple silicon every step runs under qemu, which is slow enough
# to be worth avoiding.
#
#   export DOCKER_BUILDKIT=1
#   docker build -f apptainer/partialcraft/Dockerfile \
#       --platform linux/amd64 \
#       --secret id=gh_token,env=GITHUB_TOKEN \
#       --build-arg PARTIALCRAFT_REV=main \
#       -t ghcr.io/hardylaboratory/partialcraft:dev apptainer/partialcraft
#
# Add `--build-arg WITH_WEIGHTS=1` to bake in the AlphaFold2 parameters (~5.3 GB).
FROM nvidia/cuda:12.8.0-base-ubuntu24.04

ARG PARTIALCRAFT_REV=main
ARG PARTIALCRAFT_REPO=https://github.com/HardyLaboratory/PartialCraft.git
ARG WITH_WEIGHTS=0
# No GPU during a build, so the solver cannot see __cuda and would pick the CPU jaxlib,
# which silently runs every trajectory on CPU.
ARG CONDA_OVERRIDE_CUDA=12.8
# Set to 0 to ignore the lock and resolve the package list instead, which is how a new
# lock is made; see build_env_core.sh.
ARG PARTIALCRAFT_LOCK=
ENV PARTIALCRAFT_REPO=${PARTIALCRAFT_REPO} \
    CONDA_OVERRIDE_CUDA=${CONDA_OVERRIDE_CUDA} \
    PARTIALCRAFT_LOCK=${PARTIALCRAFT_LOCK} \
    DEBIAN_FRONTEND=noninteractive

# One RUN per step: each is a cache layer. The recipe arrives in two halves, the second
# only after the conda layer, so editing the clone or the checks does not invalidate a
# 16-minute install — a layer's cache key covers every file copied in above it.
COPY build_env_core.sh /build_env_core.sh
# An input to the conda step, hence above it: editing the lock should rebuild that layer.
COPY partialcraft.conda.lock /partialcraft.conda.lock
RUN bash /build_env_core.sh apt
RUN bash /build_env_core.sh miniforge
RUN bash /build_env_core.sh condaenv
RUN bash /build_env_core.sh colabdesign

COPY build_env_app.sh /build_env_app.sh
# nudgeMPNN is a private repository, so this step needs the token as well.
RUN --mount=type=secret,id=gh_token \
    GITHUB_TOKEN="$(cat /run/secrets/gh_token 2>/dev/null || true)" \
    bash /build_env_app.sh nudgempnn
# The token is a build secret, never a layer: --mount=type=secret keeps it out of the image.
RUN --mount=type=secret,id=gh_token \
    PARTIALCRAFT_REV=${PARTIALCRAFT_REV} \
    GITHUB_TOKEN="$(cat /run/secrets/gh_token 2>/dev/null || true)" \
    bash /build_env_app.sh code
RUN bash /build_env_app.sh shim
RUN if [ "$WITH_WEIGHTS" = "1" ]; then bash /build_env_app.sh weights; fi
RUN bash /build_env_app.sh clean && bash /build_env_app.sh verify

ENV PATH=/opt/conda/envs/BindCraft/bin:/opt/conda/condabin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CONDA_PREFIX=/opt/conda/envs/BindCraft \
    CONDA_DEFAULT_ENV=BindCraft \
    BASH_ENV=/opt/etc/bashrc

LABEL org.opencontainers.image.source=https://github.com/HardyLaboratory/PartialCraft \
      org.opencontainers.image.description="PartialCraft: BindCraft fork with partial hallucination and nudge losses" \
      org.opencontainers.image.licenses="MIT AND PyRosetta-academic"

WORKDIR /opt/BindCraft
ENTRYPOINT ["/opt/entrypoint.sh"]
