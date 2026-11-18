#!/usr/bin/env bash
# Shared prologue and the expensive half of the PartialCraft container recipe.
#
# Split in two on purpose. A build caches one layer per step, and a layer's cache key
# includes the files copied in above it — so when the whole recipe was one file added
# before the first step, editing a check in the *last* step invalidated the conda layer
# and re-ran a 16-minute, 4 GB install. This file holds the steps whose inputs rarely
# change; build_env_app.sh is copied in *after* them and holds the rest, so editing the
# clone, the shim, the cleanup or the checks costs about a minute rather than twenty.
# Editing the package list below still correctly rebuilds everything beneath it.
#
# Both build routes run these same steps, so the two cannot drift apart:
#
#   apptainer/partialcraft.def            apptainer build (what build_containers.sh runs)
#   apptainer/partialcraft/Dockerfile     docker/podman/buildx build, for an OCI image
#
# Usage: build_env_core.sh <step>
#   apt            OS packages needed to build (and ffmpeg's runtime deps)
#   miniforge      conda + mamba at /opt/conda, conda-forge only
#   condaenv       the BindCraft env, incl. PyRosetta from conda.graylab.jhu.edu
#   colabdesign    ColabDesign at the pinned fork-base commit, --no-deps
#   lock           print the current env as an explicit lock (run inside a built image)
#
# Sourced by build_env_app.sh for the variables below, which is why the dispatch at the
# foot of this file runs only when it is executed rather than sourced.
#
# Environment:
#   PARTIALCRAFT_LOCK   path to an explicit conda lock (default /partialcraft.conda.lock).
#                       When the file is there, condaenv installs exactly those URLs and
#                       no solve runs: the environment is then reproducible, and the step
#                       is several minutes shorter. Set PARTIALCRAFT_LOCK=0 to ignore it
#                       and resolve the package list below instead, which is how a new
#                       lock is made -- build with it off, then run the `lock` step inside
#                       the built image and commit what it prints.
#   CONDA_OVERRIDE_CUDA CUDA version claimed to the solver (default 12.8). Only matters
#                       when solving: a build host has no GPU, so conda cannot detect
#                       __cuda and would resolve the CPU jaxlib, which silently runs
#                       every trajectory on CPU. A lock cannot make that mistake, since
#                       it names the CUDA build by URL.
set -euo pipefail

PARTIALCRAFT_REPO="${PARTIALCRAFT_REPO:-https://github.com/HardyLaboratory/PartialCraft.git}"
PARTIALCRAFT_REV="${PARTIALCRAFT_REV:-main}"
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.8}"
export DEBIAN_FRONTEND=noninteractive
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MAMBA_NO_BANNER=1

CONDA=/opt/conda
ENV_DIR=$CONDA/envs/BindCraft
LOCK="${PARTIALCRAFT_LOCK:-/partialcraft.conda.lock}"

step_apt() {
    apt-get -q update
    apt-get install --no-install-recommends -y \
        ca-certificates curl wget git bzip2 pigz aria2
    rm -rf /var/lib/apt/lists/*
}

step_miniforge() {
    # Miniforge is conda-forge-only, so no Anaconda main-channel terms apply, and it
    # ships mamba, whose solver does this environment in a fraction of conda's time.
    curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge.sh -b -p "$CONDA"
    rm -f /tmp/miniforge.sh
    # Never read a user-level .condarc from the build host, and keep downloads parallel.
    "$CONDA/bin/conda" config --system --set always_yes true
    "$CONDA/bin/conda" config --system --set channel_priority flexible
}

step_condaenv() {
    # Two ways in. The lock is the default: exact URLs with md5s, so the environment is
    # byte-for-byte the one that was tested and no solve runs at all. Without it the
    # package set below is resolved instead -- the same set install_bindcraft.sh installs,
    # with the CUDA jaxlib variant pinned explicitly. Either way PyRosetta comes from the
    # Gray Lab channel: free for academic use under the licence accepted at download,
    # licensed separately for commercial use.
    if [ "$LOCK" != "0" ] && [ -f "$LOCK" ]; then
        echo "installing from lock: $LOCK ($(grep -cE '^https' "$LOCK") packages)"
        "$CONDA/bin/mamba" create -n BindCraft -y --file "$LOCK"
    else
        echo "no lock in use; resolving the package list"
        "$CONDA/bin/mamba" create -n BindCraft python=3.10 -y
        "$CONDA/bin/mamba" install -n BindCraft -y \
            -c conda-forge -c nvidia --channel https://conda.graylab.jhu.edu \
            pip pandas matplotlib 'numpy<2.0.0' biopython scipy pdbfixer seaborn \
            libgfortran5 tqdm jupyter ffmpeg pyrosetta fsspec py3dmol git \
            chex dm-haiku 'flax<0.10.0' dm-tree joblib ml-collections immutabledict optax \
            'jax>=0.4,<=0.6.0' 'jaxlib>=0.4,<=0.6.0=*cuda*' cuda-nvcc cudnn
    fi
    # Fail the build here rather than at the first design run. The environment is read
    # once into a variable rather than piped: `cmd | grep -q` under `set -o pipefail`
    # fails the whole pipeline when grep's early exit hands the writer a SIGPIPE, which
    # reads as "package missing" on a build where nothing is wrong.
    local listing
    listing="$("$CONDA/bin/conda" list -n BindCraft)"
    for pkg in pyrosetta jaxlib jax cuda-nvcc cudnn pdbfixer biopython git; do
        grep -qE "^${pkg}[[:space:]]" <<<"$listing" \
            || { echo "ERROR: $pkg missing from the BindCraft environment" >&2; exit 1; }
    done
    # A build host has no GPU, so without CONDA_OVERRIDE_CUDA the solver happily picks the
    # CPU jaxlib, and the only symptom is every trajectory running on CPU at run time. The
    # variant is in the build string, e.g. jaxlib-0.6.0-cuda126py310hec873cc_200.
    #
    # Read from conda-meta, not from `conda list`: recent Miniforge ships the conda-pypi
    # plugin, which prints a second, PyPI-shaped row (build `pypi_0`) for a package that
    # also exists on PyPI. Both rows describe the one linked package, so parsing the
    # listing reports whichever row happens to come first.
    local jaxlib_meta
    jaxlib_meta="$(cd "$ENV_DIR/conda-meta" 2>/dev/null && echo jaxlib-*.json || true)"
    echo "jaxlib conda-meta record: ${jaxlib_meta:-<none>}"
    echo "conda list rows for jaxlib:"
    grep -E "^jaxlib[[:space:]]" <<<"$listing" || true
    case "$jaxlib_meta" in
        *cuda*) ;;
        *) echo "ERROR: jaxlib is not a CUDA build: ${jaxlib_meta:-<none>}" >&2
           exit 1 ;;
    esac
}

step_colabdesign() {
    # Pinned to the commit src/custom_design/colabdesign was forked from. That partial
    # copy patches individual files and inherits the rest through the model class's MRO,
    # so both halves have to come from one upstream state.
    "$ENV_DIR/bin/pip" install --no-deps \
        'colabdesign @ git+https://github.com/sokrypton/ColabDesign.git@e31a56fe1d9b4de25c8697f3a28b75892941cc72'
    "$ENV_DIR/bin/python" -c "import colabdesign"
}

step_lock() {
    # Run inside a built image; redirect into partialcraft.conda.lock and commit it.
    # Conda packages only: ColabDesign and nudgeMPNN are pip steps of their own, each
    # already pinned to a commit, so they are not this file's job.
    "$CONDA/bin/conda" list -n BindCraft --explicit --md5
}

# Only dispatch when executed; build_env_app.sh sources this file for the variables.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    case "${1:-}" in
        apt|miniforge|condaenv|colabdesign|lock) "step_$1" ;;
        *) echo "usage: $0 {apt|miniforge|condaenv|colabdesign|lock}" >&2; exit 2 ;;
    esac
fi
