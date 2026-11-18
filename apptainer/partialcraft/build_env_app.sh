#!/usr/bin/env bash
# The cheap half of the PartialCraft container recipe: everything whose inputs change
# often. Copied into the image *after* the conda layer, so editing anything here does not
# invalidate it (see the header of build_env_core.sh).
#
# Usage: build_env_app.sh <step>
#   nudgempnn      nudgeMPNN, the developability terms, --no-deps
#   code           PartialCraft checkout at /opt/BindCraft
#   shim           activation shim + entrypoint
#   weights        AlphaFold2 parameters into /opt/af2/params (the -weights tag only)
#   clean          drop caches
#   verify         assert the environment is what was asked for; run last
#
# Environment:
#   PARTIALCRAFT_REV    git revision to bake in (default: main)
#   NUDGEMPNN_REV       nudgeMPNN revision (default: main)
#   PARTIALCRAFT_REPO   clone URL (default: the HardyLaboratory repo)
#   GITHUB_TOKEN        read access for the two clones; both repos are private
set -euo pipefail

# shellcheck source=build_env_core.sh
. "$(dirname "${BASH_SOURCE[0]}")/build_env_core.sh"

step_nudgempnn() {
    # nudgeMPNN holds the developability terms: biases added to ProteinMPNN's output
    # logits. ProteinMPNN itself is unmodified and nothing is retrained, so this ships no
    # weights, and --no-deps is right because the patched decode loop needs only jax,
    # haiku and ColabDesign, all installed above.
    #
    # Installed from a clone rather than from `pip install git+https://<token>@...`,
    # because pip writes the URL it was given into the installed
    # dist-info/direct_url.json, which would bake the credential into the image.
    local url="https://github.com/HardyLaboratory/NudgeMPNN.git"
    if [ -n "${GITHUB_TOKEN:-}" ]; then
        url="https://x-access-token:${GITHUB_TOKEN}@github.com/HardyLaboratory/NudgeMPNN.git"
    fi
    rm -rf /tmp/nudgempnn-src
    git clone --filter=blob:none "$url" /tmp/nudgempnn-src
    git -C /tmp/nudgempnn-src checkout --detach "${NUDGEMPNN_REV:-main}"
    git -C /tmp/nudgempnn-src rev-parse HEAD > /opt/NudgeMPNN.rev
    "$ENV_DIR/bin/pip" install --no-deps /tmp/nudgempnn-src
    rm -rf /tmp/nudgempnn-src
    "$ENV_DIR/bin/python" -c "import nudgempnn; print('nudgempnn', getattr(nudgempnn, '__version__', 'unknown'))"
    # The optional `esm` term needs a converted ESM-2 checkpoint, produced once with
    # `python -m nudgempnn.esm.convert`. Not fetched here: 2.6 GB, and off by default.
    # Fail loudly if the credential survived anywhere in the installed metadata.
    if grep -rl "x-access-token" "$ENV_DIR/lib/python3.10/site-packages" >/dev/null 2>&1; then
        echo "ERROR: a credential leaked into the installed package metadata" >&2
        exit 1
    fi
}

step_code() {
    local url="$PARTIALCRAFT_REPO"
    if [ -n "${GITHUB_TOKEN:-}" ]; then
        url="https://x-access-token:${GITHUB_TOKEN}@${PARTIALCRAFT_REPO#https://}"
    fi
    rm -rf /opt/BindCraft
    git clone --filter=blob:none "$url" /opt/BindCraft
    git -C /opt/BindCraft checkout --detach "$PARTIALCRAFT_REV"
    # Strip the credential out of the baked .git config; the run-time provenance block
    # only needs HEAD and the dirty flag.
    git -C /opt/BindCraft remote set-url origin "$PARTIALCRAFT_REPO"
    chmod +x /opt/BindCraft/functions/dssp /opt/BindCraft/functions/DAlphaBall.gcc
    git -C /opt/BindCraft rev-parse HEAD > /opt/BindCraft.rev
}

step_shim() {
    mkdir -p /opt/etc
    cat > /opt/etc/bashrc <<'EOF'
#!/bin/bash
. /opt/conda/etc/profile.d/conda.sh
conda activate BindCraft
EOF
    chmod +x /opt/etc/bashrc
    cat > /opt/entrypoint.sh <<'EOF'
#!/bin/bash
# Activates the BindCraft environment, then runs whatever was asked of the container.
# With no arguments it drops into a shell with the environment live.
. /opt/conda/etc/profile.d/conda.sh
conda activate BindCraft
cd "${PARTIALCRAFT_WORKDIR:-/opt/BindCraft}"
if [ "$#" -eq 0 ]; then
    exec /bin/bash --norc
fi
exec "$@"
EOF
    chmod +x /opt/entrypoint.sh
}

step_weights() {
    # ~5.3 GB. colabdesign's data_dir wants the directory *containing* params/, so the
    # archive unpacks to /opt/af2/params and runs set af_params_dir=/opt/af2/params.
    # aria2c with 8 connections saturates a cloud NIC where a single wget stream does not.
    mkdir -p /opt/af2/params
    aria2c -x8 -s8 -j8 --file-allocation=none --summary-interval=0 \
        -d /tmp -o af2.tar \
        "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
    tar -xf /tmp/af2.tar -C /opt/af2/params
    rm -f /tmp/af2.tar
    [ -f /opt/af2/params/params_model_5_ptm.npz ] \
        || { echo "ERROR: AlphaFold2 parameters did not unpack" >&2; exit 1; }
}

step_clean() {
    "$CONDA/bin/conda" clean -a -y
    rm -rf /opt/conda/pkgs/* ~/.cache/pip ~/.cache/conda /tmp/* /var/tmp/* 2>/dev/null || true
    find "$ENV_DIR" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
    find "$ENV_DIR" -name '*.pyc' -delete 2>/dev/null || true
    # jupyter pulls in ~90 MB of static web assets no design run touches.
    rm -rf "$ENV_DIR/share/jupyter/lab/staging" 2>/dev/null || true
    apt-get clean 2>/dev/null || true
}

step_verify() {
    # Importable without a GPU; jax.devices() is deliberately not called, since a build
    # host has no card and the CUDA plugin would abort.
    "$ENV_DIR/bin/python" - <<'EOF'
import importlib, sys
for mod in ("jax", "jaxlib", "numpy", "pandas", "scipy", "Bio", "pdbfixer",
            "colabdesign", "nudgempnn", "pyrosetta", "matplotlib"):
    importlib.import_module(mod)
import jax
print("jax", jax.__version__)
# jax.devices() is deliberately not called: a build host has no card, and the CUDA
# plugin aborts rather than returning an empty list. The conda-meta record names the
# variant that was installed, which is the fact worth asserting here.
import glob, os
meta = glob.glob(os.path.join(sys.prefix, "conda-meta", "jaxlib-*.json"))
assert meta, "no jaxlib conda-meta record"
names = [os.path.basename(m) for m in meta]
assert any("cuda" in n for n in names), f"jaxlib is not a CUDA build: {names}"
print("cuda jaxlib ok:", names[0])
EOF
    test -x /opt/BindCraft/functions/dssp
    test -x /opt/BindCraft/functions/DAlphaBall.gcc
    # The scoring stage execs these two directly; a missing shared library here is a
    # failure that only shows up at the end of a design run.
    for b in /opt/BindCraft/functions/dssp /opt/BindCraft/functions/DAlphaBall.gcc; do
        echo "--- ldd $b"; ldd "$b" || true
    done
    "$ENV_DIR/bin/git" --version
    echo "verify: ok"
}

case "${1:-}" in
    nudgempnn|code|shim|weights|clean|verify) "step_$1" ;;
    *) echo "usage: $0 {nudgempnn|code|shim|weights|clean|verify}" >&2; exit 2 ;;
esac
