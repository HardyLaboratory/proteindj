# PartialCraft container

[PartialCraft](https://github.com/HardyLaboratory/PartialCraft) is a BindCraft fork adding
partial-hallucination design modes and loss terms that say something about a design beyond
"it binds". This image carries its full design environment: JAX on CUDA, **PyRosetta**,
ColabDesign pinned to the commit the fork is based on,
[nudgeMPNN](https://github.com/HardyLaboratory/NudgeMPNN) for the developability terms, and
a PartialCraft checkout at `/opt/BindCraft`.

Unlike `bindcraft.def`, which uses FreeBindCraft, this one needs PyRosetta: PartialCraft
scores interfaces through `functions/pyrosetta_utils.py` and `src/scoring/rosetta_scorer.py`
and has no PyRosetta-free code path, so without it the pipeline runs its GPU stages and then
fails at scoring. PyRosetta is free for academic use under the licence accepted at download
and licensed separately for commercial use.

| File | What it is |
| --- | --- |
| [`build_env_core.sh`](build_env_core.sh) | The expensive half of the recipe: OS packages, Miniforge, the conda environment, ColabDesign. |
| [`partialcraft.conda.lock`](partialcraft.conda.lock) | The conda environment as 447 exact URLs with md5s. Installed as-is, so no solve runs and the environment is the one that was tested. |
| [`build_env_app.sh`](build_env_app.sh) | The half that changes often: nudgeMPNN, the checkout, the shim, the AF2 parameters, cleanup and the checks. |
| [`../partialcraft.def`](../partialcraft.def) | Apptainer build, which `build_containers.sh` runs. |
| [`Dockerfile`](Dockerfile) | The same steps for a Docker daemon, when a registry image is wanted instead of a local `.sif`. |

The steps live in those two scripts rather than inline in the `.def`, so that both routes
run byte-identical commands and neither can drift from the other.

## Using it

```bash
apptainer run --nv \
    --bind /path/to/params:/opt/af2/params \
    partialcraft.sif python -u /opt/BindCraft/bindcraft_refactored.py \
        --settings ./settings_target/PDL1.json \
        --filters ./settings_filters/default_filters.json \
        --advanced ./settings_advanced/default_4stage_multimer.json
```

Set `af_params_dir` in the advanced settings to wherever the AlphaFold2 parameters are.
They are not in the image unless the `weights` step was enabled, which puts them at
`/opt/af2/params` and adds about 5.3 GB.

To run a working tree instead of the baked checkout, bind it over `/opt/BindCraft`. Every
run prints a provenance block naming the engine root, its git HEAD and whether the tree is
dirty — read it to confirm the mount took effect.

## Building

Both PartialCraft and nudgeMPNN are private, so the build needs a token with read access,
and the baked revisions are recorded in the image as `PARTIALCRAFT_REV` and `NUDGEMPNN_REV`.

```bash
cd apptainer
APPTAINERENV_GITHUB_TOKEN="$(gh auth token)" apptainer build --fakeroot partialcraft.sif partialcraft.def
```

`build_containers.sh` submits this as a cluster job like the others; `upload_containers.sh`
pushes the resulting `.sif` with the rest.

For an OCI image instead:

```bash
export DOCKER_BUILDKIT=1
docker build -f apptainer/partialcraft/Dockerfile \
    --platform linux/amd64 \
    --secret id=gh_token,env=GITHUB_TOKEN \
    -t ghcr.io/hardylaboratory/partialcraft:dev apptainer/partialcraft
```

Add `--build-arg WITH_WEIGHTS=1` to bake in the parameters.

### Updating the pinned environment

`partialcraft.conda.lock` is what makes two builds of the same revision produce the same
environment. To move it forward, build once with the lock off, then read the result back:

```bash
# resolve afresh
docker build -f apptainer/partialcraft/Dockerfile --platform linux/amd64 \
    --build-arg PARTIALCRAFT_LOCK=0 --secret id=gh_token,env=GITHUB_TOKEN \
    -t partialcraft:relock apptainer/partialcraft
# read the new pins out of it and commit them
docker run --rm partialcraft:relock bash /build_env_core.sh lock \
    > apptainer/partialcraft/partialcraft.conda.lock
```

`APPTAINERENV_PARTIALCRAFT_LOCK=0` does the same for an apptainer build, with
`apptainer exec partialcraft.sif bash /build_env_core.sh lock` to read it back.

### Things this recipe does deliberately

- **The environment is installed from the lock, not resolved.** Two builds a month apart
  otherwise differ, which for an image that produces published designs is not a detail.
  Skipping the solve also takes several minutes off the conda step: measured 365 s from the
  lock against 641 s resolving.
- **`CONDA_OVERRIDE_CUDA=12.8`.** Only matters when resolving, which is why the lock also
  removes the trap: a build host has no GPU, so conda cannot detect the `__cuda` virtual
  package and resolves the **CPU** jaxlib — an image that imports cleanly, reports no
  device, and runs every trajectory on CPU. Either way the build reads the linked jaxlib's
  variant out of `conda-meta` and fails if it is not a CUDA build.
- **nudgeMPNN is installed from a clone, not `pip install git+https://<token>@…`.** pip
  writes the URL it was given into the installed `dist-info/direct_url.json`, which would
  bake the credential into the image. The step clones with the token, installs from the
  local path, removes the clone, and then fails the build if a credential is found anywhere
  in the installed metadata.
- **ColabDesign is pinned to `e31a56f`**, the commit `src/custom_design/colabdesign` was
  forked from. That partial copy patches individual files and inherits the rest through the
  model class's MRO, so both halves have to come from one upstream state. PyPI carries a
  single ColabDesign release that predates the fork base by two and a half years.
- **One step per layer, and the recipe in two files.** For the OCI route a layer's cache
  key covers every file copied in above it, so with a single recipe file at the bottom,
  editing a check in the last step invalidates the conda layer and re-runs a 16-minute,
  4 GB install. `build_env_app.sh` is copied in after the conda layer. Editing the package
  list in `build_env_core.sh` still rebuilds everything beneath it, which is correct.
- **`verify` runs last and asserts rather than hopes:** every runtime module imports,
  the jaxlib variant is a CUDA build, and `functions/dssp` and `functions/DAlphaBall.gcc`
  are executable with their shared libraries resolved — the scoring stage execs those two
  directly, so a missing library would otherwise surface only at the end of a design run.

The published image was verified on a GPU before release: `jax 0.6.0` reporting
`[CudaDevice(id=0)]` with a matmul on `cuda:0`, PyRosetta 2026.47 initialising with
`-corrections::beta_nov16` and `-holes:dalphaball`, mkdssp 2.0.4 running, and nudgeMPNN
importing.
