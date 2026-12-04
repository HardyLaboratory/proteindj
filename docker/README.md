# Container recipes

`Dockerfile.partialcraft.dockerfile` builds PartialCraft **without PyRosetta**, so it can
be used by a ProteinDJ release that is commercial-use clean. It replaces the earlier
`apptainer/partialcraft.def`, which carried PyRosetta from the Gray Lab channel.

It follows the shape of `Dockerfile.bindcraft.dockerfile` on the `containerrebuild` branch
of JoshuaMHardy/proteindj: multi-stage with a CUDA and a ROCm base, Miniforge pinned, one
env YAML per backend, and the conda env on `PATH` rather than activated, because apptainer
ignores `ENTRYPOINT`. Two things differ, both forced by PartialCraft:

- **ColabDesign is pinned to `e31a56fe`**, not `8fd167de`. `src/custom_design/colabdesign`
  in PartialCraft is a partial copy that patches individual files and inherits the rest
  through the model class's MRO, so both halves have to come from one upstream state.
- **nudgeMPNN is installed**, for PartialCraft's developability terms.

PyRosetta is absent, and the build fails if it can be imported — that assertion is the
licence claim the image exists to make.

## How PartialCraft runs here

PartialCraft gained `--no-pyrosetta` (HardyLaboratory/PartialCraft#4), named to match
FreeBindCraft's flag, so a ProteinDJ module can drive either tool identically. In free mode
it uses FreeBindCraft's substitutes — OpenMM/PDBFixer relax, FreeSASA, `sc`, FASPR — which
are vendored in PartialCraft's `functions/` along with `DAlphaBall.gcc` and `dssp`.

Eight interface columns (`Binder_Energy_Score`, `dG`, `PackStat`, `dG/dSASA`,
`n_InterfaceHbonds`, `n_InterfaceUnsatHbonds` and the two Hbond percentages) are
FreeBindCraft's placeholder constants in this mode rather than measurements, exactly as on
the `bc_*` path. The run prints which ones on startup. ProteinDJ reads none of them: with
`enable_mpnn = False` and `no_filters.json` it consumes `Trajectory/Relaxed/*.pdb` and five
columns of `trajectory_stats.csv` — `InterfaceResidues`, `Length`, `pLDDT`, `Target_RMSD`,
`TrajectoryTime` — none of which PyRosetta computed.

## Build

Both PartialCraft and nudgeMPNN are private, so the build needs a token with read access.
Pin `PARTIALCRAFT_REV` to a revision rather than a branch: a branch name gives a stale
cached layer when the branch moves.

```bash
export DOCKER_BUILDKIT=1 GITHUB_TOKEN="$(gh auth token)"
docker build -f docker/Dockerfile.partialcraft.dockerfile \
    --platform linux/amd64 \
    --secret id=gh_token,env=GITHUB_TOKEN \
    --build-arg PARTIALCRAFT_REV=<sha> \
    -t ghcr.io/hardylaboratory/partialcraft:v2 docker/
```

The AlphaFold2 parameters are not in the image; bind them and set `af_params_dir`, as the
BindCraft path does with `/af2params`.

## Smoke test

This repo has no `docker/smoke/` yet. When the `containerrebuild` layout lands, add a case
to its `smoke_test.sh`:

```bash
    partialcraft)
        check_jax
        python -c "import colabdesign, nudgempnn, openmm, freesasa, pdbfixer"
        ! python -c "import pyrosetta" 2>/dev/null
        test -f /opt/BindCraft/bindcraft_refactored.py
        ;;
```

## What has been verified

Built and run on a GPU before this PR, with the parameters bound rather than baked:

- `import pyrosetta` raises `ImportError`; `functions.PYROSETTA_AVAILABLE` is `False`;
  `make_scorer` returns `FreeScorer` and `pyrosetta` is absent from `sys.modules`.
- `jax 0.6.2` reports `[CudaDevice(id=0)]`.
- A real trajectory against the shipped PD-L1 example, driven as ProteinDJ drives it
  (`enable_mpnn=False`, `no_filters.json`), wrote `Trajectory/Relaxed/*.pdb` and a
  `trajectory_stats.csv` carrying all five columns above.
