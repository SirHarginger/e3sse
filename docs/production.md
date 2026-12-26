# Production guide

How the full run works: storage, environments, stages, resources, provenance and recovery. For the short version, see the [README](../README.md). For the dataset audit, protocol freeze and Study-1 internals, see [workflow.md](workflow.md).

One resumable command drives the whole pipeline. It is a thin orchestrator (`src/e3sse/production/`) over the tested stage runners and never reimplements a scientific method:

```bash
python scripts/run_e3sse_production.py --config configs/production_execution.json --stage all --resume
```

## Before you start

### Storage root

`$E3SSE_ROOT` is the directory that holds `data/`, `outputs/`, `logs/` and `scratch/`. The committed configurations contain absolute paths, and their SHA-256 hashes are part of the run identity, so `$E3SSE_ROOT` must be the root written in `configs/server.json`:

```bash
export E3SSE_ROOT=$(python -c "import json; print(json.load(open('configs/server.json'))['paths']['data_root'].removesuffix('/data'))")
export TMPDIR="$E3SSE_ROOT/scratch"     # keep temporary files off a RAM-backed /tmp
```

Clone the repository there, or create that directory and link your storage to it. If you edit the paths instead, you are starting a new protocol with a new run ID.

### Pinned evidence

The freeze accepts only evidence whose SHA-256 matches the values in `configs/protocol_freeze.json` and `configs/reliability_gated_internal_freeze_protocol.json`: the G0 audit, the MPLiTrj provenance index, unit evidence, model smoke reports, environment locks, embedding-capability reports and the parent protocol. There are two ways to provide it:

- **Use the released evidence.** Unpack it under `$E3SSE_ROOT/outputs`. The scientific rules stay identical; a new commit still gets its own run ID.
- **Regenerate it.** Reports record timestamps and the Git commit, so their hashes change. Review them, update the pins in both files, commit, and expect a new protocol ID. The generating commands are in [workflow.md](workflow.md).

The protocol of the published run is `ddcca58a0845...`, layered on the historical registration-gated protocol `5f9aa7117dbc...` by exact ID and file hash. No external registration is required and pre-registration is not claimed.

### Environments and checkpoints

- **Project environment:** `pip install -e ".[dev,figures]"` in `.venv`. It holds no interatomic-potential package. The exact packages that finished the published run are listed under `project_environment.executor_distributions` in the records in `configs/amendments/`.
- **Model environments:** `~/.venvs/<env>` (Python 3.11.16), one per package version, rebuilt only from the lock files pinned in `configs/protocol_freeze.json` (table in [workflow.md](workflow.md#static-freeze-production-evidence-and-model-smoke-tests)). Model work runs with each environment's own interpreter, `PYTHONPATH=src` and `PYTHONNOUSERSITE=1`. Production never installs or upgrades a package. A missing interpreter is reported as missing evidence.
- **BVSE environment:** `~/.venvs/e3sse-ions-0.4.1` (`runners.bvse.python`), Python 3.11 with `ions==0.4.1`, its undeclared `pyyaml`, and the ASE, numpy and pymatgen it resolves, built from its own lock file. The recipe (`bvse_recipe`) is the generation method reconstructed from the nebDFT2k archive: BVAnalyzer oxidation states, `SaddleFinder.run` without endpoint relaxation, 5 or 7 images by hop length. See [bvse_reproduction_reconstruction.md](research/bvse_reproduction_reconstruction.md).
- **Checkpoints:** download each `checkpoint_url` in `configs/protocol_freeze.json`, then record where the files are:

  ```bash
  python scripts/inventory_model_checkpoints.py --config configs/protocol_freeze.json \
      --search-root "$E3SSE_ROOT/outputs/model_checkpoints" --search-root ~/.cache --search-root ~/.venvs \
      --output "$E3SSE_ROOT/outputs/model_checkpoints/checkpoint_inventory.json"
  ```

  Preflight re-hashes every checkpoint against the registry `weights_sha256`, and every model load verifies it again.

## Run sequence

Use a clean worktree at a reviewed commit. Everything after step 1 needs the full datasets, environments and checkpoints.

```bash
bash .agents/scripts/validate_repo.sh
PROD="python scripts/run_e3sse_production.py --config configs/production_execution.json"

$PROD --stage all --dry-run > "$TMPDIR/production_dry_run.json"      # 1. plan; launches nothing
$PROD --stage runtime_audit --resume                                 # 2. ASE/FIRE/NEB audits
$PROD --stage resource_profile --resume                              # 3. memory and throughput
$PROD --stage gate1_population_audit --resume                        # 4. structural populations
$PROD --stage preflight --resume                                     # 5. all pre-freeze evidence, then checks
$PROD --stage freeze --resume                                        # 6. internal freeze
$PROD --stage all --resume                                           # 7. full production
```

The dry run prints the resolved DAG, inputs, model runtimes, predicted allocation (or the missing resource profiles), output paths, blocking evidence and the exact commands. It reads no outcome and launches nothing. Before full inference, ESTIMATE runs the frozen Study-1 pilot gate for each model (8 frames, finite-difference force check). That is the production smoke test, and it never tunes anything. The synthetic end-to-end tests run the whole orchestrator without a model. `--max-cpus` and `--max-memory-gib` can only narrow the observed resources. The threads per worker chosen at a stage's first start stay fixed for that run.

## Stage graph

Stages and dependencies are declared in `configs/production_execution.json`. The code (`e3sse.production.stage_graph`) fixes what a configuration cannot change:

- **Outcome access.** Each stage's permitted outcome kinds (`PERMITTED_OUTCOME_ACCESS`) can only be narrowed. Every child command receives its stage's set as `E3SSE_STAGE_OUTCOME_ACCESS`, and `contracts.require_outcome_access` refuses any other outcome kind.
- **Freeze boundary.** Every pre-freeze evidence stage is an ancestor of `freeze` and reads no outcome. Every other stage descends from `freeze`, and runs only after the orchestrator has verified the frozen artifact. Verification covers its content hash, parent, frozen status, and equality with the active protocol, so a protocol edit made after the freeze is refused.
- **Freeze order.** The protocol's ordering is enforced. No ancestor of `model_selection` reads a label of the conformal-calibration systems. Calibration ML-NEB, pool ML-NEB and density-ratio weights all come before weighted selection.

| Stage | Public name | Reads | Runner |
|---|---|---|---|
| `runtime_audit`, `resource_profile`, `gate1_population_audit` | PREFLIGHT evidence | nothing | scripts (each frozen runtime) |
| `descriptor_availability`, `development_population` | PREFLIGHT: covariates, unit and development manifests | nothing | `runners.descriptors`, `runners.population` |
| `bvse_reproduction` | PREFLIGHT: BVSE paths (`ions`) and their reproduction | nothing | `runners.bvse_paths` (BVSE runtime) |
| `development_ml_neb`, `path_representation` | PREFLIGHT: development bands, path representation, support reference | nothing | `runners.ml_neb_units` (every model), `runners.representation` |
| `preflight` | PREFLIGHT | nothing | in-process aggregation |
| `freeze` | INTERNAL SCIENTIFIC FREEZE | nothing | freeze builder |
| `estimate` | ESTIMATE / CALIBRATION (Study 1) | published-train forces | Study-1 runners |
| `pilot` | seal 2: training-only pilot amendment | published-train forces (via Study 1) | `runners.pilot` |
| `family_scale` | prospective family scale | training-side forces without nebDFT2k hops | `runners.family_scale` |
| `transfer` | UNSEEN-KINETICS TRANSFER (B0-B4, B6, P1, G1) | test-side forces, evaluation barriers | `runners.transfer` (every model) |
| `reliability` | RELIABILITY (correct or abstain, P4/H6) | evaluation barriers | `runners.reliability` |
| `weight_slice_ml_neb`, `model_selection` | MODEL SELECTION | development barriers only | `runners.ml_neb_units`, `runners.model_selection` |
| `deployment_calibration`, `discovery` | calibration and pool ML-NEB (selected model) | nothing (draw → run → drop) | `runners.ml_neb_units` |
| `linear_recalibration_comparator` | B5 comparator | calibration-system barriers (after selection) | `runners.recalibration` |
| `controlled_selection` | RISK-CONTROLLED SELECTION (Study 4) | repeated-partition barriers, held-out forces | `runners.study4` (every model) |
| `density_ratio` | covariate-shift weights | nothing | `runners.density` |
| `discovery_selection` | PROSPECTIVE DISCOVERY (weighted conformal, funnel, candidates) | calibration barriers | `runners.discovery_selection` |
| `publication` | PUBLICATION BUILD | derived tables only | `runners.publication` |

Every runner is driven by `scripts/run_production_stage.py` in three phases: `prepare` and `reduce` run in the project environment (or the BVSE runtime), and `model` runs in each model's frozen runtime. Exit code 2 means missing evidence, 3 a validation failure. Runners compute only through the existing libraries, read every outcome through `RunnerContext.require_outcome` (the frozen contract plus the stage scope, and seal 2 from the pilot), and resume through `e3sse.execution` shards. Post-freeze runners read every rule from the frozen artifact.

`--stage X` runs X plus every dependency without a completion record. A blocked or failed stage stops only its dependents. By default (`freeze.require_outcome_runners_implemented: true`), the freeze also waits until every outcome-reading stage has a tested runner, so no analysis code is written after outcomes are seen. Setting it to `false` is a declared deviation, recorded with the run.

## Resources

The central scheduler (`e3sse.production.resource_scheduler`) reads the schedulable CPUs from the affinity mask and the memory from `MemAvailable`. Swap is never counted. It keeps a reserve of max(2.5 GiB, 12 % of RAM) and plans each worker at 1.35 × its measured peak RSS, so that `workers × planned RSS ≤ MemAvailable − reserve` and `workers × threads ≤ CPUs`. Among measured (processes, threads) points that fit, the highest aggregate throughput wins. Without a benchmark the PyTorch bound `threads = ⌊CPUs / workers⌋` applies, and the allocation is labelled unbenchmarked. No worker count is hard-coded. Each worker is a fresh `spawn` interpreter: OpenMP/BLAS thread variables are set before start, then `torch.set_num_threads(T)` and `set_num_interop_threads(1)` run before any model work. While `MemAvailable` sits inside the reserve, no new shard or command is launched. Threads per worker can change CPU reductions, and so a borderline ML-NEB convergence. They are therefore pinned once per run for each (model, workload) in `numerical_threads/`, and every later stage and resume uses the same count. Only the worker count follows the host. Worker count and placement never change results.

## Outputs and provenance

```text
outputs/production/<run_id>/
  run_identity.json                 scientific identity (defines run_id)
  <stage>/stage_completion.json     outputs + SHA-256, dependency records, allocation
  numerical_threads/*.json          run-level pinned threads per model/workload
  preflight/attempts/*.json         every preflight report
  freeze/internal_freeze_binding.json
  estimate/study1_softening_atlas_internal_freeze_config.json
  logs/<stage>/*.log                combined output of every child command
  invocations/*.json                host, resources, command, per-stage outcome
```

`run_id` hashes the Git commit and tree, every bound configuration, the model registry, the environment locks, the G0 manifest, the embedding evidence pins, the frozen ML-NEB settings and the project environment's installed distributions. Resource settings, paths and stage prose are recorded in `invocations/` but excluded from `run_id`. Pre-freeze evidence files are named by their content identity (`<name>-<fingerprint>.json`), so a code change writes new evidence and never collides with old, create-once evidence. Study-1 artifacts stay in their canonical root (`outputs/study1_softening_atlas/`, so the freeze builder's outcome-access scan still sees them), and the estimate stage records their manifests and SHA-256. Evidence produced before the freeze lives under `outputs/{ml_neb_runtime_audit,production_resource_profiles,gate1_linkage}/`.

## Resume, reruns and verification

- After an interruption, rerun the same command with `--resume`. Completed stages are reused only after their run ID, stage definition, dependency records and every output SHA-256 verify. Inside a stage, completed shards are reused through `e3sse.execution`. A stale or corrupt record is refused, never overwritten. Without `--resume`, an existing run directory is refused.
- To rerun one stage, use `--stage <name> --resume`. A changed commit or configuration gives a new `run_id`, so old results are never mixed in.
- Verify Study-1 artifacts with `python scripts/run_study1_softening_atlas.py --config outputs/production/<run_id>/estimate/study1_softening_atlas_internal_freeze_config.json verify --rehash-source`. Figures are never overwritten. To rebuild them, use `scripts/plot_study1_figures.py --analysis-dir <analysis>` into a fresh analysis directory.

## Amendments

An amendment changes code after the freeze without changing the frozen run. Each record in `configs/amendments/` names the parent run, the stages it inherits, the stages it repeats, and every changed path with its Git blob hash. It runs only from a clean worktree whose changes match the record exactly:

```bash
python scripts/run_e3sse_production.py --stage all --resume \
    --analysis-amendment configs/amendments/transfer-model-runtime-yaml-import.json
```

This is the command that finished the published run at commit `99134f0`. It works only at that commit, with the run directory under `$E3SSE_ROOT/outputs/production/`. The three amendments, in order, are `study1-li-host-gap-undefined-scale`, `production-outcome-access-declarations` and `transfer-model-runtime-yaml-import`.

## Exit codes and failure classes

| Exit | Meaning |
|---|---|
| 0 | every requested stage completed or was verified |
| 2 | blocked: `blocked_missing_evidence`, `blocked_missing_runner`, `deferred` or `blocked_by_dependency` |
| 3 | `validation_failure`: evidence contradicts a requirement (e.g. a hash mismatch, two ASE versions, a refused freeze build, or a protocol edit after the freeze) |
| 4 | `infrastructure_failure`: a child command failed, a worker died or memory stayed inside the reserve; rerun the same command with `--resume` |
| 1 | usage, configuration or stale-record refusal |

Unit-level scientific failures are recorded statuses inside results, never stage failures, and are never retried: `optimizer_non_convergence`, `calculator_exception`, `non_finite_value` and `geometry_validity` for ML-NEB. Support abstention (a converged band outside support) is a separate status.

## ML-NEB

`e3sse.barriers.ml_neb` reads every setting from `amendments.prospective.ml_neb.frozen_numeric_settings`. Each setting is passed explicitly: `method="improvedtangent"`, climbing image, k = 5.0, FIRE dt/maxstep/dtmax/Nmin/finc/fdec/astart/fa/a/downhill_check, fmax 0.1, 100 steps, fixed cell, one calculator per image, no image parallelism. ASE's NEB docstring marks the default change to `improvedtangent` as `versionchanged:: 3.27.1`, but no 3.27.1 release exists; 3.27.0 still defaults to `aseneb` and 3.28.0 is the first release with the new default. No ASE default may define the method. Per-runtime ASE versions (3.22.1, 3.24.0, ...) are retained by owner decision; preflight requires every runtime to solve the EMT reference identically. Equivalence evidence: on ASE 3.22.1, 3.24.0 and 3.29.0 the engine takes 23 band steps on the EMT reference, and the barriers agree to 1.2×10⁻¹³ eV. Every record carries a provenance block (model, weights, environment lock, dtype, device, threads). A PyTorch allocator out-of-memory error is re-raised as infrastructure, never recorded as a model failure. A malformed input path is an `input_path` (initialisation) failure, identical for every model. Success requires max |force component| < 0.1 eV/Å on the projected band and both endpoints, finite values, and the frozen geometry checks. The barrier is max − min of the band energies.
