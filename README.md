# Lithium migration barriers from pretrained interatomic potentials

**When to trust Li-ion migration barriers from pretrained interatomic potentials, how to correct them, and what a screen for solid electrolytes needs.**

Six published potentials are compared, without retraining, with 1,681 DFT barriers. Two different errors appear:

- **Softening.** Some potentials underestimate barriers. One constant per potential corrects much of this.
- **Reference mismatch.** The DFT barriers omit spin and Hubbard U. In hosts with partly filled *d* shells of Co, Cr, Fe, Mn, Mo, Ni, V or W, errors are much larger and should not be corrected as softening.

## Results

Mean absolute error in eV at fixed DFT geometry. The constants were fitted once on nebDFT2k training and validation hops.

| Potential | Constant | 67 held-out hops: raw | corrected | 63 independent Li paths: raw | corrected |
|---|---:|---:|---:|---:|---:|
| CHGNet | 1.27 | 0.228 | **0.138** | 0.100 | **0.073** |
| M3GNet-MP | 1.44 | 0.379 | **0.226** | 0.155 | **0.129** |
| M3GNet-MatPES | 1.33 | 0.480 | **0.406** | 0.181 | 0.165 (not significant) |
| SevenNet-OMat | 0.99 | 0.093 | 0.090 | - | - |

- For SevenNet-OMat, the median error is 4.5 times as large (95% interval 2.9 to 7.7) in mismatched hosts.
- The M3GNet-MP gain on the independent paths is borderline: it is no longer significant if cells with both Li and Na are included.
- Dividing by a force-derived scale helped on the first 25 test hops but not on the wider set of 67.
- Of 32 published potentials, five are clearly soft; most recent ones need no correction.
- Two screens with error control selected none of 74 and none of 28 candidates. The first was held back by inconsistent calibration barriers, a strict selection rule and few low predicted barriers. The second avoided the first two problems (plan: `docs/matched_screen_plan.md`). An empty list does not mean that the candidates are poor conductors.

## Install

Python 3.10 or newer (the published run used 3.14).

```bash
git clone https://github.com/SirHarginger/e3sse.git && cd e3sse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures,data]"
python -m pytest -q        # quick check: synthetic data, no downloads or models
```

## Reproduce the paper figures

This needs no model and no GPU. Git does not contain the run outputs, so get them first:

1. Download the outputs archive (**link to be added on release**) and unpack it in the repository root. It provides `outputs/` and `REMOTE_OUTPUTS_ROOT`.
2. Fetch the DFT paths of nebDFT2k (65 MB) and the independent DFT-NEB test set (0.5 GB).

```bash
python scripts/fetch_data.py --only nebDFT2k
python scripts/fetch_data.py --tier 5
python scripts/offline/verify_pulled_outputs.py .      # checks SHA-256 hashes
mkdir -p outputs/paper
python scripts/analyze_paper_posthoc.py \
    --run-dir outputs/production/13cf34602c852a9070a7 \
    --study1-dir outputs/study1_softening_atlas/5f9aa7117dbc08f4/analysis/b288a1b9f1c298c3 \
    --freeze-dir outputs/protocol_freeze/5f9aa7117dbc08f41b3409d9149305b83f5e4053402ca97c916bc68856acdf07 \
    --output outputs/paper/posthoc_results.json

# Follow-up tests (plan: docs/followup_plan.md)
RESULTS="--results data/raw/FP-DeErr_main/ion_migration_neb_results_standardized.json \
    data/raw/FP-DeErr_additional/ion_migration_neb_results_standardized_additional.json"
EXTERNAL="--reference data/raw/FP-DeErr_reference.json.gz $RESULTS"
for stage in develop nebdft2k pruning; do python scripts/confirm_barrier_findings.py $stage; done
python scripts/confirm_barrier_findings.py external $EXTERNAL
python scripts/explore_barrier_errors.py $EXTERNAL
python scripts/check_robustness.py $RESULTS           # post hoc checks and the 32 potentials
python scripts/screen_matched_candidates.py          # second screen, matched hosts only

python scripts/plot_barrier_figures.py
python scripts/plot_followup_figures.py
python scripts/plot_screening_figures.py
python scripts/build_visualizer.py     # short film; needs Chrome, Node 22 and ffmpeg
```

The figures are written to `paper/`, which Git ignores.

## Run everything from the start

> [!IMPORTANT]
> This is a server job. It needs the full datasets, six model checkpoints and five separate model environments. The published run was CPU-only on 80 virtual cores, and force inference for the softening stage alone took about 15,300 CPU-hours.

Read [docs/production.md](docs/production.md) first. It covers the storage root, model environments, checkpoints and pinned evidence that the steps below rely on.

```bash
# 1. Data: tiers 1 and 2 hold the barrier and force data used in the paper
python scripts/fetch_data.py --dry-run --tier 1 2      # sizes only
python scripts/fetch_data.py --root "$E3SSE_ROOT/data" --tier 1 2

# 2. Gate G0: read-only dataset audit, then the frame-to-hop index
python scripts/check_g0.py --config configs/server.json --workers 8 --resume
python scripts/build_mplitrj_provenance.py --config configs/server.json --workers 8 --resume

# 3. Model environments and checkpoints: see docs/production.md

# 4. Plan, freeze the protocol, run
python scripts/run_e3sse_production.py --stage all --dry-run      # writes nothing
python scripts/run_e3sse_production.py --stage freeze --resume    # audits, then the freeze
python scripts/run_e3sse_production.py --stage all --resume       # everything else
```

After an interruption, repeat the last command: finished work is verified and reused.

## Check the published run

The run `13cf34602c852a9070a7` was frozen at commit `1da9022` and finished on 2026-12-15 at commit `99134f0`. Three amendments made after the freeze are declared in [`configs/amendments/`](configs/amendments/): one fixes a crash on undefined Li scales, one declares a data read the protocol already required, and one defers an import. To confirm that this checkout has the same code and settings:

```bash
git diff --stat 99134f0 -- src configs requirements    # no output means identical
```

The protocol was frozen internally in version control. The follow-up tests were added after the run; their plan and script were frozen with checksums before the tests (`sha256sum -c --ignore-missing docs/followup_plan.sha256`). Neither was pre-registered.

## Repository layout

| Path | Contents |
|---|---|
| `src/e3sse/` | Library: data audit, softening, barriers, selection, screening, production pipeline |
| `scripts/` | Command-line entry points |
| `configs/` | Frozen protocol, run configuration and amendments |
| `tests/` | Tests on synthetic data |
| `docs/` | [Production guide](docs/production.md), [workflow details](docs/workflow.md), research design |

## Data sources

| Dataset | Used for | Source |
|---|---|---|
| MPLiTrj | DFT forces for the softening scale | LiTraj (Dembitskiy et al., *npj Comput. Mater.* 2025) |
| nebDFT2k | DFT migration barriers | LiTraj |
| FP-DeErr | Independent DFT-NEB paths and model results | Amirian et al. 2026, [figshare](https://doi.org/10.6084/m9.figshare.33332610.v2), [Zenodo](https://doi.org/10.5281/zenodo.25470466) |
| BVEL13k, nebBVSE122k | Candidate pool and hop ranking | LiTraj |

[README_data.md](README_data.md) lists every file with its size, checksum and licence, including the FPMD archives reserved for later transport work.

## Citation

The paper is in preparation; the reference and DOI will be added here. Please also cite LiTraj and the potentials you use.
