# Lithium migration barriers from pretrained interatomic potentials

Code for the paper *Diagnosing and correcting errors in lithium migration barriers from pretrained interatomic potentials*. It compares six pretrained potentials, without retraining, with 1,681 published DFT barriers and answers three questions: when to trust a predicted barrier, how to correct it, and what a screen for solid electrolytes needs.

[Results](#results) • [Install](#install) • [Reproduce the paper](#reproduce-the-paper) • [Repeat the model calculations](#repeat-the-model-calculations) • [Data](#data)

## Results

| Potential | Constant | 67 held-out hops: raw | corrected | 63 independent paths: raw | corrected |
|---|---:|---:|---:|---:|---:|
| CHGNet | 1.27 | 0.228 | **0.138** | 0.100 | **0.073** |
| M3GNet-MP | 1.44 | 0.379 | **0.226** | 0.155 | **0.129** (borderline) |
| M3GNet-MatPES | 1.33 | 0.480 | **0.406** | 0.181 | 0.165 (not significant) |
| SevenNet-OMat | not needed | 0.093 | - | - | - |

Mean absolute error in eV, in *matched* hosts: those where the DFT reference and the training data should treat the *d* electrons alike.

- **When to trust a barrier.** In mismatched hosts (partly filled *d* shell of Co, Cr, Fe, Mn, Mo, Ni, V or W), the median error of SevenNet-OMat is 4.5 times as large (95% interval 2.9 to 7.7).
- **How to correct it.** One constant per potential corrects softening in matched hosts. In mismatched hosts it makes the error larger.
- **What a screen needs.** Two screens with error control selected none of 74 and none of 28 candidates. The paper traces the causes. An empty list does not mean that the candidates are poor conductors: for Li<sub>2</sub>NbF<sub>6</sub>, the one with the strongest evidence, spin-polarised DFT on the predicted path gave 0.25 eV (0.23 eV predicted). The other low prediction (0.46 eV) gave 0.46 eV, too close to the limit of 0.5 eV to decide.

## Install

Tested on Linux with Python 3.13; 3.10 or newer should work. No GPU and no model weights are needed.

```bash
git clone https://github.com/SirHarginger/e3sse.git
cd e3sse
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,figures,data]"
python -m pytest -q
```

The tests use synthetic data and take a few minutes.

## Reproduce the paper

This recomputes the results of the paper from the stored model predictions and draws its figures. It takes about 10 minutes on a laptop, without the video, and 3 GB of disk space.

**1. Get the data** (0.6 GB download)

```bash
python scripts/fetch_data.py --only nebDFT2k     # DFT paths and barriers
python scripts/fetch_data.py --tier 5            # independent DFT paths and results of 32 potentials
```

**2. Get the model predictions** (30 MB)

```bash
curl -LO https://github.com/SirHarginger/e3sse/releases/download/v1.0.0/lithium-barrier-outputs.tar.gz
tar -xzf lithium-barrier-outputs.tar.gz          # creates outputs/
sha256sum -c --quiet outputs/SHA256SUMS          # no message means every file is intact
```

**3. Run the analysis**, in this order

```bash
mkdir -p outputs/paper

RESULTS="--results data/raw/FP-DeErr_main/ion_migration_neb_results_standardized.json \
  data/raw/FP-DeErr_additional/ion_migration_neb_results_standardized_additional.json"
EXTERNAL="--reference data/raw/FP-DeErr_reference.json.gz $RESULTS"

python scripts/analyze_paper_posthoc.py \
  --run-dir outputs/production/13cf34602c852a9070a7 \
  --study1-dir outputs/study1_softening_atlas/5f9aa7117dbc08f4/analysis/b288a1b9f1c298c3 \
  --freeze-dir outputs/protocol_freeze/5f9aa7117dbc08f41b3409d9149305b83f5e4053402ca97c916bc68856acdf07 \
  --output outputs/paper/posthoc_results.json

python scripts/build_paper_tables.py \
  --run-dir outputs/production/13cf34602c852a9070a7 \
  --study1-dir outputs/study1_softening_atlas/5f9aa7117dbc08f4/analysis/b288a1b9f1c298c3 \
  --output-dir outputs/paper/tables

python scripts/confirm_barrier_findings.py develop
python scripts/confirm_barrier_findings.py nebdft2k
python scripts/confirm_barrier_findings.py pruning
python scripts/confirm_barrier_findings.py external $EXTERNAL
python scripts/explore_barrier_errors.py $EXTERNAL
python scripts/check_robustness.py $RESULTS
python scripts/screen_matched_candidates.py
python scripts/compare_selection_rules.py
python scripts/check_candidate_barriers.py analyse

diff -r outputs/paper outputs/paper_reference    # no output means identical to the published results
```

Other versions of NumPy or pandas can change the last digits.

**4. Draw the figures** into `paper/`

```bash
python scripts/plot_barrier_figures.py           # Figures 2 and 4
python scripts/plot_followup_figures.py          # Figures 3, 5 and 6
python scripts/plot_screening_figures.py         # Figures 7, 8 and S1 to S3
python scripts/build_visualizer.py               # optional video; needs Chrome, Node 22 and ffmpeg
```

Figure 1 is a drawing and contains no data.

| Result in the paper | File in `outputs/paper/` |
|---|---|
| Constants; tests H1 and H2 (Tables 2 and 3) | `followup_develop.json`, `followup_nebdft2k.json` |
| Test H3 on independent data | `followup_external.json` |
| Force scale and first screen | `posthoc_results.json`, `followup_pruning.json` |
| Tables S3 and S4 | `tables/selection.tex`, `tables/barriers.tex` |
| Host classes, relaxed paths | `followup_explore.json` |
| Robustness, 32 potentials, limits of the low candidates | `robustness.json` |
| Second screen, Table S8 | `matched_screen.json`, `matched_screen.csv` |
| Why the first screen was empty; selection rules on known barriers, Tables S6 and S7 | `selection_rules.json` |
| DFT check of two candidates, Figure 8 | `candidate_dft.json` |

## Repeat the model calculations

Only needed to recompute the predictions themselves.

> [!IMPORTANT]
> This is a server job. The published run used 80 virtual CPU cores, and one stage alone took about 15,300 CPU-hours. Set up the storage root, the five model environments and the checkpoints as described in [docs/production.md](docs/production.md) first.

```bash
python scripts/fetch_data.py --root "$E3SSE_ROOT/data" --tier 1 2
python scripts/check_g0.py --config configs/server.json --workers 8 --resume
python scripts/build_mplitrj_provenance.py --config configs/server.json --workers 8 --resume
python scripts/run_e3sse_production.py --stage all --dry-run      # writes nothing
python scripts/run_e3sse_production.py --stage freeze --resume
python scripts/run_e3sse_production.py --stage all --resume
```

After an interruption, repeat the last command. Finished work is verified and reused.

To confirm that your copy has the code and settings of the published run (`13cf34602c852a9070a7`):

```bash
git diff --stat 99134f0 -- src configs requirements    # no output means identical
```

The protocol and both follow-up plans ([first](docs/followup_plan.md), [second](docs/matched_screen_plan.md)) were fixed before the tests they describe, with checksums, but not publicly preregistered.

## Data

| Dataset | Used for | Source |
|---|---|---|
| nebDFT2k | DFT migration barriers | LiTraj (Dembitskiy et al., [*npj Comput. Mater.* 2025](https://doi.org/10.1038/s41524-025-01571-z)) |
| MPLiTrj | DFT forces for the force scale | LiTraj |
| BVEL13k, nebBVSE122k | Candidates and hop ranking | LiTraj |
| FP-DeErr | Independent DFT paths, results of 32 potentials | Amirian et al. 2026: [paths](https://doi.org/10.6084/m9.figshare.33332610.v2), [results](https://doi.org/10.5281/zenodo.25470466) |

Sizes, checksums and the optional datasets are listed in [README_data.md](README_data.md).
