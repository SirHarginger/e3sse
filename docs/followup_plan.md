# Follow-up analysis plan

Written 2026-12-25, after the production run and its paper draft, before the two data sets below were opened for these questions.
It is a post hoc plan, fixed internally and not pre-registered. Code: `scripts/confirm_barrier_findings.py`.
`docs/followup_plan.sha256` holds the checksums taken before the tests ran.

## What was already known

- All ideas come from exploring the 1,461 published train and validation hops (about 114 predictors, 17 selection scores, several class definitions).
- For the 220 published-test hops, the production run had reported errors of the raw, scaled, linear-fit and gated barriers for 25 hops without
  transition metals and 195 with them. New here: the reference classes, the frozen constants and elimination.
- For the external FP-DeErr paths, published model-level errors were seen by one literature search (M3GNet-MatPES is among the two worst). No
  per-path error was computed. Compositions were counted.

## Definitions

- **Barrier:** maximum minus minimum image energy. **Fast:** DFT barrier below 0.5 eV.
- **Matched host:** no Co, Cr, Fe, Mn, Mo, Ni, V or W; or V, Cr, Mo or W as the only open-shell-capable metal, in its d0 state by charge balance.
  **Mismatched:** other hosts with those elements. Low-spin-like d6 Co/Ni and f-block hosts are set aside.
- **Frozen constant:** c minimising the absolute error of c x barrier on matched train and validation hops.
- **Elimination:** discard a hop if (1 + number of fast calibration hops predicted at least as high) / (n_fast + 1) <= 0.10.
- 95% intervals and one-sided p-values: 10,000 resamples of chemical systems.

## Primary hypotheses (Holm over the five p-values)

| | Data | Claim | Supported if | Refuted if |
|---|---|---|---|---|
| H1 | published test | SevenNet-OMat's median error is larger in mismatched than matched hosts | adjusted p < 0.05 and lower limit of the ratio > 2 | interval includes 1 |
| H2 | published test, matched | dividing by the force scale makes SevenNet-OMat worse | adjusted p < 0.05 | interval entirely below 0 |
| H3a-c | external Li paths, no affected metal, systems absent from nebDFT2k, static | the frozen constant lowers the MAE of CHGNet, M3GNet-MP, M3GNet-MatPES | adjusted p < 0.05 | interval entirely below 0 |

Anything else is reported as inconclusive.

## Secondary (estimates with intervals, no claim of confirmation)

Class ratio for the other five models; constant against raw and against the force scale on matched test hops; elimination against bond-valence
ranking, with a target of at most 10% of fast hops lost; external paths for all Li, for Na, for relaxed NEB
(converged bands only) and for SevenNet-0.
The 11 external Li paths with affected metals are too few for a test and are only described.

## Rules

Each test runs once. All results are reported, including failures. Any code change after a test is listed below with its reason.

## Changes after the freeze

None.
