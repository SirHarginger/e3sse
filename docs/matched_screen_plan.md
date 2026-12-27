# Secondary screen in matched hosts: plan

Status: post hoc and exploratory. Written after the primary weighted screen returned an empty list, fixed internally, not
pre-registered. Whatever comes out, the primary result stays "none of 74 candidates selected".

## 1. What was known when this plan was written

- The primary screen, rebuilt from stored data: p-values identical to the stored ones, 0 of 74 selected.
- Aggregate statements in the paper draft: 7 of the 74 candidates were predicted below 0.5 eV; random pruning would have kept 20, 15 of
  them with one of the eight affected metals and 13 predicted above 0.5 eV. It follows that at most 5 candidates without such a metal,
  among those 74, are predicted below 0.5 eV. This hint about the outcome cannot be undone.
- One single candidate record (system F-Li-Nb, prediction 0.228 eV) was seen by accident while the file structure was inspected.
- No other candidate prediction, and no list of matched candidates with their predictions, was printed. Candidate compositions,
  ML-NEB status and label-free descriptors were read.
- Labelled hops were used freely for the design, among them all matched hops of nebDFT2k (published test split included) and the 31
  matched hops with a relaxed SevenNet-OMat path. Results seen: on those 31, no slow hop is predicted below 0.5 eV and no fast hop above;
  a simulation on random system splits gave a realised FDR of 0.03-0.05 for the rule below. V3 and V4 in section 6 are therefore not blind.
  V1 and V2 have not been computed for this rule.

## 2. Question

Which matched candidates have a migration barrier below c = 0.5 eV, with the false discovery rate held at alpha = 0.2? Both values are those
of the primary screen.

## 3. Population

All candidate systems of the primary screen that (i) are matched hosts by `host_class` of `scripts/confirm_barrier_findings.py`, applied to the
composition of the one-vacancy ML-NEB cell, and (ii) have a converged SevenNet-OMat ML-NEB path. The 18 candidates that the first screen set
aside to fit its weights are included, because no weights are used here; they had been set aside by a hash of the system name. This gives
m = 28 candidates (21 tested before, 7 set aside), one hop per chemical system, always the hop that limits percolation in the bond-valence model.
Why matched only: labels and predictions are comparable there, and the conclusion of the paper is that they are not elsewhere.

## 4. Rule

1. Prediction: raw SevenNet-OMat ML-NEB barrier (maximum minus minimum image energy). No softening scale: the paper shows that it does not
   help this potential.
2. Calibration: the 673 matched nebDFT2k hops, 88 chemical systems, with SevenNet-OMat barriers at the fixed DFT geometry. For each chemical
   system k with at least one slow hop (DFT barrier >= 0.5 eV) take M_k, the lowest predicted barrier among its slow hops. K0 = 78 systems.
3. Geometry margin: candidates are relaxed, calibration hops are not. Among the 21 slow matched hops with both predictions, the second-largest
   value of (fixed - relaxed) is delta = 0.0541 eV; by exchangeability a new slow hop exceeds it with probability 2/22 = 9%. It is added to
   every candidate prediction, which makes selection harder.
4. p_j = (1 + #{k : M_k <= E_j + delta}) / (K0 + 1). Ties count against the candidate. No random numbers are used.
5. Benjamini-Hochberg over the 28 p-values at level 0.2.

Why this rule and not the one of the primary screen:
- It is conditional on being slow. The formula of the primary screen assumes that candidates contain the same share of slow hops as the
  calibration set. Candidates are limiting hops, with a higher median bond-valence barrier (2.5 against 1.0 eV), so that assumption fails in the unsafe
  direction. On labelled hops the primary formula, without weights, gave a realised FDR of 0.22-0.30 when 45-10% of the test hops were fast.
- The group minimum handles dependence within a system without a random draw and does not care which hop of a candidate system is tested: if
  the tested hop is slow, its prediction is at least the minimum over the slow hops of its system.
- Validity. If the minima of the calibration systems and of the slow candidate systems are exchangeable, the p-value that would use the
  candidate's own minimum is super-uniform and the p-value above is not smaller. The leave-one-out argument for conformal selection with BH then
  gives FDR <= alpha x (share of slow candidates) <= alpha. The margin holds only with about 91% probability per slow hop, and exchangeability of
  new systems with nebDFT2k is an assumption. The control is therefore approximate.
- Resolution: the smallest p-value is 1/79 = 0.013, and two candidates at that value are enough for a list. The primary screen needed seven without weights.
  Calibrating on the 31 relaxed hops alone would need five or more.

## 5. Secondary analyses (reported, never used to add a candidate)

S1 no geometry margin. S2 calibration on the 21 slow relaxed matched hops (conditional p-value, no margin). S3 only the 21 candidates of the first
screen. S4 alpha = 0.1. S5 share of the 78 leave-one-calibration-system-out runs that keep each candidate.

## 6. Validation, before the candidates are opened

| | Test data | Calibration |
|---|---|---|
| V1 | matched published-test hops, fixed geometry, SevenNet-OMat, no margin (V1b: with margin) | matched train and validation hops of other systems |
| V2 | 63 external Li paths, fixed geometry, SevenNet-0, no margin (V2b: relaxed paths, margin 0.127 eV derived for SevenNet-0 by the same rule) | all matched nebDFT2k hops, SevenNet-0 |
| V3 | 31 labelled units of the screen type, relaxed SevenNet-OMat, with margin | matched hops of other systems, fixed |
| V4 | 28 random systems, 2,000 splits, fixed | the other systems |

One hop per test system is drawn at random (2,000 draws). Reported: mean false discovery proportion (FDP), its 95% interval over resampled systems, share of draws
with FDP > 0.2, power, size, and the result with all hops at once.
Passed if the mean FDP is at most 0.2 in every line. If one line fails, the rule is not applied to the candidates and the failure is reported.
Known weakness: only 3 of the 63 external paths are slow, so V2 tests power much more than error control.

## 7. Application and reporting

`s7_apply_once.py` runs once. The result is reported as it is, an empty list included. No setting is changed afterwards.
Success criterion: at least one candidate selected by the primary rule of section 4.
A non-empty list may be called an exploratory shortlist for DFT calculations. It may not be called confirmed, prospective in the sense of the first
screen, or evidence of ionic conduction.
For every selected candidate these flags are given: highest image is an endpoint; an interior image lies below both endpoints; hop length outside
the range of the labelled matched units; element absent from the matched calibration systems; endpoint energy difference; doubtful oxidation states;
overlap of its chemical system with nebDFT2k. Flags do not remove a candidate from the list; they are reported next to it.
