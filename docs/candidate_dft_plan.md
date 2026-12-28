# Plan: DFT barriers of the two low candidates in matched hosts

Fixed on 2026-12-28, before any DFT energy of a candidate was computed. Not publicly preregistered.

## Known when the plan was written
- Both screens returned no candidate. Their predictions with SevenNet-OMat: Li2NbF6 (mp-2356674, hop `1_0_1_0_0`) 0.228 eV; the lithium
  copper carbonate sulfate mp-771969 (hop `0_1_0_0_0`) 0.458 eV.
- These are the only two of the 28 matched candidates predicted below 0.5 eV. No other candidate is computed, and none is added later
  because of the result.

## Question
Is the DFT barrier on the predicted path below c = 0.5 eV, the limit used in the paper for a fast hop?

## Calculations
Quantum ESPRESSO single points on the images of the stored, relaxed SevenNet-OMat path. No relaxation with DFT. PBE, Gamma point, Gaussian
smearing of 0.1 eV, SSSP 1.3.0 efficiency pseudopotentials with their recommended cutoffs, at least 50 Ry. These are the settings that reproduced three
published nebDFT2k barriers within 0.02 eV.
- `nm`: no spin polarisation, no U. This is the level of the reference, so it decides whether the hop is fast in the sense of the paper.
- `sp`: spin polarisation, ferromagnetic start with 2 Bohr magnetons on Nb or Cu, no U (the Materials Project uses none for these metals).
- Li2NbF6: all five images. mp-771969: images 0, 1 and 2, because its path is symmetric (the predicted energies of images 3 and 4 equal those of
  1 and 0 within 1 meV); its cutoff of 90 Ry makes it about ten times more expensive.
- Check for Li2NbF6: images 0 and 2 without spin polarisation on a 2 x 2 x 2 k-point grid.

Energies are extrapolated to zero smearing. The barrier is the maximum minus the minimum image energy. A calculation that does not converge is
repeated once with a smaller mixing parameter; if it fails again, this is reported.

## Decision, fixed in advance
- **Fast on the predicted path:** the barrier is below 0.40 eV with `nm` and with `sp`.
- **Slow on the predicted path:** the barrier is above 0.60 eV with `nm` and with `sp`.
- **Unclear:** everything else, including a disagreement between `nm` and `sp`. The band of 0.1 eV around c allows for the missing DFT relaxation.
The magnetisation of every image and the largest DFT force on each image are reported. If the total magnetisation differs by more than 1 Bohr
magneton between images, the `sp` barrier is called unreliable.

## What the result can and cannot say
- It is a direct check of a prediction and not a selection by a screen. "None selected" stays the result of both screens.
- A fixed path is not a DFT-NEB calculation. One hop in a cell with one vacancy says nothing about conductivity, stability or synthesis.
- The result is reported whatever it is.
