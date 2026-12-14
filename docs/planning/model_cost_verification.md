# Model cost verification: open items

## Final check: `model-cost` vs a real model run

`ecco-insitu model-cost` reimplements `cost_profiles.F` in Python. It has been verified to
match v4r6's bar plots, but has not yet been compared number-for-number against the model's
own STDOUT (`cost_profiles(file,var)=` lines) or `costfunction` file.

**To do:**
1. Give the team the `ecco_arrays/` from the 20261027 run (already done).
2. Ask them to share the STDOUT or `costfunction` from their model run on those files.
3. Run `ecco-insitu model-cost` on the same files and compare.

A disagreement would mean the analysis site's cost numbers don't exactly match what ECCO
computed — significant for any claim about how well the new profiles fit the model.

The 20261027 run and Ou's iter47 run already exist; this is just waiting on getting the
model's printed output from the team.

## Regression tests

No automated tests exist for the model comparison code (`src/ecco_insitu/model_comparison/`).
A small fixture (a few tiles of `.equi.data`, a handful of profiles) would let the test
suite catch any accidental change to the cost calculation.

## `profiles_mean_indsamples` in `defaults.yaml`

The `9` in `w̄ = 1/max(s/n, s/9)` is a CLI flag default (`--indsamples 9`) rather than a
named setting in `defaults.yaml`. Minor tidiness issue.
