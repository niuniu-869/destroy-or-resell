# Destroy or Resell? Product Returns, Disposition Choice, and the Economics of Destruction Bans

**Shengmiao Bi** (School of Management, Xiamen University) · 2026

Replication package for the paper. This repository contains the full source code,
generated data, figures, and an algebraic audit of the antecedent model.

## Overview

The paper develops a closed-form two-period model of how a firm disposes of returned
products — destroy/salvage versus refurbish/resell — and asks when a regulator should
ban destruction. Three results anchor the analysis: (i) a **disposition rule**, where
refurbishment is active if and only if `cδ > k + s` (the quality-adjusted cost
comparison, so higher-margin goods are destroyed); (ii) **two independent margins**,
in which an externality wedge governs the extensive (whether-to-destroy) margin while
market power governs the intensive margin; and (iii) a **policy ranking** in which a
Pigouvian tax weakly dominates a destruction ban everywhere on the parameter grid, with
welfare improving under a ban only when the externality exceeds a closed-form threshold
`e*`.

## Reproduction

```bash
pip install -r requirements.txt
python3 code/run_all.py
```

`run_all.py` runs the theory assertions, the experiment suite, and the figure scripts
in sequence (about 3 minutes end to end). It regenerates everything under `data/` and
`figures/` from scratch; the committed outputs are provided for reference and are
overwritten on each run.

## Repository layout

```
code/        source code
data/        generated CSV tables + theory_numbers.json
figures/     paper figures (PDF + PNG)
audit/       algebraic audit of the antecedent model
```

| File | Description |
|------|-------------|
| `code/theory.py` | Closed-form derivations plus 31 proposition assertions, including brute-force grid checks that do not call the closed-form solution and explicit domain guards. |
| `code/experiments.py` | Experiments E1–E7: disposition map, instrument map, anticipation feedback, balloon-squeeze, distributional robustness, calibration, and a 13,608-parameter dominance grid. |
| `code/figures.py` | The 7 figures used in the paper (PDF + PNG). |
| `code/run_all.py` | One-command driver: theory → experiments → figures. |
| `code/scratch_tractability.py` | Symbolic derivation worksheet (tractability), retained as a provenance trail. |
| `code/scratch_welfare.py` | Symbolic derivation worksheet (welfare threshold), retained as a provenance trail. |
| `audit/audit_original.py` | Independent `sympy` re-derivation of the antecedent model's algebra. |
| `audit/audit_original_model.md` | Audit report documenting why the antecedent model was rebuilt from scratch. |

## Verification

Every proposition is first derived in closed form with `sympy`, then re-checked by an
independent numerical assertion (`theory.py`, 31/31 passing), including brute-force grid
optimizations that never invoke the closed-form solution.

## License

MIT — see [LICENSE](LICENSE).
