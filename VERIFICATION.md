# Verification Report

> **Superseded (iteration 11, hardening).** This describes the earlier element-53/111/777 even/odd-step design. The current test design, results and remaining limitations are in `HARDENING.md` and `briefing/evaluation.md`.

## Initial Assessment

The workspace entered verification at `secondary_claims`. That milestone is
justified: the packaged method uses the paper's released constitutive
implementation path, the evaluator scores prediction artifacts without
importing solution code, `scores.json` covers isotropic and anisotropic
material-point experiments, and the train/test split artifacts are consistent.

## Issues Found

- Minor: `briefing/evaluation.md` still referenced the paper-method script in
  the evaluation protocol, which is too solution-specific for a strict
  method-agnostic file.
- Cosmetic: `scoring/reference.json` used paper-reported order-of-magnitude
  reference targets without an explicit note explaining why they are not exact
  table transcriptions.

## Fixes Applied

- Reworded `briefing/evaluation.md` so it describes the required artifact
  interface and reusable evaluator without naming the paper method script.
- Added notes to both reference experiments clarifying that the published
  material-point targets are order-of-magnitude references.
- Verified both Zenodo download URLs return HTTP 200 and point to the expected
  zip artifacts.
- Confirmed no fetched `data/downloads/` artifacts are tracked in Git; local
  ignored copies remain available and `scripts/download.sh` is the portable
  fetch path.
- Re-ran `python validate.py --compare`; validation passes.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run
the packaged method and baseline paths, while from-scratch agents can use the
method-agnostic problem/evaluation documentation and artifact-based evaluator
without depending on the paper's implementation. The remaining limitation is
scope, not correctness: the packaged gym focuses on material-point experiments
rather than the paper's larger structural finite-element demonstrations.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: material-point benchmark only; structural finite-element
  experiments remain a documented extension.
