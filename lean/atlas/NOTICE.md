# Vendored files from ATLAS

The files under `atlas/MathlibExt/` are copied from Meta's ATLAS library,
https://github.com/facebookresearch/atlas-lean, commit
`3fcf4f183ae2e44a6f10e539d7a85affd89e7c24` (18 Dec 2026), directory `library/MathlibExt/`.
They are licensed under the Apache License 2.0; the full licence text, including the notice that
opens it ("Codebase is not intended for use to train, fine-tune, distill, evaluate, or otherwise
develop ML models"), is in `atlas/LICENSE`. Copyright (c) Meta Platforms, Inc. and affiliates.

Files:

- `Probability/Donsker.lean` (Donsker's invariance principle)
- `Probability/ContinuousPathConvergence.lean`, `Probability/ContinuousTightness.lean`
- `Probability/BrownianMotionExistence.lean` (existence of Brownian motion)
- `Probability/BrownianQuadraticVariation.lean`, `Probability/KolmogorovContinuity.lean`,
  `Probability/KolmogorovContinuousModification.lean`, `Probability/KolmogorovExtension.lean`,
  `Probability/OrnsteinUhlenbeck.lean`, `Probability/Distributions/GaussianConditioning.lean`

Changes made here (ATLAS pins Mathlib `v4.36.0`; this project pins the slightly older commit
`6135ffb7`):

1. `Probability/Donsker.lean`, one identifier: `Real.eNorm_eq_ofReal_abs` was replaced by its
   name at this Mathlib commit, `Real.enorm_eq_ofReal_abs`.
2. `Probability/Distributions/GaussianConditioning.lean`, one line: `omit [Fintype n]
   [DecidableEq n] [DecidableEq p] in` became `omit [DecidableEq n] [DecidableEq p] in`, because
   `Matrix.PosDef` needs the `Fintype` instance at this Mathlib commit.

Nothing else was changed. Both modified files carry a comment at the top saying so.
