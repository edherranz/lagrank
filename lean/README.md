# Lean 4 formalization: the lagged-series Johansen r ≤ 1 statistic is a squared Dickey–Fuller τ

Companion to Ed's thesis claim: in the Herranz lagged-series unit-root test (Johansen on
Z_t = (X_t, X_{t-k})), under H0 (unit root) the r ≤ 1 statistic has the same limit as the
square of the Dickey–Fuller τ statistic, so its critical values are the quantiles of τ². (These
are not in general the squares of the one-sided critical values of τ, because both tails of τ
contribute; with a constant they differ by about 0.01 at 5%. See the theory note [T1].)

**Status (v6): builds cleanly with no `sorry` and no added axioms, nothing asymptotic is
assumed, and the result now covers both no lagged differences (p = 0) and one lagged difference
(p = 1).** Donsker's invariance principle is not a hypothesis: the proof from Meta's ATLAS
library is vendored in `atlas/` and applied to the shocks. `scripts/Axioms.lean` prints only
`propext`, `Classical.choice` and `Quot.sound` for every main theorem (90 theorems audited,
including the vendored Donsker theorem and Brownian-motion existence).

**The headline theorem** (`LaggedJohansen/Existence.lean`,
`lagged_series_squared_dickey_fuller_exists`): for i.i.d. shocks with mean 0, variance σ² > 0 and
a finite fourth moment, any lag k ≥ 1, an unrestricted constant and no lagged differences, there
is a probability space carrying a standard Brownian motion W such that

- the Dickey–Fuller t-ratio with a constant, τ_T, converges in distribution to τ = A/√B;
- the lagged-series Johansen r ≤ 1 statistic LR_T = −T log(1 − λ₂) converges in distribution to τ²;
- LR_T − τ_T² → 0 in probability (the two statistics are asymptotically the same random variable);
- B = ∫₀¹(W − ∫W)² > 0 almost surely,

where A = (W(1)² − 1)/2 − W(1)∫₀¹W. See "Tier 5" below for what this does and does not cover.

**The same theorem with one lagged difference** (`LaggedJohansen/LaggedDiff.lean`,
`lagged_series_p1_squared_dickey_fuller_exists`, new in v5): identical conclusions for the model
with an unrestricted constant and one lagged difference ΔZ_{t−1} (a VAR(2) in the pair, the
smallest order R's `urca::ca.jo` accepts, as far as I know), for any lag k ≥ 2. Along the way
`mu_lim_p1` proves that μ, the leading term of the first eigenvalue, tends to 1/(k − 1), which is
0.5 at k = 3. See "Tier 6".

**What the two final theorems do not contain.** The limit of the first eigenvalue λ₁ itself is
not part of either final theorem. Lean proves the limit of μ (`mu_lim_p0`, `mu_lim_p1`) and the
bounds μ ≤ λ₁ ≤ μ + η of the exact reduction; the step from μ to λ₁ is made in the written proof
of [T1] only. The signed-root corollary and everything about tests that combine statistics are
also outside the Lean development.

## Versions and build

- Lean `leanprover/lean4:v4.36.0-rc2` (see `lean-toolchain`)
- Mathlib commit `6135ffb78e8bcd3fcc8ec02f3f82ea0b0737358b` (pinned in `lakefile.toml`; the same commit used by the `brownian-motion` project at the time of writing)

- `atlas/`: ten files vendored from Meta's ATLAS library
  (github.com/facebookresearch/atlas-lean, commit `3fcf4f18`, Apache 2.0; see `atlas/NOTICE.md`).
  They build against the Mathlib pin above after two one-line edits, listed in the notice.

```bash
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
lake exe cache get      # download prebuilt Mathlib
lake build              # builds LaggedJohansen
lake env lean scripts/Axioms.lean   # axiom audit
python3 scripts/fidelity_check.py   # numerical check that the Lean definitions are the real statistics
```

## Tier 1: finite-sample algebra and limits (fully proved)

`LaggedJohansen/Regression.lean`. Setting: after the cointegrating direction (1, −1) and the
short-run terms are partialled out (Frisch–Waugh), the final Johansen step is one-dimensional.
`y` holds the differences and `x` the lagged levels of the remaining common-trend direction,
over a sample `s` of size T.

| Theorem | Statement |
|---|---|
| `johansenEigen_solves`, `johansenEigen_unique` | λ·S₁₁ − S₁₀S₀₀⁻¹S₀₁ = 0 has a unique root |
| `johansenEigen_eq_rsq` | that root (Johansen's eigenvalue) equals R² = S_xy²/(S_xx S_yy) |
| `rsq_nonneg`, `rsq_le_one` | 0 ≤ R² ≤ 1 (Cauchy–Schwarz) |
| `ssr_eq`, `ssr_eq_rsq` | OLS residual sum of squares = S_yy − S_xy²/S_xx = S_yy(1 − R²) |
| `tStat_sq` | **t² = df·R²/(1 − R²)** exactly (OLS slope t-ratio = DF τ) |
| `lrStat_eq_log_tStat` | **LR = −T log(1 − R²) = T log(1 + t²/df)** exactly |
| `T_rsq_le_lrStat`, `lrStat_le` | T·R² ≤ LR ≤ T·t²/df |
| `log_one_add_bounds` | 0 ≤ u − log(1+u) ≤ u² for u ≥ 0 |
| `abs_lrStat_sub_tSq_le` | \|LR − t²\| ≤ \|T/df − 1\|·t² + (T/df)·t⁴/df |
| `abs_T_rsq_sub_tSq_le` | \|T·R² − t²\| ≤ t²(\|T − df\| + t²)/df |

So LR, T·R² and t² differ only by terms that vanish when T/df → 1 and t² = O_p(1).

`LaggedJohansen/Asymptotic.lean` (uses Mathlib's convergence-in-distribution API):

| Theorem | Statement |
|---|---|
| `tendstoInDistribution_sq` | continuous mapping: τ_T →d τ ⇒ τ_T² →d τ² |
| `tendstoInDistribution_of_sq_approx` | τ_T →d τ and LR_T − τ_T² →p 0 ⇒ LR_T →d τ² |
| `measure_sq_gt_sq` | P(τ² > c²) = P(τ < −c) + P(τ > c) for c ≥ 0 |
| `measure_lower_le_measure_sq_gt` | P(τ < −c) ≤ P(τ² > c²) |

## Tier 2: Brownian-motion limit (stretch; proved, with two named assumptions)

`LaggedJohansen/BrownianLimit.lean`, using Mathlib's `IsBrownianReal` (Gaussian
finite-dimensional laws with covariance min(s,t), plus a.s. continuous paths).

Definitions on [0,1]: W̄ = ∫W, demeaned F = W − W̄, B = ∫F², A = ∫F dW,
`tauLimit` = A/√B (DF τ_μ limit), `johansenLimit` = A·B⁻¹·A (Johansen one-trend limit).

| Theorem | Statement |
|---|---|
| `B_nonneg` | B ≥ 0 on every path |
| `johansenLimit_eq_tauLimit_sq` | **A·B⁻¹·A = (A/√B)² on every path** |
| `B_pos_of_path`, `B_pos_ae` | **B > 0 almost surely** (continuity, W(0)=0, W(1) ~ N(0,1) has no atoms) |
| `johansen_r_le_one_limit` | under `DonskerDF` and LR_T − τ_T² →p 0: LR_T →d A·B⁻¹·A = (τ_μ limit)², with B > 0 a.s. |
| `johansenLimit_tail` | Q(A·B⁻¹·A > c²) = Q(τ_μ < −c) + Q(τ_μ > c) |


## Tier 3: the one-dimensional reduction for the lagged pair (new)

This step shows why the Johansen r ≤ 1 statistic on
Z_t = (X_t, X_{t-k}) behaves like a one-dimensional Dickey–Fuller problem.

### 3(A) Exact finite-sample linear algebra: `LaggedJohansen/Reduction.lean` (fully proved)

Change of basis and partialling:

| Theorem | Statement |
|---|---|
| `det_basis_change` | det(λ·(A S Aᵀ) − A N Aᵀ) = (det A)²·det(λS − N), any n×n |
| `det_basis_change_eq_zero_iff` | so the Johansen eigenvalues don't change under a nonsingular change of basis of the lagged levels |
| `N_invariant_R0` | S₁₀Cᵀ(C S₀₀ Cᵀ)⁻¹C S₀₁ = S₁₀S₀₀⁻¹S₀₁ for invertible C (the same for the differences) |
| `moment_mulVec` | moments of transformed series: Σ(A uₜ)(B vₜ)' = A(Σuₜvₜ')Bᵀ |
| `resid_mulVec` | partialling (any linear residual-maker) commutes with a fixed linear map |
| `rotation_det`, `rotation_mulVec` | (X_{t-1}, X_{t-k-1}) ↦ (D_{t-1}, X_{t-1}) with D = X − X_lag has det 1 |
| `lagged_diff_eq_sum` | random walk ⇒ X_{t+k} − X_t = e_{t+1}+…+e_{t+k} exactly ((1,−1) cointegrates) |

The 2×2 eigenproblem in the basis (D, X). Notation: g = S₀,D, h = S₀,X, s = h − (S_xd/S_dd)g,
S_xx·d = S_xx − S_xd²/S_dd, and

* μ = g'S₀₀⁻¹g / S_dd (squared canonical correlation with D alone),
* η = s'S₀₀⁻¹s / S_xx·d,
* c² = (s'S₀₀⁻¹g)² / (S_dd S_xx·d),
* **κ = [s'S₀₀⁻¹s − (s'S₀₀⁻¹g)²/(g'S₀₀⁻¹g)] / S_xx·d**, the part of s orthogonal to g.

| Theorem | Statement |
|---|---|
| `charDet_eq_det`, `charDet_factor` | det(λS₁₁ − S₁₀S₀₀⁻¹S₀₁) = S_dd·S_xx·d·(λ² − (μ+η)λ + μη − c²) |
| `charDet_eq_zero_iff` | its roots are exactly `lam1`, `lam2` (explicit quadratic formula) |
| `lam_add_eq`, `lam_mul_eq` | λ₁+λ₂ = μ+η, **λ₁λ₂ = μη − c² = μκ** |
| `mu_le_lam1`, `lam2_le_mu` | interlacing λ₂ ≤ μ ≤ λ₁ |
| `lam2_nonneg`, `lam2_le_kappa`, `kappa_le_eta`, `eta_eq` | 0 ≤ λ₂ ≤ κ ≤ η, and η = κ + c²/μ |
| **`lam2_eq`** | **λ₂ = (μ/λ₁)·κ exactly** (the one-dimensional reduction) |
| `abs_T_lam2_sub_T_kappa_le` | \|Tλ₂ − Tκ\| ≤ (Tκ)·η/μ |
| `abs_lr_sub_le` | \|−T log(1−λ₂) − τ²\| ≤ (2 + 1/μ)(Tκ)η + \|Tκ − τ²\| when η ≤ 1/2 |
| `one_sub_mul_one_sub` | (1−λ₁)(1−λ₂) = (1−μ)(1−ρ²) with ρ² = η + c²/(1−μ) (the write-up's route) |
| `rhoSq_sub_kappa` | ρ² − κ = c²/(μ(1−μ)) |

With two-dimensional differences R₀ (the lagged pair), with Σ = S₀₀ = [[a,b],[b,c]]:

| Theorem | Statement |
|---|---|
| `Sinv_mul`, `Q_eq_dot` | the explicit Σ⁻¹ used is the inverse; Q(u,v) = u'Σ⁻¹v |
| `gram_two`, `gram_two_nonneg` | Q(u,u)Q(v,v) − Q(u,v)² = (u₁v₂ − u₂v₁)²/det Σ ≥ 0 |
| `mk_regular` | the regularity conditions follow from det Σ > 0, S_dd > 0, S_xx·d > 0 |
| **`kappa_two`** | **κ = (s₁g₂ − s₂g₁)² / (det Σ · g'Σ⁻¹g · S_xx·d)** |
| `sherman_morrison_two` | for Σ_d = Σ − gg'/S_dd: s'Σ_d⁻¹s = s'Σ⁻¹s + (s'Σ⁻¹g)²/(S_dd − g'Σ⁻¹g) |
| `rho_sq_two` | the write-up's ρ² = s'S₀₀·d⁻¹s / S_xx·d equals η + c²/(1−μ) |

### 3(B) Asymptotics: `LaggedJohansen/ReductionLimit.lean` (proved, given named hypotheses)

| Theorem | Statement |
|---|---|
| `tendstoInMeasure_zero_of_bound` | o_p/O_p calculus: \|f\| ≤ C\|a\|\|b\| + \|e\| off a vanishing set, a = O_p(1), b,e = o_p(1) ⇒ f = o_p(1) |
| `lr_sub_tauSq_tendstoInMeasure` | under `LaggedPairAsymptotics`: LR_T − τ_T² →p 0 |
| **`lagged_pair_r_le_one_limit`** | under `LaggedPairAsymptotics` + `DonskerDF`: the lagged-series r ≤ 1 statistic →d A·B⁻¹·A = (τ_μ limit)², B > 0 a.s. |

The named hypothesis structure `LaggedPairAsymptotics` (a theorem argument, not an axiom) holds
the probabilistic facts that are still assumed:

1. `regular`: sample moments are non-degenerate on every path (S_dd > 0, S_xx·d > 0, PSD Gram);
2. `mu_lim`: μ_T →p m > 0 (LLN; the write-up predicts m = 1/(k − p));
3. `eta_lim`: η_T →p 0;
4. `kappa_bdd`: T·κ_T = O_p(1);
5. `kappa_df`: T·κ_T − τ_T² →p 0, where τ_T is the Dickey–Fuller τ_μ on the same path.

A quick simulation (k = 3, p = 1, 300 paths per size) agrees with 2 and 5: mean μ = 0.498, 0.4998,
0.4996, and the median |Tκ − τ²| = 0.30, 0.16, 0.09 at T = 500, 2000, 8000 (it halves when T
quadruples).

### What Lean exposed about the write-up's proof sketch

* **No error found, but a simpler route.** The sketch passes through ρ² (partialling D out of
  S₀₀ too). The exact identities show ρ² − κ = c²/(μ(1−μ)), so the sketch needs T·c² → 0. That
  holds only because of its "key lemma" (the cancellation Σcⱼ = 0 that makes the second component
  of s vanish). The exact identity **λ₂ = (μ/λ₁)·κ** avoids this. By `kappa_two`, κ only sees
  s₁g₂ − s₂g₁, and g → (0, σ²) kills s₂, so **s₂ only needs to be bounded** (O_p(1)), not to
  vanish. The key lemma is sufficient but not necessary.
* **The case p = k − 1.** Here μ = λ₁ = 1 exactly, so 1 − μ = 0, S₀₀·d is singular and the
  sketch's ρ² is undefined (it says the component "simply drops out"). The κ route has no
  1/(1 − μ) and covers this case directly.
* **The sketch's "+o_p(1)" in step (iv) needs μ bounded away from 0.** The exact bound
  |Tλ₂ − Tκ| ≤ Tκ·η/μ shows why; this is the hypothesis `mu_lim` with m > 0.


## Tier 4: the probability facts, proved from the shocks (new in v3)

Modules `LaggedJohansen/Shocks.lean`, `ShockMoments.lean`, `ShockBounds.lean`.

**Setting (`IIDShocks`)**: shocks ε₀, ε₁, … that are mutually independent (`iIndepFun`), mean zero,
with a common variance σ² > 0, each in L⁴ (finite fourth moment), and Var(εᵢ²) ≤ v₄. i.i.d. shocks with
E ε⁴ < ∞ satisfy this; identical distribution is not needed. Xₙ = ε₀ + ⋯ + ε_{n−1}.
**Model for the lagged pair (`momP0`)**: lag k ≥ 1, no lagged differences (p = 0), unrestricted
constant (all moments demeaned): the τ_μ / 8.18 case. Its moments are built from the shocks
(R₀ₜ = (ε_{t+k}, εₜ), Dₜ = X_{t+k} − Xₜ, trend X_{t+k}).

Everything uses elementary L²/Chebyshev arguments: no strong law, no Donsker.

| Theorem | Statement |
|---|---|
| `integral_mul_past` | E[φ(εₙ)·H] = E[φ(εₙ)]·E[H] for H depending only on ε₀…ε_{n−1} |
| `integral_sq_sum_of_orth` | E[(ΣZₜ)²] = ΣE[Zₜ²] for orthogonal square-integrable Zₜ |
| `avg_tendsto_of_orth` | weak LLN: orthogonal, E Zₜ² ≤ C ⇒ (1/T)ΣZₜ →p 0 |
| **`lagProd_lln`** | (1/T)Σ_{t<T} ε_{t+a}ε_{t+b} →p σ²·[a = b], for all fixed a, b |
| **`window_lln`** | windows uₜ = Σ_a c_a ε_{t+a}, vₜ = Σ_b d_b ε_{t+b}: (1/T)Σ uₜvₜ →p σ²Σ_a c_a d_a. This covers every sample second moment of Dₜ, of ΔX and of their fixed lags |
| `window_mean` | (1/T)Σ uₜ →p 0 |
| `tendstoInMeasure_comp` | continuous mapping in probability for finitely many statistics |
| `walk_sq_integral` | E[Xₙ²] = nσ² |
| **`walk_cross_bdd`** | (1/T)Σ ε_{t+a} X_{t+b} = O_p(1) for all fixed a, b |
| `h_bdd`, `Sxd_bdd` | the demeaned trend cross-moments h = S₀,X and S_xd are O_p(1) |
| **`mu_lim_p0`** | **μ_T →p 1/k** = 1/(k − p) with p = 0, as the write-up predicted |
| `Qss_bdd` | s'S₀₀⁻¹s = O_p(1) |
| **`eta_lim_p0`** | η_T →p 0, given `AntiConc` |
| **`kappa_bdd_p0`** | T κ_T = O_p(1), given `AntiConc` and regularity |
| **`lagged_pair_p0_limit_v3`** | the main theorem with `mu_lim`, `eta_lim`, `kappa_bdd` no longer assumed |

### Status of the v2 hypotheses (`LaggedPairAsymptotics`)

| v2 hypothesis | v3 status | Why |
|---|---|---|
| `mu_lim` (μ_T →p m > 0) | **proved** (p = 0, constant): m = 1/k | LLN for the stationary moments + continuous mapping |
| `eta_lim` (η_T →p 0) | **proved modulo `AntiConc`** | numerator s'S₀₀⁻¹s is O_p(1) (proved); the denominator S_xx·d must grow like T |
| `kappa_bdd` (Tκ_T = O_p(1)) | **proved modulo `AntiConc`** | 0 ≤ Tκ ≤ Tη = Qss·(T/S_xx·d) |
| `kappa_df` (Tκ_T − τ_T² →p 0) | still assumed | needs the Dickey–Fuller statistic defined from the same shocks and matched term by term (κ only sees s₁g₂ − s₂g₁ by `kappa_two`; g → (0, σ²), s₂ = O_p(1)); not formalized yet |
| `regular` | still assumed | positivity of sample moments on every path (holds a.s. for continuous shocks; false on null sets for discrete ones) |

**`AntiConc`** (new, named, not an axiom): T / S_xx·d = O_p(1), i.e. the demeaned Σ X²/T² does not
pile up near zero. This is the anti-concentration / small-ball fact. It is the finite-sample analogue
of ∫F² > 0 a.s. (proved in Tier 2 as `B_pos_ae`) and follows from Donsker plus that fact. An elementary
proof without Donsker needs a small-ball (Kolmogorov–Rogozin-type) inequality for random walks, which
Mathlib does not have. Second-moment methods (Chebyshev, Paley–Zygmund) bound how *large* Σ X² is,
not how small, so they can't give it.

Scope: Tier 4 covers p = 0 (no lagged differences). The LLN (`window_lln`) already covers the moments
for p > 0, but the partialling of lagged differences is not assembled into μ there.

## Tier 5: Donsker wired in; every earlier hypothesis discharged (new in v4)

### Where Donsker comes from

`atlas/MathlibExt/Probability/Donsker.lean` (ATLAS) proves
`MathlibExt.Probability.DonskerWanted.donsker_invariance_principle`: for i.i.d. X with mean 0,
variance 1 and a finite second moment, the polygonal partial-sum path S_n converges in
distribution, in C([0,1]) with the uniform topology, to a path that is almost surely a Brownian
motion (Mathlib's `IsBrownianReal`). `atlas/MathlibExt/Probability/BrownianMotionExistence.lean`
proves `ProbabilityTheory.exists_isBrownianReal`. Both were compiled here and audited with
`#print axioms`.

### How the limit is obtained (no Itô integral)

Everything the statistic needs is a continuous functional of the single path S_T (the polygonal
path of the standardised walk ε/σ), up to o_p(1). For a path f write
endv f = f(1), I f = ∫₀¹f, J f = ∫₀¹f², and

    Nfun f = (f(1)² − 1)/2 − f(1)·I f,   Dfun f = J f − (I f)²,   Tfun = Nfun/√Dfun,   Gfun = Nfun²/Dfun.

| File | Theorem | Statement |
|---|---|---|
| `OpCalc` | `tendstoInMeasure_comp_perturb` | F(V′) − F(V) →p 0 for V = O_p(1), V′ − V = o_p(1), F continuous |
| `OpCalc` | `ratio_approx`, `inv_approx`, `antiConc_of_approx` | quotients are stable when the denominator is anti-concentrated |
| `OpCalc` | `bddInProb_of_tendstoInDistribution`, `antiConc_of_tendstoInDistribution` | Portmanteau consequences: tightness; an a.s. positive limit gives anti-concentration |
| `OpCalc` | `tendstoInDistribution_continuousOn_comp` | continuous mapping for a map continuous only on an open set carrying the limit law |
| `PathFunctional` | `continuous_I`, `continuous_J`, `continuousOn_Gfun`, `continuousOn_Tfun` | the functionals are continuous (on {Dfun > 0} for the ratios) |
| `PathFunctional` | `riemann_error`, `I_riemann`, `J_riemann` | Riemann sums of the polygonal path vs. its integrals, with explicit error |
| `PathFunctional` | `ND_brownian`, `Gfun_brownian`, `Tfun_brownian` | on a Brownian path: Nfun = A, Dfun = B, Gfun = A·B⁻¹·A, Tfun = A/√B |
| `DonskerBridge` | `donsker_shocks` | Donsker applied to ε/σ |
| `DonskerBridge` | `sum_eps_walk` | discrete Itô formula: 2Σ ε_t X_t = X_end² − X_start² − Σ ε_t² |
| `DonskerBridge` | `u_sub_tendsto` | S₀ₓ/σ² = Nfun(S_T) + o_p(1) |
| `DonskerBridge` | `den_sub_tendsto` | S_xx·d/(Tσ²) = Dfun(S_T) + o_p(1) |
| `DonskerBridge` | `ratio_tendsto` | the explicit κ-ratio = Gfun(S_T) + o_p(1) |
| `Unconditional` | `antiConc_p0` | **v3's `AntiConc` is a theorem**: T/S_xx·d = O_p(1) |
| `Unconditional` | `degenerate_tendsto`, `regular_of_not_degenerate` | the sample moments are regular with probability → 1 |
| `Unconditional` | `nkappa_sub_G_tendsto`, `nkappa_bdd`, `lr_sub_G_tendsto` | T·κ_T and LR_T equal Gfun(S_T) + o_p(1) |
| `Unconditional` | `measurable_lr` | the statistic is measurable |
| `Unconditional` | **`lagged_pair_p0_limit_unconditional`** | LR_T →d A·B⁻¹·A = (A/√B)², for any Brownian motion W; B > 0 a.s. |
| `DickeyFuller` | `dfTau`, `dfTau_eq` | the Dickey–Fuller t-ratio with a constant on the same sample |
| `DickeyFuller` | **`dfTau_tendstoInDistribution`** | **τ_T →d A/√B** (the Dickey–Fuller τ_μ theorem, for these shocks) |
| `DickeyFuller` | **`lr_sub_dfTau_sq_tendsto`** | **LR_T − τ_T² →p 0** |
| `DickeyFuller` | `lagged_series_squared_dickey_fuller` | the three statements together |
| `Existence` | **`lagged_series_squared_dickey_fuller_exists`** | the same, with the Brownian motion constructed, not assumed |

The "A = ∫F dW" step is replaced by an exact identity: Σ ε_t X_t = (X_T² − Σ ε_t²)/2
(`sum_eps_walk`), whose path-functional limit is (W(1)² − 1)/2.

### Status of every earlier named hypothesis

| Hypothesis | Introduced | Status in v4 |
|---|---|---|
| `DonskerDF` (functional CLT for τ_T) | v1 | **Theorem**: `donskerDF_dfTau`, for the actual Dickey–Fuller statistic `dfTau` |
| gap LR_T − τ_T² →p 0 | v1 | **Theorem**: `lr_sub_dfTau_sq_tendsto` |
| `mu_lim` (first-step correlation → 1/k) | v2 | Theorem since v3 (`mu_lim_p0`) |
| `eta_lim`, `kappa_bdd` | v2 | **Theorems** (`eta_lim_p0` with `antiConc_p0`; `nkappa_bdd`) |
| `kappa_df` (T·κ_T − τ_T² →p 0) | v2 | **Theorem**: `nkappa_sub_dfTau_sq_tendsto` |
| `AntiConc` | v3 | **Theorem**: `antiConc_p0` |
| `regular` on every path | v2 | False as stated (it fails on null sets and at T = 0). **Replaced** by "regular off an event of vanishing probability" (`degenerate_tendsto`), which is all the proof needs |
| measurability of LR_T | v2 | **Theorem**: `measurable_lr` |

The v1–v3 conditional theorems are kept unchanged; the v4 theorems do not use their hypotheses.

### Do the Lean definitions mean what they should?

A machine-checked proof is only as good as its statement. `scripts/fidelity_check.py` implements
`momP0`, `lrLagged` and `dfTau` literally as written in Lean and compares them, path by path, with
a textbook Johansen eigen-solution on the raw pair (X_t, X_{t−k}) and with the OLS t-ratio:

- |LR − Johansen| ≤ 1.2e-13 and |τ − OLS t| ≤ 2.9e-14 over 1,200 simulated paths (k = 2, 3, 5);
- the first eigenvalue averages 1/k (0.333 for k = 3), as `mu_lim_p0` proves;
- with skewed shocks and k = 3, the median of |LR_T − τ_T²| is 0.35, 0.18, 0.088, 0.047 at
  T = 100, 400, 1600, 6400, and the 90/95/99% quantiles of LR_T at T = 6400 are 6.58/8.19/11.48.

## Tier 6: one lagged difference (new in v5)

Files: `LaggedJohansen/AbstractLimit.lean`, `LaggedJohansen/LaggedDiff.lean`.

### The model

Johansen's procedure with an unrestricted constant and one lagged difference regresses ΔZ_s and
Z_{s−1} on (1, ΔZ_{s−1}) and solves the eigenproblem for the residual moment matrices. For the
lagged pair under H0, with X_n = ε₀ + ⋯ + ε_{n−1} and observation s = t + k + 2 (t < T):

| object | in shocks | Lean |
|---|---|---|
| ΔZ_s (current differences) | (ε_{t+k+1}, ε_{t+1}) | `e1 (shiftE ε) k`, `e2 (shiftE ε)` |
| ΔZ_{s−1} (lagged differences) | (ε_{t+k}, ε_t) | `e1 ε k`, `e2 ε` |
| stationary direction of Z_{s−1} | X_{t+k+1} − X_{t+1} | `Dl (shiftE ε) k` |
| trend direction of Z_{s−1} | X_{t+k+1} | `X1 ε k` |

`shiftE ε i = ε (i+1)`. By Frisch–Waugh every residual moment is
`pm f g = S_fg − S_fw S_ww⁻¹ S_wg` (`pm`, `Qw`), and `momP1` is Johansen's moment system built
from these ten residual moments. The statistic is `lrLagged (momP1 ε k)`, the same
−T log(1 − λ₂) as before.

### How the proof is organised

1. **`AbstractLimit.lean`: the p = 0 argument, made independent of p.** The structure
   `PairLimitData` lists the ten facts the Tier 5 proof actually used about the moments: six
   stationary limits (S₀₀ → σ²I, S₀D → (0, σ²), S_DD → dσ²), one numerator approximation
   (S₀ₓ/σ² − N(path) →p 0), two boundedness facts, and one denominator approximation
   (Sₓₓ/(Tσ²) − D(path) →p 0). `abstract_lr_sub_G` proves LR_T − G(path_T) →p 0 from these
   alone, and `mu_tendsto` proves that the first eigenvalue's leading part tends to 1/d.
   For p = 0, d = k; for p = 1, d = k − 1.
2. **`LaggedDiff.lean`: the ten facts for p = 1** (`pairLimitData_p1`), relative to the
   polygonal path of the shifted shocks:
   - the current differences are uncorrelated with the lagged ones (`dm_e1_ne`; this is where
     k ≥ 2 is used: ε_{t+1} against ε_{t+k} needs k ≠ 1), so partialling leaves S₀₀, S₀D
     unchanged in the limit (`pm_tendsto`);
   - the stationary direction D = ε_{t+1} + ⋯ + ε_{t+k} contains the lagged shock ε_{t+k}
     (`Dw1`) but not ε_t (`Dw2`), so partialling removes exactly one σ²:
     S_DD → kσ² − σ² = (k − 1)σ². That is the whole reason the first eigenvalue moves from 1/k
     to 1/(k − 1);
   - the trend's moments with the lagged differences are bounded in probability (`X1_w_bdd`), so
     the corrections to S₀ₓ and Sₓₓ/T vanish (`Qw_small`, `Qw_bdd`) and the Tier 5 results for
     the shifted shocks carry over (`u_sub_tendsto`, `Sxx_scaled_sub_tendsto`).
3. **Conclusions** (`lagged_pair_p1_limit`, `lagged_series_p1_squared_dickey_fuller_exists`):
   τ_T →d τ, LR_T →d τ², LR_T − τ_T² →p 0, with Brownian motion constructed, not assumed.

Here τ_T is the plain Dickey–Fuller t-ratio with a constant computed on the same sample
(`dfTau (shiftE ε) k`). The *augmented* DF statistic with one lag has the same limit, but that
statement is not formalized here.

### Numerical check of the p = 1 definitions

`scripts/fidelity_check.py` implements `momP1` literally and compares it, path by path, with a
textbook Johansen eigen-solution with one lagged difference and with statsmodels'
`coint_johansen(det_order=0, k_ar_diff=1)`:

- |LR − Johansen| ≤ 2.8e-13 and |LR − statsmodels| ≤ 2.6e-13 over 1,200 simulated paths
  (k = 2, 3, 5; T = 60, 400);
- the first eigenvalue averages 1/(k − 1): 1.000, 0.500, 0.253 at k = 2, 3, 5 (T = 400);
- with skewed shocks and k = 3, the median of |LR_T − τ_T²| is 0.41, 0.22, 0.11, 0.053 at
  T = 100, 400, 1600, 6400, and the 90/95/99% quantiles of LR_T at T = 6400 are 6.68/8.48/11.95
  (4,000 paths; simulation noise in the second digit).

For k = 2 (and p = 1 = k − 1) the first eigenvalue equals 1 in every sample: after projection
on the lagged differences, the lagged shock survives and is shared by the two residual spaces,
that of the differences and that of the levels (the residual of the level difference is the
residual of the lagged shock). So the r = 0 statistic is infinite; the r ≤ 1 statistic and the
theorem are unaffected.

## Tier 8: break dates and rank p-values

File: `LaggedJohansen/Breakpoints.lean`; axioms: `scripts/AxiomsBreak.lean`. All statements are for
finite samples; there is no limit theory for breaks here.

- `lr_sup_eq`, `lr_argmax_iff`: the largest rank statistic over candidate dates is
  T log(1 + max t²/df), attained at the same dates as the largest t².
- `tStat_break_invariant`, `lm_series_break_invariant`: with the level, slope and impulse dummies at
  date b partialled out, the regression data and the Lee-Strazicich detrended series do not depend on
  the size of a break at b.
- `all_dates_level`, `date_set_level`: level of a test that must reject at every date of a set.
- `card_small_rank`, `rank_pvalue_level`: the p-value "share of the N paths, the observed one
  included, with a statistic at least as large" is at most k/N with probability at most k/N if
  the event has the same probability for every path. Exchangeability of sign-flipped paths, which gives
  that hypothesis, is assumed in this statement and argued on paper.

Not formalized: the validity of the bootstrap in `break_test`.

## Tier 7: the vector version, exact form (new in v6)

File: `LaggedJohansen/VectorExact.lean`. Paper proof and numerical checks: `vector_version.pdf`.

Stack an n-dimensional series with its own lag, Z_t = (Y_t, Y_{t-k}). With p = k - 1 lagged
differences, the residual of Y_{t-1} - Y_{t-1-k} equals the residual of ΔY_{t-k}, so the two sides
of Johansen's eigenproblem share a block. Proved for arbitrary block sizes and arbitrary real
moment blocks (only det S_cc ≠ 0 assumed):

| Theorem | Statement |
|---|---|
| **`det_stacked_shared`** | stacked characteristic determinant = (λ − 1)^{dim C} · det(S_cc)² · (determinant after partialling C) |
| `stacked_root_iff` | for λ ≠ 1 the two determinants vanish together |
| **`stacked_data_identity`** | the same for data matrices and a symmetric residual maker M with M·D = M·C |
| `lag_block`, `resid_mul_self`, `resid_mul_of_mul_zero` | M·D = M·C when D − C is in the partialled span; `resid M C` annihilates C and everything M annihilates |
| `pencil_congr`, `pencil_eq` | invariance under change of basis; link to det(λS₁₁ − S₁₀S₀₀⁻¹S₀₁) |

Meaning: the stacked system has n eigenvalues equal to 1 and its other n eigenvalues are
Johansen's eigenvalues for Y_t with 2k − 1 lagged differences, for any data, on every sample for
which the moment matrices involved are non-singular.
`scripts/exact_vector_check.py` confirms this on data to 1e-12 for n = 1, 2, 3.

Not formalized: the asymptotic equivalence for p < k − 1 (paper proof in `vector_version.pdf`,
simulations in `scripts/idea_tests.py`), and the step from roots of the determinant to the ordered
eigenvalues and test statistics.

## What is still not covered

1. **Two or more lagged differences (p ≥ 2).** Proved: p = 0 (k ≥ 1) and p = 1 (k ≥ 2). The
   abstract theorem `abstract_lr_sub_G` already handles any p; what is missing for p ≥ 2 is the
   bookkeeping that the 2p lagged shocks have a nonsingular moment matrix and are uncorrelated
   with the current differences (true for p < k), giving d = k − p.
2. **Other deterministic terms.** No constant, restricted constant and trend are not covered.
3. **Shock assumptions.** i.i.d. with a finite fourth moment. Donsker itself needs only a second
   moment; the fourth moment is used by the elementary (Chebyshev) laws of large numbers of
   Tier 4. Martingale-difference, heteroskedastic or serially correlated shocks, and
   infinite-variance shocks (where the limit is not Brownian), are not covered.
4. **Reading A as a stochastic integral.** `Afun` is the explicit functional
   (W(1)² − 1)/2 − W(1)∫W. By Itô's formula the first term is ∫₀¹W dW, so A = ∫₀¹W dW − W(1)∫₀¹W.
   This is what the usual notation ∫₀¹F dW with F = W − ∫W stands for; F depends on the whole
   path, so that expression is not an Itô integral of an adapted integrand. Neither the Itô
   formula nor this reading is machine-checked here, and nothing in the theorems depends on
   them: the limit law is stated through the explicit functional.
5. **Provenance of the vendored proofs.** The ATLAS files were produced by an autoformalization
   pipeline and are not part of Mathlib. Lean's kernel checked them here and the axiom audit is
   clean, so the risk is limited to the statements, which are short and were read against the
   textbook versions (see the docstrings of `donsker_invariance_principle` and
   `exists_isBrownianReal`).
6. **Critical values as numbers.** The theorems identify the limit law as that of τ². They do not
   compute its quantiles, which remain simulation-based. Three sets of numbers appear in this
   project and have different provenance: 6.50/8.18/11.65 (10%/5%/1%) are the values tabulated in
   the 2016 thesis; 6.51/8.11/11.55 are from the thesis's own simulation; 6.59/8.20/11.78 are the
   values in the current package tables (2,000,000 replications, `tools/make_tables.py`).
7. **Exceptional samples.** Lean's functions are total: division by zero gives zero and the
   logarithm is defined for all reals. On samples where a moment matrix is singular the Lean
   statistic therefore has some value, which is one admissible convention for the limit theorem
   (such samples have probability tending to zero) but is not what the software does there: the
   packages stop with an error.

## Remaining `sorry`s

None.

## Author and acknowledgements

Author: Edward Herranz. Claude Fable 5.2 and Claude Opus 5.6 (Anthropic) were used for the Lean
coding and drafting, under the author's direction. ChatGPT 6.3 Astra (OpenAI) and Gemini 4 Neon (Google) were used for reviews.
Responsibility for the content rests with the author.

The vendored files in `atlas/` are Meta's and keep their own licence and notice.
