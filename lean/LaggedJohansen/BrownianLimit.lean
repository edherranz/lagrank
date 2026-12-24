/-
Tier 2 (stretch): the Brownian-motion limit.

Let W be a standard real Brownian motion (Mathlib's `IsBrownianReal`: Gaussian finite-dimensional
laws with covariance min(s,t), and a.s. continuous paths).  On [0,1] define
  W̄ = ∫₀¹ W(s) ds,      F(s) = W(s) − W̄   (demeaned Brownian motion),
  B = ∫₀¹ F(s)² ds,
  A = ∫₀¹ F dW.
Johansen's one-common-trend limit of the λ-max / trace statistic for r ≤ 1 is  A · B⁻¹ · A,
and the Dickey–Fuller τ_μ limit is  A / √B.

What is proved here (no `sorry`):
* `B_nonneg`: B ≥ 0 for every path;
* `johansenLimit_eq_tauLimit_sq`: A·B⁻¹·A = (A/√B)² for every path (pure algebra given B ≥ 0);
* `B_pos_ae`: B > 0 almost surely (needs path continuity, W(0)=0 a.s., and W(1) ~ N(0,1) having
  no atoms), so the ratio is genuinely well defined;
* `johansen_r_le_one_limit`: assuming the named hypothesis `DonskerDF` (the functional CLT
  for the Dickey–Fuller τ statistic, not in Mathlib) and Tier 1's LR − τ² →p 0,
  LR_T →d A·B⁻¹·A, which equals (τ_μ limit)².

Update (v4): `DonskerDF` is now a theorem for the actual Dickey–Fuller statistic
(`DickeyFuller.donskerDF_dfTau`), using Donsker's theorem from ATLAS; see `Unconditional.lean`.

What was *assumed* in this file when it was written:
* `A` is the stochastic integral ∫₀¹ F dW.  Mathlib has no Itô integral, so we use its
  standard Itô-formula value  ∫₀¹ F dW = (W(1)² − 1)/2 − W(1)·W̄
  (from ∫W dW = (W(1)² − 1)/2 and ∫ W̄ dW = W̄·W(1)).  That identification is the classical Itô
  step and is *not* machine-checked here.  Nothing in the theorems below depends on it except
  the interpretation of `Afun` as "∫ F dW".
* Donsker / functional CLT (and its continuous-mapping consequence for τ_T) is the explicit
  hypothesis structure `DonskerDF`, not an axiom.
-/
import Mathlib
import LaggedJohansen.Asymptotic

open MeasureTheory Filter ProbabilityTheory Set
open scoped NNReal

namespace LaggedJohansen

variable {Ω : Type*}

/-- The Brownian path as a function on ℝ (clamped at 0 via `toNNReal`). -/
noncomputable def path (W : ℝ≥0 → Ω → ℝ) (ω : Ω) (s : ℝ) : ℝ := W s.toNNReal ω

/-- W̄ = ∫₀¹ W(s) ds. -/
noncomputable def pathMean (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : ℝ := ∫ s in (0 : ℝ)..1, path W ω s

/-- Demeaned Brownian motion F(s) = W(s) − W̄. -/
noncomputable def demeaned (W : ℝ≥0 → Ω → ℝ) (ω : Ω) (s : ℝ) : ℝ := path W ω s - pathMean W ω

/-- B = ∫₀¹ F(s)² ds. -/
noncomputable def Bfun (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : ℝ := ∫ s in (0 : ℝ)..1, demeaned W ω s ^ 2

/-- A = ∫₀¹ F dW, written via its Itô-formula value (see the module docstring). -/
noncomputable def Afun (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : ℝ :=
  (W 1 ω ^ 2 - 1) / 2 - W 1 ω * pathMean W ω

/-- Dickey–Fuller τ_μ limit  A / √B. -/
noncomputable def tauLimit (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : ℝ := Afun W ω / Real.sqrt (Bfun W ω)

/-- Johansen one-common-trend limit  A · B⁻¹ · A. -/
noncomputable def johansenLimit (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : ℝ :=
  Afun W ω * (Bfun W ω)⁻¹ * Afun W ω

theorem B_nonneg (W : ℝ≥0 → Ω → ℝ) (ω : Ω) : 0 ≤ Bfun W ω :=
  intervalIntegral.integral_nonneg zero_le_one fun _ _ => sq_nonneg _

/-- **The key identity**: the Johansen limit is the square of the Dickey–Fuller limit,
path by path. -/
theorem johansenLimit_eq_tauLimit_sq (W : ℝ≥0 → Ω → ℝ) (ω : Ω) :
    johansenLimit W ω = tauLimit W ω ^ 2 := by
  unfold johansenLimit tauLimit
  rw [div_pow, Real.sq_sqrt (B_nonneg W ω)]
  ring

theorem path_continuous {W : ℝ≥0 → Ω → ℝ} {ω : Ω} (h : Continuous (W · ω)) :
    Continuous (path W ω) :=
  h.comp continuous_real_toNNReal

/-- Deterministic core of `B_pos_ae`: for a continuous path with W(0)=0 and W(1)≠0,
∫₀¹ F² > 0. -/
theorem B_pos_of_path {W : ℝ≥0 → Ω → ℝ} {ω : Ω} (hc : Continuous (W · ω))
    (h0 : W 0 ω = 0) (h1 : W 1 ω ≠ 0) : 0 < Bfun W ω := by
  have hF : Continuous (demeaned W ω) := (path_continuous hc).sub continuous_const
  have hF2 : Continuous fun s => demeaned W ω s ^ 2 := hF.pow 2
  -- F is not identically zero on (0,1): otherwise by continuity F(0) = F(1) = 0, so W(1) = W(0).
  have hne : ∃ s ∈ Ioo (0 : ℝ) 1, demeaned W ω s ≠ 0 := by
    by_contra hcon
    push Not at hcon
    have heq : EqOn (demeaned W ω) (fun _ => 0) (Icc 0 1) := by
      have : EqOn (demeaned W ω) (fun _ => 0) (Ioo 0 1) := fun s hs => hcon s hs
      refine this.of_subset_closure hF.continuousOn continuousOn_const Ioo_subset_Icc_self ?_
      rw [closure_Ioo zero_ne_one]
    have e0 := heq (left_mem_Icc.2 zero_le_one)
    have e1 := heq (right_mem_Icc.2 zero_le_one)
    simp only [demeaned, path, Real.toNNReal_zero, Real.toNNReal_one] at e0 e1
    exact h1 (by linarith)
  obtain ⟨s0, hs0, hFs0⟩ := hne
  rw [Bfun, intervalIntegral.integral_pos_iff_support_of_nonneg_ae']
  · refine ⟨zero_lt_one, ?_⟩
    -- the open set {F² ≠ 0} ∩ (0,1) is nonempty, hence has positive Lebesgue measure
    have hopen : IsOpen ((Function.support fun s => demeaned W ω s ^ 2) ∩ Ioo 0 1) :=
      (isOpen_ne_fun hF2 continuous_const).inter isOpen_Ioo
    have hnon : ((Function.support fun s => demeaned W ω s ^ 2) ∩ Ioo 0 1).Nonempty :=
      ⟨s0, by simpa [Function.mem_support] using hFs0, hs0⟩
    calc (0 : ENNReal) < volume ((Function.support fun s => demeaned W ω s ^ 2) ∩ Ioo 0 1) :=
          hopen.measure_pos volume hnon
      _ ≤ volume ((Function.support fun s => demeaned W ω s ^ 2) ∩ Ioc 0 1) :=
          measure_mono (inter_subset_inter_right _ Ioo_subset_Ioc_self)
  · exact Eventually.of_forall fun _ => sq_nonneg _
  · exact hF2.intervalIntegrable 0 1

/-- **B > 0 almost surely** for a standard Brownian motion. -/
theorem B_pos_ae [MeasurableSpace Ω] {W : ℝ≥0 → Ω → ℝ} {P : Measure Ω} (hW : IsBrownianReal W P) :
    ∀ᵐ ω ∂P, 0 < Bfun W ω := by
  -- W(1) ≠ 0 a.s., since W(1) ~ N(0,1) has no atoms
  have hW1 : ∀ᵐ ω ∂P, W 1 ω ≠ 0 := by
    have hlaw := hW.hasLaw_eval 1
    have := nullSingletonClass_gaussianReal (μ := 0) (v := (1 : ℝ≥0)) one_ne_zero
    rw [ae_iff]
    simp only [ne_eq, not_not]
    have : {ω | W 1 ω = 0} = W 1 ⁻¹' {0} := rfl
    rw [this, ← Measure.map_apply_of_aemeasurable hlaw.aemeasurable (measurableSet_singleton 0),
      hlaw.map_eq]
    exact measure_singleton 0
  filter_upwards [hW.cont, hW.eval_zero_ae_eq_zero, hW1] with ω hc h0 h1
  exact B_pos_of_path hc h0 h1

/-- **Named hypothesis (not proved, not an axiom)**: the functional CLT for the Dickey–Fuller
τ statistic.  It packages Donsker's invariance principle plus the continuous-mapping step for
the functional (A, B) ↦ A/√B:  the sample τ_T (computed on the lagged-series system) converges
in distribution to τ_μ = A/√B built from a standard Brownian motion `W` on `(Ω', Q)`. -/
structure DonskerDF {Ω₀ Ω' : Type*} [MeasurableSpace Ω₀] [MeasurableSpace Ω']
    (P : Measure Ω₀) [IsProbabilityMeasure P] (Q : Measure Ω') [IsProbabilityMeasure Q]
    (tauT : ℕ → Ω₀ → ℝ) (W : ℝ≥0 → Ω' → ℝ) : Prop where
  brownian : IsBrownianReal W Q
  tendsto : TendstoInDistribution tauT atTop (tauLimit W) (fun _ => P) Q

/-- **Main Tier 2 theorem.**  Under the named Donsker hypothesis and Tier 1's
LR_T − τ_T² →p 0, the Johansen r ≤ 1 statistic LR_T converges in distribution to the Johansen
one-trend limit A·B⁻¹·A; that limit is (A/√B)², the square of the Dickey–Fuller τ_μ limit, and
B > 0 almost surely.  Hence the r ≤ 1 critical values are the squared Dickey–Fuller ones,
up to the (small) upper-tail mass of τ_μ (`measure_sq_gt_sq`). -/
theorem johansen_r_le_one_limit {Ω₀ Ω' : Type*} [MeasurableSpace Ω₀] [MeasurableSpace Ω']
    {P : Measure Ω₀} [IsProbabilityMeasure P] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    {tauT LR : ℕ → Ω₀ → ℝ} {W : ℝ≥0 → Ω' → ℝ}
    (hD : DonskerDF P Q tauT W)
    (hgap : TendstoInMeasure P (fun n ω => LR n ω - tauT n ω ^ 2) atTop 0)
    (hLR : ∀ n, AEMeasurable (LR n) P) :
    TendstoInDistribution LR atTop (johansenLimit W) (fun _ => P) Q ∧
      (∀ ω, johansenLimit W ω = tauLimit W ω ^ 2) ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) := by
  refine ⟨?_, johansenLimit_eq_tauLimit_sq W, B_pos_ae hD.brownian⟩
  have h := tendstoInDistribution_of_sq_approx hD.tendsto hgap hLR
  have hfun : (fun ω => tauLimit W ω ^ 2) = johansenLimit W :=
    funext fun ω => (johansenLimit_eq_tauLimit_sq W ω).symm
  rw [hfun] at h
  exact h

/-- Critical-value corollary in the limit:  Q(A·B⁻¹·A > c²) = Q(τ_μ < −c) + Q(τ_μ > c). -/
theorem johansenLimit_tail {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'}
    {W : ℝ≥0 → Ω' → ℝ} (htau : AEMeasurable (tauLimit W) Q) {c : ℝ} (hc : 0 ≤ c) :
    Q {ω | c ^ 2 < johansenLimit W ω} =
      Q {ω | tauLimit W ω < -c} + Q {ω | c < tauLimit W ω} := by
  simp_rw [johansenLimit_eq_tauLimit_sq]
  exact measure_sq_gt_sq htau hc

end LaggedJohansen
