/-
Tier 5: the lagged-series limit theorem with no asymptotic hypotheses left.

For i.i.d. shocks with mean 0, variance σ² > 0 and a finite fourth moment, lag k ≥ 1, no lagged
differences (p = 0) and an unrestricted constant, the Johansen r ≤ 1 statistic of the lagged pair
(X_t, X_{t−k}) converges in distribution to A·B⁻¹·A = (A/√B)², the square of the Dickey–Fuller
τ_μ limit, built from any standard Brownian motion.

Donsker's invariance principle is no longer a hypothesis: it is ATLAS's theorem, applied in
`DonskerBridge.donsker_shocks`. The v3 hypotheses are all discharged here:
* `antiConc_p0`: the anti-concentration hypothesis `AntiConc` (T/S_xx·d = O_p(1));
* `degenerate_tendsto`: the sample moments are non-degenerate with probability → 1 (this
  replaces "regular on every path", which is false in general);
* `nkappa_sub_G_tendsto`: T·κ_T = Gfun(path) + o_p(1) (this replaces the matching with a
  separately defined Dickey–Fuller statistic);
* `measurable_lr`: measurability of the statistic.
Main result: `lagged_pair_p0_limit_unconditional`.
-/
import Mathlib
import LaggedJohansen.DonskerBridge

open MeasureTheory Filter ProbabilityTheory Topology Finset
open MathlibExt.Probability.DonskerWanted
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

open PathFn

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-! ## Helpers -/

theorem tendsto_measure_union {A B : ℕ → Set Ω} (hA : Tendsto (fun n => P (A n)) atTop (𝓝 0))
    (hB : Tendsto (fun n => P (B n)) atTop (𝓝 0)) :
    Tendsto (fun n => P (A n ∪ B n)) atTop (𝓝 0) := by
  have h := hA.add hB
  rw [add_zero] at h
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le)
    fun n => measure_union_le _ _

/-- If X_n →p m > 0 then P(X_n ≤ 0) → 0. -/
theorem measure_nonpos_tendsto {X : ℕ → Ω → ℝ} {m : ℝ} (hm : 0 < m)
    (h : TendstoInMeasure P (fun n ω => X n ω - m) atTop 0) :
    Tendsto (fun n => P {ω | X n ω ≤ 0}) atTop (𝓝 0) := by
  have h1 := measure_lt_sub_tendsto (half_pos hm) (tendstoInMeasure_const_iff.2 h)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h1 (fun _ => zero_le)
    fun n => measure_mono fun ω hω => ?_
  simp only [Set.mem_ofPred_eq] at hω ⊢
  linarith

theorem tendstoInMeasure_zero_of_eq_off' {f : ℕ → Ω → ℝ} {bad : ℕ → Set Ω}
    (hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0))
    (h : ∀ᶠ n in atTop, ∀ ω, ω ∉ bad n → f n ω = 0) : TendstoInMeasure P f atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbad
    (Eventually.of_forall fun _ => zero_le) (h.mono fun n hn => measure_mono fun ω hω => ?_)
  simp only [Set.mem_ofPred_eq] at hω
  by_contra hcon
  rw [hn ω hcon, abs_zero] at hω
  linarith

/-! ## Non-degeneracy of the sample moments -/

/-- The event on which the sample moments of the lagged pair are degenerate. -/
def degenerate (ε : ℕ → Ω → ℝ) (k n : ℕ) : Set Ω :=
  (({ω | Fdet (fun i => muStats ε k i n ω) ≤ 0} ∪ {ω | qnFun (fun i => muStats ε k i n ω) ≤ 0})
    ∪ {ω | Fdd (fun i => muStats ε k i n ω) ≤ 0}) ∪ {ω | (momP0 ε k n ω).Sxxd ≤ 0}

/-- Off the degenerate event the moments are regular (so Johansen's eigenvalue algebra applies)
and g'S₀₀⁻¹g > 0. -/
theorem regular_of_not_degenerate {k n : ℕ} {ω : Ω} (h : ω ∉ degenerate ε k n) :
    (momP0 ε k n ω).Regular ∧ 0 < (momP0 ε k n ω).Ngg := by
  simp only [degenerate, Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h
  obtain ⟨⟨⟨hdet, hq⟩, hdd⟩, hx⟩ := h
  have hdet' : 0 < dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω
      - dm (e1 ε k) (e2 ε) n ω ^ 2 := hdet
  have hdd' : 0 < dm (Dl ε k) (Dl ε k) n ω := hdd
  have hq' : 0 < Reduction.Two.qn (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
      (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω] := hq
  refine ⟨Reduction.Two.mk_regular _ _ _ hdet' _ _ hdd' hx, ?_⟩
  show 0 < Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
      (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
  rw [Reduction.Two.Q_eq_qn]
  exact div_pos hq' hdet'

theorem kappa_ratio_algebra {n σ2 q S X : ℝ} (hn : n ≠ 0) (hσ : σ2 ≠ 0) (hq : q ≠ 0) :
    n * (X / (q * S)) = X * q⁻¹ / σ2 / (S / (n * σ2)) := by
  rcases eq_or_ne S 0 with hS | hS
  · simp [hS]
  · field_simp

/-- **T·κ as an explicit ratio**: off the degenerate event,
T·κ = [(g₀h₁ − g₁h₀)²/(qn(g,g)·σ²)] / [S_xx·d/(Tσ²)]. -/
theorem n_kappa_eq (hs : 0 < σ2) (k : ℕ) {n : ℕ} (hn : n ≠ 0) {ω : Ω}
    (h : ω ∉ degenerate ε k n) :
    (n : ℝ) * (momP0 ε k n ω).kappa
      = NumS ε σ2 k n ω / ((momP0 ε k n ω).Sxxd / (n * σ2)) := by
  have h' := h
  simp only [degenerate, Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h'
  obtain ⟨⟨⟨hdet, hq⟩, -⟩, -⟩ := h'
  have hdet' : dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω
      - dm (e1 ε k) (e2 ε) n ω ^ 2 ≠ 0 := ne_of_gt hdet
  have hq' : Reduction.Two.qn (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
      (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      = qnFun (fun i => muStats ε k i n ω) := rfl
  have hQ : Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
      (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      = qnFun (fun i => muStats ε k i n ω)
        / (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2) := by
    rw [Reduction.Two.Q_eq_qn, hq']
  have hg : Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
      (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω] ≠ 0 := by
    rw [hQ]; exact div_ne_zero hq.ne' hdet'
  have hk2 : (momP0 ε k n ω).kappa
      = ((dm (e1 ε k) (Xl ε k) n ω - (momP0 ε k n ω).beta * dm (e1 ε k) (Dl ε k) n ω)
            * dm (e2 ε) (Dl ε k) n ω
          - (dm (e2 ε) (Xl ε k) n ω - (momP0 ε k n ω).beta * dm (e2 ε) (Dl ε k) n ω)
            * dm (e1 ε k) (Dl ε k) n ω) ^ 2
        / ((dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)
          * Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
              (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
              ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
          * (momP0 ε k n ω).Sxxd) :=
    Reduction.Two.kappa_two _ _ _ hdet' ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      ![dm (e1 ε k) (Xl ε k) n ω, dm (e2 ε) (Xl ε k) n ω] _ _ _ hg
  have e1' : ((dm (e1 ε k) (Xl ε k) n ω - (momP0 ε k n ω).beta * dm (e1 ε k) (Dl ε k) n ω)
            * dm (e2 ε) (Dl ε k) n ω
          - (dm (e2 ε) (Xl ε k) n ω - (momP0 ε k n ω).beta * dm (e2 ε) (Dl ε k) n ω)
            * dm (e1 ε k) (Dl ε k) n ω) ^ 2
      = (dm (e1 ε k) (Dl ε k) n ω * dm (e2 ε) (Xl ε k) n ω
          - dm (e2 ε) (Dl ε k) n ω * dm (e1 ε k) (Xl ε k) n ω) ^ 2 := by ring
  have e2' : (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)
      * Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω)
          (dm (e2 ε) (e2 ε) n ω) ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
          ![dm (e1 ε k) (Dl ε k) n ω, dm (e2 ε) (Dl ε k) n ω]
      = qnFun (fun i => muStats ε k i n ω) := by
    rw [hQ, mul_div_cancel₀ _ hdet']
  rw [hk2, e1', e2']
  exact kappa_ratio_algebra (Nat.cast_ne_zero.2 hn) hs.ne' hq.ne'

/-! ## Measurability of the statistic -/

theorem measurable_avg {f : ℕ → Ω → ℝ} (hf : ∀ t, Measurable (f t)) (n : ℕ) :
    Measurable (avg f n) := by
  show Measurable fun ω => (n : ℝ)⁻¹ * ∑ t ∈ range n, f t ω
  exact (Finset.measurable_sum _ fun t _ => hf t).const_mul _

theorem measurable_dm {f g : ℕ → Ω → ℝ} (hf : ∀ t, Measurable (f t))
    (hg : ∀ t, Measurable (g t)) (n : ℕ) : Measurable (dm f g n) := by
  show Measurable fun ω => avg (fun t ω => f t ω * g t ω) n ω - avg f n ω * avg g n ω
  exact (measurable_avg (fun t => (hf t).mul (hg t)) n).sub
    ((measurable_avg hf n).mul (measurable_avg hg n))

theorem measurable_Q {a b c u0 u1 w0 w1 : Ω → ℝ} (ha : Measurable a) (hb : Measurable b)
    (hc : Measurable c) (hu0 : Measurable u0) (hu1 : Measurable u1) (hw0 : Measurable w0)
    (hw1 : Measurable w1) :
    Measurable fun ω => Reduction.Two.Q (a ω) (b ω) (c ω) ![u0 ω, u1 ω] ![w0 ω, w1 ω] := by
  simp only [Reduction.Two.Q, Matrix.cons_val]
  fun_prop

/-- The lagged-series statistic is a measurable function of the shocks. -/
theorem measurable_lr (H : IIDShocks P ε σ2 v4) (k n : ℕ) :
    Measurable (lrLagged (momP0 ε k) (fun n => (n : ℝ)) n) := by
  have me1 : ∀ t, Measurable (e1 ε k t) := fun t => H.meas (t + k)
  have me2 : ∀ t, Measurable (e2 ε t) := fun t => H.meas t
  have mw : ∀ j, Measurable (walk ε j) := fun j =>
    Finset.measurable_sum _ fun i _ => H.meas i
  have mX : ∀ t, Measurable (Xl ε k t) := fun t => mw (t + k)
  have mD : ∀ t, Measurable (Dl ε k t) := fun t => (mw (t + k)).sub (mw t)
  have hSdd : Measurable fun ω => (momP0 ε k n ω).Sdd := measurable_dm mD mD n
  have hSxd : Measurable fun ω => (momP0 ε k n ω).Sxd := measurable_dm mX mD n
  have hSxx : Measurable fun ω => (momP0 ε k n ω).Sxx := measurable_dm mX mX n
  have hNgg : Measurable fun ω => (momP0 ε k n ω).Ngg :=
    measurable_Q (measurable_dm me1 me1 n) (measurable_dm me1 me2 n) (measurable_dm me2 me2 n)
      (measurable_dm me1 mD n) (measurable_dm me2 mD n) (measurable_dm me1 mD n)
      (measurable_dm me2 mD n)
  have hNgh : Measurable fun ω => (momP0 ε k n ω).Ngh :=
    measurable_Q (measurable_dm me1 me1 n) (measurable_dm me1 me2 n) (measurable_dm me2 me2 n)
      (measurable_dm me1 mD n) (measurable_dm me2 mD n) (measurable_dm me1 mX n)
      (measurable_dm me2 mX n)
  have hNhh : Measurable fun ω => (momP0 ε k n ω).Nhh :=
    measurable_Q (measurable_dm me1 me1 n) (measurable_dm me1 me2 n) (measurable_dm me2 me2 n)
      (measurable_dm me1 mX n) (measurable_dm me2 mX n) (measurable_dm me1 mX n)
      (measurable_dm me2 mX n)
  have hlam : Measurable fun ω => (momP0 ε k n ω).lam2 := by
    simp only [Reduction.Moments.lam2, Reduction.Moments.mu, Reduction.Moments.eta,
      Reduction.Moments.disc, Reduction.Moments.csq, Reduction.Moments.Qss,
      Reduction.Moments.Qsg, Reduction.Moments.Sxxd, Reduction.Moments.beta]
    fun_prop
  show Measurable fun ω => -(n : ℝ) * Real.log (1 - (momP0 ε k n ω).lam2)
  fun_prop

/-! ## The limit theorem -/

section Main

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- S_xx·d/(Tσ²) is anti-concentrated: it is Dfun(path) + o_p(1) and ∫F² > 0 a.s. -/
theorem antiConc_den (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    AntiConcSeq P (fun n ω => (momP0 ε k n ω).Sxxd / (n * σ2)) :=
  antiConc_of_approx (antiConc_Dfun hD hpos) (den_sub_tendsto H hs hk hD)

/-- The v3 anti-concentration hypothesis `AntiConc` (T/S_xx·d = O_p(1)), now a theorem. -/
theorem antiConc_of_path (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) : AntiConc P ε k := by
  unfold AntiConc
  refine bddInProb_congr (fun n ω => ?_)
    (bddInProb_const_mul σ2⁻¹ (bddInProb_inv_of_antiConc (antiConc_den H hs hk hD hpos)))
  have hσ : σ2 ≠ 0 := hs.ne'
  rw [div_eq_mul_inv, mul_inv, inv_inv]
  generalize ((momP0 ε k n ω).Sxxd)⁻¹ = Si
  field_simp

/-- The sample moments are non-degenerate with probability tending to one. -/
theorem degenerate_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    Tendsto (fun n => P (degenerate ε k n)) atTop (𝓝 0) := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have h1 : Tendsto (fun n => P {ω | Fdet (fun i => muStats ε k i n ω) ≤ 0}) atTop (𝓝 0) := by
    refine measure_nonpos_tendsto (m := σ2 ^ 2) (by positivity) ?_
    have := stat_tendsto H hk Fdet (by unfold Fdet Fa Fb Fc; fun_prop)
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    simp [Fdet, Fa, Fb, Fc, muLimits]
    ring
  have h2 : Tendsto (fun n => P {ω | qnFun (fun i => muStats ε k i n ω) ≤ 0}) atTop (𝓝 0) := by
    refine measure_nonpos_tendsto (m := σ2 ^ 3) (by positivity) ?_
    have := stat_tendsto H hk qnFun continuous_qnFun
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    rw [qnFun_limit]
  have h3 : Tendsto (fun n => P {ω | Fdd (fun i => muStats ε k i n ω) ≤ 0}) atTop (𝓝 0) := by
    refine measure_nonpos_tendsto (m := k * σ2) (by positivity) ?_
    have := stat_tendsto H hk Fdd (by unfold Fdd; fun_prop)
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    simp [Fdd, muLimits]
  have h4 : Tendsto (fun n => P {ω | (momP0 ε k n ω).Sxxd ≤ 0}) atTop (𝓝 0) := by
    have h := measure_nonpos_tendsto_of_antiConc (antiConc_den H hs hk hD hpos)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le)
      fun n => measure_mono fun ω hω => ?_
    simp only [Set.mem_ofPred_eq] at hω ⊢
    exact div_nonpos_of_nonpos_of_nonneg hω (by positivity)
  exact tendsto_measure_union (tendsto_measure_union (tendsto_measure_union h1 h2) h3) h4

/-- **T·κ_T is the path functional, up to o_p(1).** -/
theorem nkappa_sub_G_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P
      (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa - Gfun (Spath ε σ2 n ω)) atTop 0 := by
  have h1 : TendstoInMeasure P (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa
      - NumS ε σ2 k n ω / ((momP0 ε k n ω).Sxxd / (n * σ2))) atTop 0 := by
    refine tendstoInMeasure_zero_of_eq_off' (degenerate_tendsto H hs hk hD hpos) ?_
    filter_upwards [eventually_ne_atTop 0] with n hn ω hω
    rw [n_kappa_eq hs k hn hω, sub_self]
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_add h1 (ratio_tendsto H hs hk hD hpos))
  ring

/-- **LR_T − T·κ_T →p 0**, with regularity only required off an event of vanishing
probability. -/
theorem lr_sub_nkappa_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (heta : TendstoInMeasure P (fun n ω => (momP0 ε k n ω).eta) atTop 0)
    (hkb : BddInProb P (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa))
    (hdeg : Tendsto (fun n => P (degenerate ε k n)) atTop (𝓝 0)) :
    TendstoInMeasure P (fun (n : ℕ) ω => lrLagged (momP0 ε k) (fun n => (n : ℝ)) n ω
      - (n : ℝ) * (momP0 ε k n ω).kappa) atTop 0 := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hmpos : (0 : ℝ) < 1 / k := by positivity
  have hmu := mu_lim_p0 H hs hk
  set bad : ℕ → Set Ω := fun n =>
    ({ω | (momP0 ε k n ω).mu < 1 / (k : ℝ) - 1 / (k : ℝ) / 2}
      ∪ {ω | 1 / 2 < (momP0 ε k n ω).eta}) ∪ degenerate ε k n with hbaddef
  have hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0) :=
    tendsto_measure_union (tendsto_measure_union
      (measure_lt_sub_tendsto (half_pos hmpos) hmu)
      (measure_gt_tendsto (by norm_num) heta)) hdeg
  refine tendstoInMeasure_zero_of_bound (C := 2 + 2 / (1 / (k : ℝ))) (by positivity) hkb heta
    tendstoInMeasure_zero_fun hbad ?_
  intro n ω hω
  simp only [hbaddef, Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hω
  obtain ⟨⟨hmu1, heta1⟩, hnd⟩ := hω
  obtain ⟨hR, hg⟩ := regular_of_not_degenerate hnd
  have hmpos' : 0 < (momP0 ε k n ω).mu := by linarith
  have hkap := Reduction.Moments.kappa_nonneg hR hg
  have heta0 : 0 ≤ (momP0 ε k n ω).eta := hkap.trans (Reduction.Moments.kappa_le_eta hR hg)
  have hT : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hTk : 0 ≤ (n : ℝ) * (momP0 ε k n ω).kappa := mul_nonneg hT hkap
  have hb := Reduction.Moments.abs_lr_sub_le hR hg hT heta1
    (Real.sqrt ((n : ℝ) * (momP0 ε k n ω).kappa))
  rw [Real.sq_sqrt hTk, sub_self, abs_zero, add_zero] at hb
  have hinv : 1 / (momP0 ε k n ω).mu ≤ 2 / (1 / (k : ℝ)) := by
    rw [div_le_div_iff₀ hmpos' hmpos]; linarith
  simp only [lrLagged]
  rw [abs_of_nonneg hTk, abs_of_nonneg heta0, abs_zero, add_zero]
  calc |-(n : ℝ) * Real.log (1 - (momP0 ε k n ω).lam2) - (n : ℝ) * (momP0 ε k n ω).kappa|
      ≤ (2 + 1 / (momP0 ε k n ω).mu) * ((n : ℝ) * (momP0 ε k n ω).kappa)
          * (momP0 ε k n ω).eta := hb
    _ ≤ (2 + 2 / (1 / (k : ℝ))) * ((n : ℝ) * (momP0 ε k n ω).kappa)
          * (momP0 ε k n ω).eta := by gcongr

/-- The path functional Gfun(path_T) converges in distribution to Gfun of the limit path. -/
theorem G_tendstoInDistribution
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInDistribution (fun n => Gfun ∘ Spath ε σ2 n) atTop (Gfun ∘ Y) (fun _ => P) Q :=
  tendstoInDistribution_continuousOn_comp isOpen_Dpos continuousOn_Gfun measurable_Gfun
    (by filter_upwards [hpos] with ω h; exact h) hD

/-- T·κ_T = O_p(1) (the v3 hypothesis `kappa_bdd`, now a theorem). -/
theorem nkappa_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    BddInProb P (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa) := by
  have hGb : BddInProb P (fun n ω => Gfun (Spath ε σ2 n ω)) :=
    bddInProb_of_tendstoInDistribution (G_tendstoInDistribution hD hpos)
  have h0 : BddInProb P (fun (n : ℕ) ω =>
      (n : ℝ) * (momP0 ε k n ω).kappa - Gfun (Spath ε σ2 n ω)) :=
    bddInProb_of_tendsto (m := 0) (by simpa using nkappa_sub_G_tendsto H hs hk hD hpos)
  exact bddInProb_congr (fun n ω => by ring) (bddInProb_add h0 hGb)

/-- **The statistic is the path functional, up to o_p(1)**: LR_T − Gfun(path_T) →p 0. -/
theorem lr_sub_G_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      lrLagged (momP0 ε k) (fun n => (n : ℝ)) n ω - Gfun (Spath ε σ2 n ω)) atTop 0 := by
  have hnk := nkappa_sub_G_tendsto H hs hk hD hpos
  have heta := eta_lim_p0 H hs hk (antiConc_of_path H hs hk hD hpos)
  have hlr := lr_sub_nkappa_tendsto H hs hk heta (nkappa_bdd H hs hk hD hpos)
    (degenerate_tendsto H hs hk hD hpos)
  exact tendstoInMeasure_congr (fun n ω => by ring) (tendstoInMeasure_add hlr hnk)

end Main

/-- **Main theorem (no asymptotic hypotheses).** Let ε₀, ε₁, … be i.i.d. with mean 0,
variance σ² > 0 and a finite fourth moment, X the random walk they generate, k ≥ 1. Then the
Johansen r ≤ 1 (λ-max) statistic of the lagged pair (X_t, X_{t−k}), with an unrestricted
constant and no lagged differences, converges in distribution to A·B⁻¹·A for any standard
Brownian motion W, where A = (W(1)² − 1)/2 − W(1)∫W ("∫F dW") and B = ∫F², F = W − ∫W.
That limit is (A/√B)², the square of the Dickey–Fuller τ_μ limit, and B > 0 almost surely. -/
theorem lagged_pair_p0_limit_unconditional {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'}
    [IsProbabilityMeasure Q] (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    {W : ℝ≥0 → Ω' → ℝ} (hW : IsBrownianReal W Q) :
    TendstoInDistribution (lrLagged (momP0 ε k) (fun n => (n : ℝ))) atTop (johansenLimit W)
        (fun _ => P) Q ∧
      (∀ ω, johansenLimit W ω = tauLimit W ω ^ 2) ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) := by
  obtain ⟨Y, hY, hD⟩ := donsker_shocks H hs hid hW
  obtain ⟨hGY, hpos⟩ := Gfun_brownian hW hY
  have hGd' : TendstoInDistribution (fun n => Gfun ∘ Spath ε σ2 n) atTop (johansenLimit W)
      (fun _ => P) Q :=
    (G_tendstoInDistribution hD hpos).congr (fun _ => Filter.EventuallyEq.rfl) hGY
  refine ⟨tendstoInDistribution_of_tendstoInMeasure_sub _ _ hGd' ?_
    (fun n => (measurable_lr H k n).aemeasurable), johansenLimit_eq_tauLimit_sq W, B_pos_ae hW⟩
  simpa [Pi.sub_def] using lr_sub_G_tendsto H hs hk hD hpos

/-- The v3 hypothesis `AntiConc` holds for i.i.d. shocks: T/S_xx·d = O_p(1). -/
theorem antiConc_p0 {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P)
    {k : ℕ} (hk : 1 ≤ k) {W : ℝ≥0 → Ω' → ℝ} (hW : IsBrownianReal W Q) : AntiConc P ε k := by
  obtain ⟨Y, hY, hD⟩ := donsker_shocks H hs hid hW
  exact antiConc_of_path H hs hk hD (Gfun_brownian hW hY).2

end Shocks
end LaggedJohansen
