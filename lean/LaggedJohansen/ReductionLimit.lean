/-
Tier 3(B): from the exact reduction to the limit, for the lagged pair.

`Reduction.Moments.abs_lr_sub_le` gives, pathwise,
  |LR_T − τ_T²| ≤ (2 + 1/μ_T)·(T κ_T)·η_T + |T κ_T − τ_T²|      (when η_T ≤ 1/2).
Here we turn this into convergence in probability and then into the limit law, under the
remaining probabilistic facts, stated as the named hypothesis structure `LaggedPairAsymptotics`
(not an axiom):

* `mu_lim`   μ_T →p m > 0   (LLN; the sketch's prediction is m = 1/(k − p)),
* `eta_lim`  η_T →p 0      (the trend direction's raw R² is O_p(1/T)),
* `kappa_bdd` T κ_T = O_p(1),
* `kappa_df` T κ_T − τ_T² →p 0 (T κ_T is the squared Dickey–Fuller t-ratio up to o_p(1);
             `Reduction.Two.kappa_two` shows why: κ only sees the part of s orthogonal to g),
* `regular`  the sample moments are non-degenerate (positive S_dd, S_xx·d, PSD Gram).

Proved here (no `sorry`):
* `tendstoInMeasure_zero_of_bound`: a small "o_p / O_p calculus" lemma;
* `lr_sub_tauSq_tendstoInMeasure`: LR_T − τ_T² →p 0;
* `lagged_pair_r_le_one_limit`: with the Tier 2 hypothesis `DonskerDF`,
  LR_T →d A·B⁻¹·A = (A/√B)², with B > 0 a.s.
-/
import Mathlib
import LaggedJohansen.Reduction
import LaggedJohansen.BrownianLimit

open MeasureTheory Filter ProbabilityTheory Topology
open scoped ENNReal NNReal

namespace LaggedJohansen

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- Bounded in probability (O_p(1)). -/
def BddInProb (P : Measure Ω) (f : ℕ → Ω → ℝ) : Prop :=
  ∀ δ : ℝ≥0∞, 0 < δ → ∃ M : ℝ, ∀ᶠ n in atTop, P {ω | M < |f n ω|} ≤ δ

theorem tendstoInMeasure_zero_iff_abs {f : ℕ → Ω → ℝ} :
    TendstoInMeasure P f atTop 0 ↔
      ∀ ε, 0 < ε → Tendsto (fun n => P {ω | ε ≤ |f n ω|}) atTop (𝓝 0) := by
  rw [tendstoInMeasure_iff_norm]
  simp [Real.norm_eq_abs]

/-- **o_p/O_p calculus**: if, off a set of vanishing probability,
|f| ≤ C·|a|·|b| + |e| with a = O_p(1), b = o_p(1), e = o_p(1), then f = o_p(1). -/
theorem tendstoInMeasure_zero_of_bound {f a b e : ℕ → Ω → ℝ} {bad : ℕ → Set Ω} {C : ℝ}
    (hC : 0 ≤ C) (ha : BddInProb P a) (hb : TendstoInMeasure P b atTop 0)
    (he : TendstoInMeasure P e atTop 0) (hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0))
    (hbound : ∀ n ω, ω ∉ bad n → |f n ω| ≤ C * |a n ω| * |b n ω| + |e n ω|) :
    TendstoInMeasure P f atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hb he ⊢
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  by_cases htop : δ = ⊤
  · exact Eventually.of_forall fun _ => by simp [htop]
  have hδ' : 0 < δ / 4 := ENNReal.div_pos hδ.ne' (by simp)
  obtain ⟨M0, hM⟩ := ha (δ / 4) hδ'
  set M := max M0 1 with hMdef
  have hMpos : 0 < M := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hden : 0 < 2 * (C * M + 1) := by positivity
  set ε1 := ε / (2 * (C * M + 1)) with hε1def
  have hε1 : 0 < ε1 := div_pos hε hden
  have h1 := (ENNReal.tendsto_nhds_zero.1 hbad) (δ / 4) hδ'
  have h2 := (ENNReal.tendsto_nhds_zero.1 (hb ε1 hε1)) (δ / 4) hδ'
  have h3 := (ENNReal.tendsto_nhds_zero.1 (he (ε / 2) (by positivity))) (δ / 4) hδ'
  filter_upwards [hM, h1, h2, h3] with n hMn h1n h2n h3n
  have hsub : {ω | ε ≤ |f n ω|} ⊆
      ((bad n ∪ {ω | M0 < |a n ω|}) ∪ {ω | ε1 ≤ |b n ω|}) ∪ {ω | ε / 2 ≤ |e n ω|} := by
    intro ω hω
    simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
    by_contra hcon
    push_neg at hcon
    obtain ⟨⟨⟨hb0, ha0⟩, hb1⟩, he1⟩ := hcon
    have hbd := hbound n ω hb0
    have haM : |a n ω| ≤ M := le_trans ha0 (le_max_left _ _)
    have hprod : C * |a n ω| * |b n ω| ≤ C * M * ε1 := by
      have := mul_le_mul haM hb1.le (abs_nonneg _) hMpos.le
      calc C * |a n ω| * |b n ω| = C * (|a n ω| * |b n ω|) := by ring
        _ ≤ C * (M * ε1) := mul_le_mul_of_nonneg_left this hC
        _ = C * M * ε1 := by ring
    have hlt : C * M * ε1 < ε / 2 := by
      rw [hε1def, mul_div_assoc', div_lt_iff₀ hden]
      nlinarith [mul_nonneg hC hMpos.le]
    linarith
  calc P {ω | ε ≤ |f n ω|}
      ≤ P (((bad n ∪ {ω | M0 < |a n ω|}) ∪ {ω | ε1 ≤ |b n ω|}) ∪ {ω | ε / 2 ≤ |e n ω|}) :=
        measure_mono hsub
    _ ≤ P (bad n) + P {ω | M0 < |a n ω|} + P {ω | ε1 ≤ |b n ω|} + P {ω | ε / 2 ≤ |e n ω|} := by
        refine (measure_union_le _ _).trans ?_
        gcongr
        refine (measure_union_le _ _).trans ?_
        gcongr
        exact measure_union_le _ _
    _ ≤ δ / 4 + δ / 4 + δ / 4 + δ / 4 := by gcongr
    _ = δ := by
        rw [show δ / 4 + δ / 4 + δ / 4 + δ / 4 = 4 * (δ / 4) by ring]
        exact ENNReal.mul_div_cancel (by norm_num) (by norm_num)

/-- If X_n →p m then P(X_n < m − r) → 0 for r > 0. -/
theorem measure_lt_sub_tendsto {X : ℕ → Ω → ℝ} {m r : ℝ} (hr : 0 < r)
    (h : TendstoInMeasure P X atTop (fun _ => m)) :
    Tendsto (fun n => P {ω | X n ω < m - r}) atTop (𝓝 0) := by
  rw [tendstoInMeasure_iff_norm] at h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (h r hr)
    (fun _ => zero_le) (fun n => measure_mono fun ω hω => ?_)
  simp only [Set.mem_ofPred_eq, Real.norm_eq_abs] at hω ⊢
  rw [abs_sub_comm, abs_of_pos (by linarith)]
  linarith

/-- If X_n →p 0 then P(r < X_n) → 0 for r > 0. -/
theorem measure_gt_tendsto {X : ℕ → Ω → ℝ} {r : ℝ} (hr : 0 < r)
    (h : TendstoInMeasure P X atTop 0) :
    Tendsto (fun n => P {ω | r < X n ω}) atTop (𝓝 0) := by
  rw [tendstoInMeasure_zero_iff_abs] at h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (h r hr)
    (fun _ => zero_le) (fun n => measure_mono fun ω hω => ?_)
  simp only [Set.mem_ofPred_eq] at hω ⊢
  exact hω.le.trans (le_abs_self _)

/-- **Named hypothesis (not proved, not an axiom)**: the probabilistic facts the direct proof
sketch derives from the LLN and the functional CLT for the lagged pair.
`mom n ω` are the rotated Johansen moments at sample size `n`, `T n` the scaling (sample size),
`tauT` the Dickey–Fuller t-ratio on the same path, `m` the limit of μ (= 1/(k − p)). -/
structure LaggedPairAsymptotics (P : Measure Ω) (mom : ℕ → Ω → Reduction.Moments)
    (T : ℕ → ℝ) (tauT : ℕ → Ω → ℝ) (m : ℝ) : Prop where
  regular : ∀ n ω, (mom n ω).Regular
  T_nonneg : ∀ n, 0 ≤ T n
  m_pos : 0 < m
  mu_lim : TendstoInMeasure P (fun n ω => (mom n ω).mu) atTop (fun _ => m)
  eta_lim : TendstoInMeasure P (fun n ω => (mom n ω).eta) atTop 0
  kappa_bdd : BddInProb P (fun n ω => T n * (mom n ω).kappa)
  kappa_df : TendstoInMeasure P (fun n ω => T n * (mom n ω).kappa - tauT n ω ^ 2) atTop 0

/-- The Johansen λ-max statistic for r ≤ 1: LR = −T log(1 − λ₂). -/
noncomputable def lrLagged (mom : ℕ → Ω → Reduction.Moments) (T : ℕ → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  -T n * Real.log (1 - (mom n ω).lam2)

/-- **LR_T − τ_T² →p 0** for the lagged pair, given `LaggedPairAsymptotics`. -/
theorem lr_sub_tauSq_tendstoInMeasure {mom : ℕ → Ω → Reduction.Moments} {T : ℕ → ℝ}
    {tauT : ℕ → Ω → ℝ} {m : ℝ} (H : LaggedPairAsymptotics P mom T tauT m) :
    TendstoInMeasure P (fun n ω => lrLagged mom T n ω - tauT n ω ^ 2) atTop 0 := by
  set bad : ℕ → Set Ω := fun n => {ω | (mom n ω).mu < m - m / 2} ∪ {ω | 1 / 2 < (mom n ω).eta}
  have hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0) := by
    have hA := measure_lt_sub_tendsto (half_pos H.m_pos) H.mu_lim
    have hB := measure_gt_tendsto (by norm_num : (0 : ℝ) < 1 / 2) H.eta_lim
    have hAB := hA.add hB
    rw [add_zero] at hAB
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hAB
      (fun _ => zero_le) (fun n => measure_union_le _ _)
  refine tendstoInMeasure_zero_of_bound (C := 2 + 2 / m) (by have := H.m_pos; positivity)
    H.kappa_bdd H.eta_lim H.kappa_df hbad ?_
  intro n ω hω
  simp only [bad, Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hω
  obtain ⟨hmu, heta⟩ := hω
  have hR := H.regular n ω
  have hmpos : 0 < (mom n ω).mu := by linarith [H.m_pos]
  have hg : 0 < (mom n ω).Ngg := by
    have := hR.Sdd_pos
    have h' : (mom n ω).Ngg = (mom n ω).mu * (mom n ω).Sdd := by
      unfold Reduction.Moments.mu; field_simp
    rw [h']; exact mul_pos hmpos this
  have hk := Reduction.Moments.kappa_nonneg hR hg
  have heta0 : 0 ≤ (mom n ω).eta := hk.trans (Reduction.Moments.kappa_le_eta hR hg)
  have hb := Reduction.Moments.abs_lr_sub_le hR hg (H.T_nonneg n) heta (tauT n ω)
  have hTk : 0 ≤ T n * (mom n ω).kappa := mul_nonneg (H.T_nonneg n) hk
  have hinv : 1 / (mom n ω).mu ≤ 2 / m := by
    rw [div_le_div_iff₀ hmpos H.m_pos]; linarith
  unfold lrLagged
  rw [abs_of_nonneg hTk, abs_of_nonneg heta0]
  calc |-T n * Real.log (1 - (mom n ω).lam2) - tauT n ω ^ 2|
      ≤ (2 + 1 / (mom n ω).mu) * (T n * (mom n ω).kappa) * (mom n ω).eta
          + |T n * (mom n ω).kappa - tauT n ω ^ 2| := hb
    _ ≤ (2 + 2 / m) * (T n * (mom n ω).kappa) * (mom n ω).eta
          + |T n * (mom n ω).kappa - tauT n ω ^ 2| := by gcongr

/-- **Main theorem for the lagged pair.**  Under the named hypotheses `LaggedPairAsymptotics`
(LLN-type facts for the rotated moments) and `DonskerDF` (functional CLT for the Dickey–Fuller
t-ratio), the Johansen r ≤ 1 statistic of the lagged-series test converges in distribution to
the Johansen one-trend limit A·B⁻¹·A, which is the square of the Dickey–Fuller τ_μ limit,
with B > 0 almost surely. -/
theorem lagged_pair_r_le_one_limit {Ω' : Type*} [MeasurableSpace Ω']
    [IsProbabilityMeasure P] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    {mom : ℕ → Ω → Reduction.Moments} {T : ℕ → ℝ} {tauT : ℕ → Ω → ℝ} {m : ℝ}
    {W : ℝ≥0 → Ω' → ℝ}
    (H : LaggedPairAsymptotics P mom T tauT m) (hD : DonskerDF P Q tauT W)
    (hLR : ∀ n, AEMeasurable (lrLagged mom T n) P) :
    TendstoInDistribution (lrLagged mom T) atTop (johansenLimit W) (fun _ => P) Q ∧
      (∀ ω, johansenLimit W ω = tauLimit W ω ^ 2) ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) :=
  johansen_r_le_one_limit hD (lr_sub_tauSq_tendstoInMeasure H) hLR

end LaggedJohansen
