/-
Tier 5 (tools): a small o_p / O_p calculus and the weak-convergence facts needed to pass from
Donsker's theorem to the lagged-series statistic.

Proved here (no `sorry`):
* `tendstoInMeasure_comp_perturb`: continuous mapping for an o_p(1)-perturbation of an O_p(1)
  vector: F(V') − F(V) →p 0 when V = O_p(1), V' − V →p 0 and F is continuous;
* `AntiConcSeq` (no mass piling up at or below 0), `inv_approx`, `ratio_approx`,
  `antiConc_of_approx`: quotients are stable under o_p(1)-perturbations when the denominator is
  anti-concentrated;
* `eventually_measure_closed_le`: the closed-set half of the Portmanteau theorem in "eventually"
  form; consequences `bddInProb_of_tendstoInDistribution` (convergence in distribution gives
  O_p(1)) and `antiConc_of_tendstoInDistribution` (an a.s. positive limit gives
  anti-concentration);
* `tendstoInDistribution_continuousOn_comp`: the continuous mapping theorem for a map that is
  continuous only on an open set carrying the limit law.
-/
import Mathlib
import LaggedJohansen.ShockBounds

open MeasureTheory Filter ProbabilityTheory Topology Finset
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-! ## Union bounds and domination -/

/-- Union bound, eventually. -/
theorem eventually_measure_le_of_subset_union {A B C : ℕ → Set Ω} {δ : ℝ≥0∞} (hδ : 0 < δ)
    (hsub : ∀ᶠ n in atTop, A n ⊆ B n ∪ C n) (hB : ∀ᶠ n in atTop, P (B n) ≤ δ / 2)
    (hC : Tendsto (fun n => P (C n)) atTop (𝓝 0)) : ∀ᶠ n in atTop, P (A n) ≤ δ := by
  have hC' := (ENNReal.tendsto_nhds_zero.1 hC) (δ / 2) (ENNReal.half_pos hδ.ne')
  filter_upwards [hsub, hB, hC'] with n h1 h2 h3
  calc P (A n) ≤ P (B n ∪ C n) := measure_mono h1
    _ ≤ P (B n) + P (C n) := measure_union_le _ _
    _ ≤ δ / 2 + δ / 2 := add_le_add h2 h3
    _ = δ := ENNReal.add_halves δ

/-- Domination: |f| ≤ g eventually and g →p 0 give f →p 0. -/
theorem tendstoInMeasure_of_abs_le {f g : ℕ → Ω → ℝ} (h : ∀ᶠ n in atTop, ∀ ω, |f n ω| ≤ g n ω)
    (hg : TendstoInMeasure P g atTop 0) : TendstoInMeasure P f atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hg ⊢
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  filter_upwards [h, (ENNReal.tendsto_nhds_zero.1 (hg e he)) δ hδ] with n hn hδn
  refine (measure_mono fun ω hω => ?_).trans hδn
  simp only [Set.mem_ofPred_eq] at hω ⊢
  exact hω.trans ((hn ω).trans (le_abs_self _))

/-- A deterministic null sequence times an O_p(1) sequence is o_p(1). -/
theorem tendsto_mul_of_bdd {c : ℕ → ℝ} (hc : Tendsto c atTop (𝓝 0)) {f : ℕ → Ω → ℝ}
    (hf : BddInProb P f) : TendstoInMeasure P (fun n ω => c n * f n ω) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨M, hM⟩ := hf δ hδ
  have hM1 : 0 < max M 0 + 1 := by positivity
  have hc0 : Tendsto (fun n => |c n|) atTop (𝓝 0) := by simpa using hc.abs
  have hc' : ∀ᶠ n in atTop, |c n| < e / (max M 0 + 1) :=
    (tendsto_order.1 hc0).2 _ (by positivity)
  filter_upwards [hM, hc'] with n hn hcn
  refine (measure_mono fun ω hω => ?_).trans hn
  simp only [Set.mem_ofPred_eq] at hω ⊢
  by_contra hcon
  push Not at hcon
  have h1 : |f n ω| ≤ max M 0 + 1 := by linarith [le_max_left M 0]
  have h2 : |c n * f n ω| ≤ |c n| * (max M 0 + 1) := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
  have h3 : |c n| * (max M 0 + 1) < e := by rwa [lt_div_iff₀ hM1] at hcn
  linarith

theorem bddInProb_abs {f : ℕ → Ω → ℝ} (hf : BddInProb P f) :
    BddInProb P (fun n ω => |f n ω|) := by
  intro δ hδ
  obtain ⟨M, hM⟩ := hf δ hδ
  exact ⟨M, hM.mono fun n hn => by simpa using hn⟩

theorem tendstoInMeasure_abs {f : ℕ → Ω → ℝ} (hf : TendstoInMeasure P f atTop 0) :
    TendstoInMeasure P (fun n ω => |f n ω|) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hf ⊢
  simpa using hf

theorem bddInProb_congr' {f g : ℕ → Ω → ℝ} (h : ∀ᶠ n in atTop, ∀ ω, f n ω = g n ω)
    (hf : BddInProb P f) : BddInProb P g := by
  intro δ hδ
  obtain ⟨M, hM⟩ := hf δ hδ
  refine ⟨M, (hM.and h).mono fun n hn => ?_⟩
  have : {ω | M < |g n ω|} = {ω | M < |f n ω|} := by
    ext ω; simp only [Set.mem_ofPred_eq, hn.2 ω]
  rw [this]; exact hn.1

theorem bddInProb_const_mul {f : ℕ → Ω → ℝ} (c : ℝ) (hf : BddInProb P f) :
    BddInProb P (fun n ω => c * f n ω) :=
  bddInProb_mul (bddInProb_const c) hf

/-- If f_n vanishes off sets of vanishing probability, then f →p 0. -/
theorem tendstoInMeasure_zero_of_eq_off {f : ℕ → Ω → ℝ} {bad : ℕ → Set Ω}
    (hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0)) (h : ∀ n ω, ω ∉ bad n → f n ω = 0) :
    TendstoInMeasure P f atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hbad (fun _ => zero_le)
    fun n => measure_mono fun ω hω => ?_
  simp only [Set.mem_ofPred_eq] at hω
  by_contra hcon
  rw [h n ω hcon, abs_zero] at hω
  linarith

/-! ## Continuous mapping for o_p-perturbations of an O_p(1) vector -/

/-- **Continuous mapping for perturbations.** If every coordinate of `V` is O_p(1), every
coordinate of `V' − V` is o_p(1) and `F` is continuous, then `F(V') − F(V) →p 0`. -/
theorem tendstoInMeasure_comp_perturb {d : ℕ} (V V' : Fin d → ℕ → Ω → ℝ)
    (hV : ∀ i, BddInProb P (V i))
    (hVV' : ∀ i, TendstoInMeasure P (fun n ω => V' i n ω - V i n ω) atTop 0)
    (F : (Fin d → ℝ) → ℝ) (hF : Continuous F) :
    TendstoInMeasure P (fun n ω => F (fun i => V' i n ω) - F (fun i => V i n ω)) atTop 0 := by
  have hA : BddInProb P (fun n ω => ∑ i, |V i n ω|) :=
    bddInProb_sum Finset.univ fun i _ => bddInProb_abs (hV i)
  have hB : TendstoInMeasure P (fun n ω => ∑ i, |V' i n ω - V i n ω|) atTop 0 :=
    tendstoInMeasure_sum Finset.univ fun i _ => tendstoInMeasure_abs (hVV' i)
  rw [tendstoInMeasure_zero_iff_abs] at hB ⊢
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨M0, hM⟩ := hA (δ / 2) (ENNReal.half_pos hδ.ne')
  set M := max M0 0 with hMdef
  have hM0 : 0 ≤ M := le_max_right _ _
  have hK : IsCompact (Metric.closedBall (0 : Fin d → ℝ) (M + 1)) := isCompact_closedBall _ _
  have huc := hK.uniformContinuousOn_of_continuous hF.continuousOn
  rw [Metric.uniformContinuousOn_iff] at huc
  obtain ⟨ρ0, hρ0, hρ⟩ := huc e he
  set ρ := min ρ0 1 with hρdef
  have hρpos : 0 < ρ := lt_min hρ0 one_pos
  refine eventually_measure_le_of_subset_union hδ (Eventually.of_forall fun n ω hω => ?_) hM
    (hB ρ hρpos)
  simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
  by_contra hcon
  push Not at hcon
  obtain ⟨hA1, hB1⟩ := hcon
  have hsumA : ∀ i, |V i n ω| ≤ M := fun i =>
    calc |V i n ω| ≤ ∑ j, |V j n ω| :=
          Finset.single_le_sum (f := fun j => |V j n ω|) (fun j _ => abs_nonneg _)
            (Finset.mem_univ i)
      _ ≤ abs (∑ j, |V j n ω|) := le_abs_self _
      _ ≤ M0 := hA1
      _ ≤ M := le_max_left _ _
  have hsumB : ∀ i, |V' i n ω - V i n ω| < ρ := fun i =>
    calc |V' i n ω - V i n ω| ≤ ∑ j, |V' j n ω - V j n ω| :=
          Finset.single_le_sum (f := fun j => |V' j n ω - V j n ω|) (fun j _ => abs_nonneg _)
            (Finset.mem_univ i)
      _ ≤ abs (∑ j, |V' j n ω - V j n ω|) := le_abs_self _
      _ < ρ := hB1
  have hx : (fun i => V i n ω) ∈ Metric.closedBall (0 : Fin d → ℝ) (M + 1) := by
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (by linarith)]
    intro i
    rw [Real.norm_eq_abs]
    linarith [hsumA i]
  have hy : (fun i => V' i n ω) ∈ Metric.closedBall (0 : Fin d → ℝ) (M + 1) := by
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (by linarith)]
    intro i
    rw [Real.norm_eq_abs]
    have h1 : |V' i n ω| ≤ |V i n ω| + |V' i n ω - V i n ω| := by
      have := abs_add_le (V i n ω) (V' i n ω - V i n ω)
      simpa using this
    linarith [hsumA i, hsumB i, min_le_right ρ0 1]
  have hd : dist (fun i => V' i n ω) (fun i => V i n ω) < ρ0 := by
    rw [dist_pi_lt_iff hρ0]
    intro i
    rw [Real.dist_eq]
    exact (hsumB i).trans_le (min_le_left _ _)
  have := hρ _ hy _ hx hd
  rw [Real.dist_eq] at this
  linarith

/-- o_p(1) · O_p(1) = o_p(1). -/
theorem tendstoInMeasure_mul_bdd {a b : ℕ → Ω → ℝ} (ha : TendstoInMeasure P a atTop 0)
    (hb : BddInProb P b) : TendstoInMeasure P (fun n ω => a n ω * b n ω) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at ha ⊢
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨M0, hM⟩ := hb (δ / 2) (ENNReal.half_pos hδ.ne')
  have hM1 : 0 < max M0 0 + 1 := by positivity
  refine eventually_measure_le_of_subset_union hδ (Eventually.of_forall fun n ω hω => ?_) hM
    (ha (e / (max M0 0 + 1)) (by positivity))
  simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
  by_contra hcon
  push Not at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hb1 : |b n ω| ≤ max M0 0 + 1 := by linarith [le_max_left M0 0]
  have h3 : |a n ω| * (max M0 0 + 1) < e := by rwa [lt_div_iff₀ hM1] at h2
  have h4 : |a n ω * b n ω| ≤ |a n ω| * (max M0 0 + 1) := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hb1 (abs_nonneg _)
  linarith

/-! ## Anti-concentration and quotients -/

/-- Anti-concentration at zero: the sequence does not pile up near (or below) 0. -/
def AntiConcSeq (P : Measure Ω) (D : ℕ → Ω → ℝ) : Prop :=
  ∀ δ : ℝ≥0∞, 0 < δ → ∃ r : ℝ, 0 < r ∧ ∀ᶠ n in atTop, P {ω | D n ω ≤ r} ≤ δ

theorem bddInProb_inv_of_antiConc {D : ℕ → Ω → ℝ} (h : AntiConcSeq P D) :
    BddInProb P (fun n ω => (D n ω)⁻¹) := by
  intro δ hδ
  obtain ⟨r, hr, hev⟩ := h δ hδ
  refine ⟨r⁻¹, hev.mono fun n hn => (measure_mono fun ω hω => ?_).trans hn⟩
  simp only [Set.mem_ofPred_eq] at hω ⊢
  by_contra hcon
  push Not at hcon
  have hpos : 0 < D n ω := hr.trans hcon
  rw [abs_of_pos (inv_pos.2 hpos)] at hω
  have : (D n ω)⁻¹ < r⁻¹ := by
    rw [inv_lt_inv₀ hpos hr]; exact hcon
  linarith

theorem measure_nonpos_tendsto_of_antiConc {D : ℕ → Ω → ℝ} (h : AntiConcSeq P D) :
    Tendsto (fun n => P {ω | D n ω ≤ 0}) atTop (𝓝 0) := by
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨r, hr, hev⟩ := h δ hδ
  refine hev.mono fun n hn => (measure_mono fun ω hω => ?_).trans hn
  simp only [Set.mem_ofPred_eq] at hω ⊢
  linarith

theorem antiConc_of_approx {D D' : ℕ → Ω → ℝ} (h : AntiConcSeq P D)
    (hDD : TendstoInMeasure P (fun n ω => D' n ω - D n ω) atTop 0) : AntiConcSeq P D' := by
  intro δ hδ
  obtain ⟨r, hr, hev⟩ := h (δ / 2) (ENNReal.half_pos hδ.ne')
  rw [tendstoInMeasure_zero_iff_abs] at hDD
  refine ⟨r / 2, half_pos hr, eventually_measure_le_of_subset_union hδ
    (Eventually.of_forall fun n ω hω => ?_) hev (hDD (r / 2) (half_pos hr))⟩
  simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
  by_contra hcon
  push Not at hcon
  obtain ⟨h1, h2⟩ := hcon
  have := (abs_lt.1 h2).1
  linarith

theorem inv_approx {D D' : ℕ → Ω → ℝ} (h : AntiConcSeq P D)
    (hDD : TendstoInMeasure P (fun n ω => D' n ω - D n ω) atTop 0) :
    TendstoInMeasure P (fun n ω => (D' n ω)⁻¹ - (D n ω)⁻¹) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hDD ⊢
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨r, hr, hev⟩ := h (δ / 2) (ENNReal.half_pos hδ.ne')
  set ρ := min (r / 2) (e * r ^ 2 / 4) with hρ
  have hρpos : 0 < ρ := lt_min (half_pos hr) (by positivity)
  refine eventually_measure_le_of_subset_union hδ (Eventually.of_forall fun n ω hω => ?_) hev
    (hDD ρ hρpos)
  simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
  by_contra hcon
  push Not at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hD : 0 < D n ω := hr.trans h1
  have h2' := abs_lt.1 h2
  have hρ1 : ρ ≤ r / 2 := min_le_left _ _
  have hρ2 : ρ ≤ e * r ^ 2 / 4 := min_le_right _ _
  have hD' : r / 2 < D' n ω := by linarith [h2'.1]
  have hD'pos : 0 < D' n ω := by linarith
  have key : (D' n ω)⁻¹ - (D n ω)⁻¹ = (D n ω - D' n ω) / (D' n ω * D n ω) := by
    field_simp
  rw [key, abs_div, abs_of_pos (mul_pos hD'pos hD)] at hω
  have hprod : r ^ 2 / 2 < D' n ω * D n ω := by
    nlinarith [mul_pos (sub_pos.2 hD') (sub_pos.2 h1), mul_pos hr (sub_pos.2 hD'),
      mul_pos hr (sub_pos.2 h1)]
  have habs : |D n ω - D' n ω| < ρ := by rw [abs_sub_comm]; exact h2
  have : |D n ω - D' n ω| / (D' n ω * D n ω) < e := by
    rw [div_lt_iff₀ (mul_pos hD'pos hD)]
    nlinarith [mul_pos he (sub_pos.2 hprod), sq_nonneg r]
  linarith

/-- **Quotients are stable**: N'/D' − N/D →p 0 when N' − N →p 0, D' − D →p 0, N = O_p(1)
and D is anti-concentrated. -/
theorem ratio_approx {N N' D D' : ℕ → Ω → ℝ}
    (hN : TendstoInMeasure P (fun n ω => N' n ω - N n ω) atTop 0)
    (hD : TendstoInMeasure P (fun n ω => D' n ω - D n ω) atTop 0)
    (hNb : BddInProb P N) (hAC : AntiConcSeq P D) :
    TendstoInMeasure P (fun n ω => N' n ω / D' n ω - N n ω / D n ω) atTop 0 := by
  have h := tendstoInMeasure_comp_perturb (P := P) ![N, fun n ω => (D n ω)⁻¹]
    ![N', fun n ω => (D' n ω)⁻¹]
    (Fin.forall_fin_two.2 ⟨hNb, bddInProb_inv_of_antiConc hAC⟩)
    (Fin.forall_fin_two.2 ⟨hN, inv_approx hAC hD⟩)
    (fun v => v 0 * v 1) (by fun_prop)
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  simp [div_eq_mul_inv]

/-! ## Weak convergence: Portmanteau consequences -/

section Weak

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'}
  [IsProbabilityMeasure Q]

/-- The closed-set half of the Portmanteau theorem, in "eventually" form, along a decreasing
family of closed sets whose intersection is null for the limit law. -/
theorem eventually_measure_closed_le {E : Type*} [TopologicalSpace E] [MeasurableSpace E]
    [OpensMeasurableSpace E] [HasOuterApproxClosed E]
    {X : ℕ → Ω → E} {Z : Ω' → E} (h : TendstoInDistribution X atTop Z (fun _ => P) Q)
    (F : ℕ → Set E) (hF : ∀ m, IsClosed (F m)) (hanti : Antitone F)
    (hnull : (Q.map Z) (⋂ m, F m) = 0) {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ m, ∀ᶠ n in atTop, P {ω | X n ω ∈ F m} ≤ δ := by
  by_cases htop : δ = ⊤
  · exact ⟨0, Eventually.of_forall fun _ => by simp [htop]⟩
  have hlim : Tendsto ((Q.map Z) ∘ F) atTop (𝓝 ((Q.map Z) (⋂ m, F m))) :=
    tendsto_measure_iInter_atTop (fun m => (hF m).measurableSet.nullMeasurableSet) hanti
      ⟨0, measure_ne_top _ _⟩
  rw [hnull] at hlim
  obtain ⟨m, hm⟩ :=
    ((ENNReal.tendsto_nhds_zero.1 hlim) (δ / 2) (ENNReal.half_pos hδ.ne')).exists
  refine ⟨m, ?_⟩
  have hls := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto h.tendsto (hF m)
  simp only [ProbabilityMeasure.coe_mk] at hls
  have hlt : limsup (fun n => (P.map (X n)) (F m)) atTop < δ :=
    (hls.trans hm).trans_lt (ENNReal.half_lt_self hδ.ne' htop)
  filter_upwards [eventually_lt_of_limsup_lt hlt] with n hn
  have := Measure.map_apply_of_aemeasurable (h.forall_aemeasurable n) (hF m).measurableSet
  rw [this] at hn
  exact hn.le

/-- Convergence in distribution of real random variables gives boundedness in probability. -/
theorem bddInProb_of_tendstoInDistribution {X : ℕ → Ω → ℝ} {Z : Ω' → ℝ}
    (h : TendstoInDistribution X atTop Z (fun _ => P) Q) : BddInProb P X := by
  intro δ hδ
  obtain ⟨m, hm⟩ := eventually_measure_closed_le h (fun m : ℕ => {x : ℝ | (m : ℝ) ≤ |x|})
    (fun m => isClosed_le continuous_const continuous_abs)
    (fun a b hab x hx => by
      simp only [Set.mem_ofPred_eq] at hx ⊢
      exact (Nat.cast_le.2 hab).trans hx)
    (by
      have : (⋂ m : ℕ, {x : ℝ | (m : ℝ) ≤ |x|}) = ∅ := by
        ext x
        simp only [Set.mem_iInter, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false,
          not_forall, not_le]
        exact exists_nat_gt |x|
      rw [this]; exact measure_empty) hδ
  refine ⟨m, hm.mono fun n hn => (measure_mono fun ω hω => ?_).trans hn⟩
  simp only [Set.mem_ofPred_eq] at hω ⊢
  exact hω.le

/-- If D_n converges in distribution to an almost surely positive limit, then D_n is
anti-concentrated at zero. -/
theorem antiConc_of_tendstoInDistribution {D : ℕ → Ω → ℝ} {Z : Ω' → ℝ}
    (h : TendstoInDistribution D atTop Z (fun _ => P) Q) (hpos : ∀ᵐ ω ∂Q, 0 < Z ω) :
    AntiConcSeq P D := by
  intro δ hδ
  obtain ⟨m, hm⟩ := eventually_measure_closed_le h (fun m : ℕ => Set.Iic (((m : ℝ) + 1)⁻¹))
    (fun m => isClosed_Iic)
    (fun a b hab => Set.Iic_subset_Iic.2
      (inv_anti₀ (by positivity) (by exact_mod_cast Nat.succ_le_succ hab)))
    (by
      have hI : (⋂ m : ℕ, Set.Iic (((m : ℝ) + 1)⁻¹)) = Set.Iic 0 := by
        ext x
        simp only [Set.mem_iInter, Set.mem_Iic]
        constructor
        · intro hx
          by_contra hcon
          push Not at hcon
          obtain ⟨m, hm⟩ := exists_nat_one_div_lt hcon
          have := hx m
          rw [one_div] at hm
          linarith
        · intro hx m
          exact hx.trans (by positivity)
      rw [hI, Measure.map_apply_of_aemeasurable h.aemeasurable_limit measurableSet_Iic]
      refine measure_mono_null (fun ω hω => ?_) (ae_iff.1 hpos)
      simp only [Set.mem_preimage, Set.mem_Iic] at hω
      simp only [Set.mem_ofPred_eq, not_lt]
      exact hω) hδ
  refine ⟨((m : ℝ) + 1)⁻¹, by positivity, hm.mono fun n hn => ?_⟩
  simpa using hn

/-- **Continuous mapping on an open set.** If X_n →d Z, the limit Z lies almost surely in an
open set U, and g is measurable and continuous on U, then g(X_n) →d g(Z). -/
theorem tendstoInDistribution_continuousOn_comp {E : Type*} [TopologicalSpace E]
    [MeasurableSpace E] [OpensMeasurableSpace E] [HasOuterApproxClosed E]
    {X : ℕ → Ω → E} {Z : Ω' → E} {g : E → ℝ} {U : Set E} (hU : IsOpen U)
    (hg : ContinuousOn g U) (hgm : Measurable g) (hZU : ∀ᵐ ω ∂Q, Z ω ∈ U)
    (h : TendstoInDistribution X atTop Z (fun _ => P) Q) :
    TendstoInDistribution (fun n => g ∘ X n) atTop (g ∘ Z) (fun _ => P) Q where
  forall_aemeasurable n := hgm.comp_aemeasurable (h.forall_aemeasurable n)
  aemeasurable_limit := hgm.comp_aemeasurable h.aemeasurable_limit
  tendsto := by
    refine tendsto_of_forall_isOpen_le_liminf' fun G hG => ?_
    simp only [ProbabilityMeasure.coe_mk]
    have hop : IsOpen (U ∩ g ⁻¹' G) := hg.isOpen_inter_preimage hU hG
    have h1 := ProbabilityMeasure.le_liminf_measure_open_of_tendsto h.tendsto hop
    simp only [ProbabilityMeasure.coe_mk] at h1
    calc (Q.map (g ∘ Z)) G = Q ((g ∘ Z) ⁻¹' G) :=
          Measure.map_apply_of_aemeasurable (hgm.comp_aemeasurable h.aemeasurable_limit)
            hG.measurableSet
      _ = Q (Z ⁻¹' (U ∩ g ⁻¹' G)) := by
          refine measure_congr (eventuallyEq_set.2 ?_)
          filter_upwards [hZU] with ω hω
          simp only [Set.mem_preimage, Set.mem_inter_iff, Function.comp_apply]
          exact ⟨fun h => ⟨hω, h⟩, fun h => h.2⟩
      _ = (Q.map Z) (U ∩ g ⁻¹' G) :=
          (Measure.map_apply_of_aemeasurable h.aemeasurable_limit hop.measurableSet).symm
      _ ≤ liminf (fun n => (P.map (X n)) (U ∩ g ⁻¹' G)) atTop := h1
      _ ≤ liminf (fun n => (P.map (g ∘ X n)) G) atTop := by
          refine liminf_le_liminf (Eventually.of_forall fun n => ?_)
          rw [Measure.map_apply_of_aemeasurable (h.forall_aemeasurable n) hop.measurableSet,
            Measure.map_apply_of_aemeasurable
              (hgm.comp_aemeasurable (h.forall_aemeasurable n)) hG.measurableSet]
          exact measure_mono fun ω hω => hω.2

end Weak

end Shocks
end LaggedJohansen
