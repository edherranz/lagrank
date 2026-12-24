/-
Tier 8: break dates. Finite-sample statements for unit-root tests with a break in level or slope.

Convention: a break "at date b" means the level shift is DU t = 1{t ≥ b}, the slope change is
DT t = (t - b + 1)⁺ and the impulse is DI t = 1{t = b}.

* `lr_sup_eq`, `lr_argmax_iff`: over any finite set of candidate dates, the largest rank statistic
  is T log(1 + (largest t²)/df), and both are largest at the same dates.
* `resid_diff_break`, `resid_lag_break`: a residual maker that annihilates DU, DT and DI at date b
  gives the same regression data for x and for x + δ DU + γ DT, for every δ and γ. The fixed-date
  statistic therefore does not depend on the size of a break at that date.
* `all_dates_level`: rejecting only when every candidate date rejects has level α, whatever the
  true date.
* `date_set_level`: the same over a random set of dates that contains the true date with
  probability at least 1 - η has level α + η.
* `lm_series_break_invariant`: the detrended series behind the Lee-Strazicich statistic (partial
  sums of the residual differences) does not depend on the size of a break at the fitted date.
* `rank_pvalue_level`: the p-value "share of the N paths, the observed one included, whose
  statistic is at least as large" is at most k/N with probability at most k/N, when the paths are
  exchangeable. This is the step behind every sign-flip test in the package.
-/
import LaggedJohansen.Regression

open Finset MeasureTheory

namespace LaggedJohansen
namespace Breakpoints

/-! ## The largest statistic over the candidate dates -/

section Sup

variable {ι Λ : Type*} {s : Λ → Finset ι} {x y : Λ → ι → ℝ} {df T : ℝ}

/-- LR is ordered across dates exactly as t² is. -/
theorem lr_le_iff (hx : ∀ l, 0 < Sxx (s l) (x l)) (hy : ∀ l, 0 < Syy (s l) (y l))
    (hr : ∀ l, rsq (s l) (x l) (y l) < 1) (hdf : 0 < df) (hT : 0 < T) (l l' : Λ) :
    lrStat (s l) (x l) (y l) T ≤ lrStat (s l') (x l') (y l') T ↔
      tStat (s l) (x l) (y l) df ^ 2 ≤ tStat (s l') (x l') (y l') df ^ 2 := by
  rw [lrStat_eq_log_tStat (hx l) (hy l) (hr l) hdf,
    lrStat_eq_log_tStat (hx l') (hy l') (hr l') hdf, mul_le_mul_iff_right₀ hT,
    Real.log_le_log_iff (by positivity) (by positivity), add_le_add_iff_left,
    div_le_div_iff_of_pos_right hdf]

/-- The rank statistic and t² are largest at the same dates. -/
theorem lr_argmax_iff (hx : ∀ l, 0 < Sxx (s l) (x l)) (hy : ∀ l, 0 < Syy (s l) (y l))
    (hr : ∀ l, rsq (s l) (x l) (y l) < 1) (hdf : 0 < df) (hT : 0 < T) (D : Finset Λ) (l : Λ) :
    (∀ l' ∈ D, lrStat (s l') (x l') (y l') T ≤ lrStat (s l) (x l) (y l) T) ↔
      ∀ l' ∈ D, tStat (s l') (x l') (y l') df ^ 2 ≤ tStat (s l) (x l) (y l) df ^ 2 :=
  forall₂_congr fun l' _ => lr_le_iff hx hy hr hdf hT l' l

/-- **Rank form of the search over break dates**: max LR = T log(1 + (max t²)/df). -/
theorem lr_sup_eq (hx : ∀ l, 0 < Sxx (s l) (x l)) (hy : ∀ l, 0 < Syy (s l) (y l))
    (hr : ∀ l, rsq (s l) (x l) (y l) < 1) (hdf : 0 < df) (hT : 0 < T)
    (D : Finset Λ) (hD : D.Nonempty) :
    D.sup' hD (fun l => lrStat (s l) (x l) (y l) T)
      = T * Real.log (1 + D.sup' hD (fun l => tStat (s l) (x l) (y l) df ^ 2) / df) := by
  obtain ⟨m, hm, hmax⟩ := D.exists_mem_eq_sup' hD (fun l => tStat (s l) (x l) (y l) df ^ 2)
  rw [hmax, ← lrStat_eq_log_tStat (hx m) (hy m) (hr m) hdf]
  refine le_antisymm (Finset.sup'_le _ _ fun l hl => ?_)
    (Finset.le_sup' (fun l => lrStat (s l) (x l) (y l) T) hm)
  rw [lr_le_iff hx hy hr hdf hT, ← hmax]
  exact Finset.le_sup' (fun l => tStat (s l) (x l) (y l) df ^ 2) hl

end Sup

/-! ## Invariance to the size of a break at the date that is fitted -/

/-- Level shift from date b on. -/
def DU (b t : ℕ) : ℝ := if b ≤ t then 1 else 0
/-- Slope change from date b on: (t - b + 1)⁺. -/
def DT (b t : ℕ) : ℝ := if b ≤ t then (t : ℝ) - b + 1 else 0
/-- Impulse at date b. -/
def DI (b t : ℕ) : ℝ := if t = b then 1 else 0

theorem DU_lag (b t : ℕ) : DU b t = DU b (t + 1) - DI b (t + 1) := by
  unfold DU DI
  split_ifs <;> first | omega | norm_num

theorem DT_lag (b t : ℕ) : DT b t = DT b (t + 1) - DU b (t + 1) := by
  unfold DT DU
  split_ifs with h1 h2 h2
  · push_cast; ring
  · omega
  · have : b = t + 1 := by omega
    subst this; push_cast; ring
  · ring

/-- The series with a break of size (δ, γ) at date b added. -/
def withBreak (x : ℕ → ℝ) (b : ℕ) (δ γ : ℝ) (t : ℕ) : ℝ := x t + δ * DU b t + γ * DT b t

variable {ι : Type*} (P : (ι → ℝ) →ₗ[ℝ] (ι → ℝ)) (d : ι → ℕ)

/-- The residual of the lagged level does not see the break. Row i is the regression at date
d i + 1. -/
theorem resid_lag_break (x : ℕ → ℝ) (b : ℕ) (δ γ : ℝ)
    (hU : P (fun i => DU b (d i + 1)) = 0) (hT : P (fun i => DT b (d i + 1)) = 0)
    (hI : P (fun i => DI b (d i + 1)) = 0) :
    P (fun i => withBreak x b δ γ (d i)) = P (fun i => x (d i)) := by
  have h : (fun i => withBreak x b δ γ (d i)) = (fun i => x (d i))
      + (δ - γ) • (fun i => DU b (d i + 1)) + γ • (fun i => DT b (d i + 1))
      - δ • (fun i => DI b (d i + 1)) := by
    funext i
    simp only [withBreak, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [DU_lag b (d i), DT_lag b (d i)]
    ring
  rw [h]
  simp [hU, hT, hI]

/-- The residual of the difference does not see the break. -/
theorem resid_diff_break (x : ℕ → ℝ) (b : ℕ) (δ γ : ℝ)
    (hU : P (fun i => DU b (d i + 1)) = 0) (hI : P (fun i => DI b (d i + 1)) = 0) :
    P (fun i => withBreak x b δ γ (d i + 1) - withBreak x b δ γ (d i))
      = P (fun i => x (d i + 1) - x (d i)) := by
  have h : (fun i => withBreak x b δ γ (d i + 1) - withBreak x b δ γ (d i))
      = (fun i => x (d i + 1) - x (d i)) + δ • (fun i => DI b (d i + 1))
        + γ • (fun i => DU b (d i + 1)) := by
    funext i
    simp only [withBreak, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [DU_lag b (d i), DT_lag b (d i)]
    ring
  rw [h]
  simp [hU, hI]

/-- **The fixed-date statistic is invariant to the size of a break at that date.** -/
theorem tStat_break_invariant (s : Finset ι) (x : ℕ → ℝ) (b : ℕ) (δ γ df : ℝ)
    (hU : P (fun i => DU b (d i + 1)) = 0) (hT : P (fun i => DT b (d i + 1)) = 0)
    (hI : P (fun i => DI b (d i + 1)) = 0) :
    tStat s (P fun i => withBreak x b δ γ (d i))
        (P fun i => withBreak x b δ γ (d i + 1) - withBreak x b δ γ (d i)) df
      = tStat s (P fun i => x (d i)) (P fun i => x (d i + 1) - x (d i)) df := by
  rw [resid_lag_break P d x b δ γ hU hT hI, resid_diff_break P d x b δ γ hU hI]

/-- The partial sums of the residual differences, from which the LM statistic is computed, do not
see the break. -/
theorem lm_series_break_invariant [LE ι] [DecidableRel (α := ι) (· ≤ ·)] (s : Finset ι)
    (x : ℕ → ℝ) (b : ℕ) (δ γ : ℝ)
    (hU : P (fun i => DU b (d i + 1)) = 0) (hI : P (fun i => DI b (d i + 1)) = 0) (j : ι) :
    ∑ i ∈ s with i ≤ j, P (fun i => withBreak x b δ γ (d i + 1) - withBreak x b δ γ (d i)) i
      = ∑ i ∈ s with i ≤ j, P (fun i => x (d i + 1) - x (d i)) i := by
  rw [resid_diff_break P d x b δ γ hU hI]

/-! ## Tests that are valid without knowing the break date -/

section Level

variable {Ω Λ : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Reject only if the test rejects at every candidate date. If the test at the true date l₀ has
level α, so does the combined test. -/
theorem all_dates_level (R : Λ → Set Ω) (D : Set Λ) {l₀ : Λ} (h0 : l₀ ∈ D) {α : ENNReal}
    (hα : μ (R l₀) ≤ α) : μ {ω | ∀ l ∈ D, ω ∈ R l} ≤ α :=
  by
  refine (measure_mono (t := R l₀) ?_).trans hα
  intro ω h
  exact h l₀ h0

/-- Reject only if the test rejects at every date of a data-dependent set C ω. If C misses the
true date with probability at most η, the level is at most α + η. No independence between C and
the test is assumed. -/
theorem date_set_level (R : Λ → Set Ω) (C : Ω → Set Λ) (l₀ : Λ) {α η : ENNReal}
    (hα : μ (R l₀) ≤ α) (hη : μ {ω | l₀ ∉ C ω} ≤ η) :
    μ {ω | ∀ l ∈ C ω, ω ∈ R l} ≤ α + η := by
  refine (measure_mono (t := R l₀ ∪ {ω | l₀ ∉ C ω}) fun ω h => ?_).trans
    ((measure_union_le _ _).trans (add_le_add hα hη))
  by_cases hc : l₀ ∈ C ω
  · exact Or.inl (h l₀ hc)
  · exact Or.inr hc

end Level

/-! ## Rank p-values of exchangeable paths -/

section Rank

/-- At most k of N numbers have at most k numbers at least as large as themselves. -/
theorem card_small_rank {N : ℕ} (T : Fin N → ℝ) (k : ℕ) :
    #{i | #{j | T i ≤ T j} ≤ k} ≤ k := by
  classical
  by_cases h : ({i | #{j | T i ≤ T j} ≤ k} : Finset (Fin N)).Nonempty
  · obtain ⟨m, hm, hmin⟩ := Finset.exists_min_image _ T h
    refine (Finset.card_le_card fun i hi => ?_).trans (Finset.mem_filter.1 hm).2
    exact Finset.mem_filter.2 ⟨Finset.mem_univ _, hmin i hi⟩
  · rw [Finset.not_nonempty_iff_eq_empty.1 h]; simp

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- **Level of a rank p-value.** T i ω is the statistic of path i. If the event "path i has at most
k paths at least as large" has the same probability for every i (which exchangeability gives),
that probability is at most k/N: here in the form N * μ ≤ k. -/
theorem rank_pvalue_level {N : ℕ} (T : Fin N → Ω → ℝ) (k : ℕ) (hT : ∀ i, Measurable (T i))
    (i₀ : Fin N)
    (hex : ∀ i, μ {ω | #{j | T i ω ≤ T j ω} ≤ k} = μ {ω | #{j | T i₀ ω ≤ T j ω} ≤ k}) :
    N * μ {ω | #{j | T i₀ ω ≤ T j ω} ≤ k} ≤ k := by
  classical
  have hm : ∀ i, MeasurableSet {ω | #{j | T i ω ≤ T j ω} ≤ k} := by
    intro i
    have h : Measurable fun ω => #{j | T i ω ≤ T j ω} := by
      simp_rw [Finset.card_filter]
      exact Finset.measurable_sum _ fun j _ =>
        Measurable.ite (measurableSet_le (hT i) (hT j)) measurable_const measurable_const
    exact h (measurableSet_Iic (a := k))
  calc (N : ENNReal) * μ {ω | #{j | T i₀ ω ≤ T j ω} ≤ k}
      = ∑ i : Fin N, μ {ω | #{j | T i ω ≤ T j ω} ≤ k} := by simp [hex]
    _ = ∑ i : Fin N, ∫⁻ ω, Set.indicator {ω | #{j | T i ω ≤ T j ω} ≤ k} 1 ω ∂μ := by
        simp_rw [lintegral_indicator_one (hm _)]
    _ = ∫⁻ ω, ∑ i : Fin N, Set.indicator {ω | #{j | T i ω ≤ T j ω} ≤ k} 1 ω ∂μ :=
        (lintegral_finsetSum _ fun i _ => measurable_one.indicator (hm i)).symm
    _ ≤ ∫⁻ _, (k : ENNReal) ∂μ := by
        refine lintegral_mono fun ω => ?_
        have h := card_small_rank (fun i => T i ω) k
        simp only [Set.indicator_apply, Set.mem_ofPred_eq, Pi.one_apply, Finset.sum_boole]
        exact_mod_cast h
    _ = k := by simp

end Rank

end Breakpoints
end LaggedJohansen
