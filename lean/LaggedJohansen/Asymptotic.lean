/-
Tier 1(c): passing from the finite-sample identities to limits in distribution.

* `tendstoInDistribution_sq` — continuous mapping: τ_T →d τ  ⇒  τ_T² →d τ².
* `tendstoInDistribution_of_sq_approx` — if τ_T →d τ and LR_T − τ_T² →p 0, then LR_T →d τ²
  (Slutsky-type step; Mathlib's `tendstoInDistribution_of_tendstoInMeasure_sub`).
* `measure_sq_gt_sq` — tail identity  P(τ² > c²) = P(τ < −c) + P(τ > c)  for c ≥ 0,
  which is why a squared one-sided critical value is (almost) the same test.

All proved with no `sorry`, using Mathlib's convergence-in-distribution API.
-/
import Mathlib

open MeasureTheory Filter ProbabilityTheory

namespace LaggedJohansen

section Limits

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
  {P : Measure Ω} [IsProbabilityMeasure P] {Q : Measure Ω'} [IsProbabilityMeasure Q]

/-- **Continuous mapping**: τ_T →d τ implies τ_T² →d τ². -/
theorem tendstoInDistribution_sq {tauT : ℕ → Ω → ℝ} {tau : Ω' → ℝ}
    (h : TendstoInDistribution tauT atTop tau (fun _ => P) Q) :
    TendstoInDistribution (fun n ω => tauT n ω ^ 2) atTop (fun ω => tau ω ^ 2)
      (fun _ => P) Q :=
  h.continuous_comp (g := fun x : ℝ => x ^ 2) (continuous_pow 2)

/-- **Squared-limit transfer**: if τ_T →d τ and the gap LR_T − τ_T² → 0 in probability
(Tier 1(b) gives the deterministic bound that makes this gap vanish), then LR_T →d τ². -/
theorem tendstoInDistribution_of_sq_approx {tauT LR : ℕ → Ω → ℝ} {tau : Ω' → ℝ}
    (h : TendstoInDistribution tauT atTop tau (fun _ => P) Q)
    (hgap : TendstoInMeasure P (fun n ω => LR n ω - tauT n ω ^ 2) atTop 0)
    (hLR : ∀ n, AEMeasurable (LR n) P) :
    TendstoInDistribution LR atTop (fun ω => tau ω ^ 2) (fun _ => P) Q := by
  have h2 := tendstoInDistribution_sq h
  refine tendstoInDistribution_of_tendstoInMeasure_sub LR _ h2 ?_ hLR
  simpa [Pi.sub_def] using hgap

end Limits

section Tails

variable {Ω : Type*} [MeasurableSpace Ω] {Q : Measure Ω}

theorem sq_lt_sq_iff_of_nonneg {c t : ℝ} (hc : 0 ≤ c) : c ^ 2 < t ^ 2 ↔ t < -c ∨ c < t := by
  rw [sq_lt_sq, abs_of_nonneg hc, lt_abs]
  constructor
  · rintro (h | h)
    · exact Or.inr h
    · exact Or.inl (by linarith)
  · rintro (h | h)
    · exact Or.inr (by linarith)
    · exact Or.inl h

/-- **Tail identity**:  Q(τ² > c²) = Q(τ < −c) + Q(τ > c)  for c ≥ 0. -/
theorem measure_sq_gt_sq {tau : Ω → ℝ} (htau : AEMeasurable tau Q) {c : ℝ} (hc : 0 ≤ c) :
    Q {ω | c ^ 2 < tau ω ^ 2} = Q {ω | tau ω < -c} + Q {ω | c < tau ω} := by
  have hset : {ω | c ^ 2 < tau ω ^ 2} = {ω | tau ω < -c} ∪ {ω | c < tau ω} := by
    ext ω; simp [sq_lt_sq_iff_of_nonneg hc]
  rw [hset]
  refine measure_union₀ ?_ ?_
  · exact nullMeasurableSet_lt aemeasurable_const htau
  · refine Disjoint.aedisjoint ?_
    rw [Set.disjoint_left]
    intro ω h1 h2
    simp only [Set.mem_ofPred_eq] at h1 h2
    linarith

/-- Consequence for critical values: the squared statistic's tail is at least the lower tail of τ,
and exceeds it only by the upper-tail mass Q(τ > c) (tiny for Dickey–Fuller τ). -/
theorem measure_lower_le_measure_sq_gt {tau : Ω → ℝ} (htau : AEMeasurable tau Q) {c : ℝ}
    (hc : 0 ≤ c) :
    Q {ω | tau ω < -c} ≤ Q {ω | c ^ 2 < tau ω ^ 2} := by
  rw [measure_sq_gt_sq htau hc]; exact le_self_add

end Tails

end LaggedJohansen
