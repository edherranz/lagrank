/-
Tier 5: the same result with the Brownian motion constructed rather than assumed.

Mathlib (at this project's pin) defines Brownian motion (`IsBrownianReal`) but does not yet
contain an existence theorem. ATLAS does (`ProbabilityTheory.exists_isBrownianReal`, vendored in
`atlas/MathlibExt/Probability/BrownianMotionExistence.lean`). With it, the main theorems hold
with no hypothesis about Brownian motion at all:

`lagged_series_squared_dickey_fuller_exists`: there is a probability space carrying a standard
Brownian motion W such that the Dickey–Fuller statistic τ_T →d τ = A/√B, the lagged-series
Johansen statistic LR_T →d τ², LR_T − τ_T² →p 0, and B > 0 almost surely.
-/
import Mathlib
import MathlibExt.Probability.BrownianMotionExistence
import LaggedJohansen.DickeyFuller

open MeasureTheory Filter ProbabilityTheory Topology
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-- **Squared Dickey–Fuller, with nothing assumed beyond the shocks.** For i.i.d. shocks with
mean 0, variance σ² > 0 and a finite fourth moment, and any lag k ≥ 1, there is a probability
space carrying a standard Brownian motion W such that: the Dickey–Fuller statistic τ_T converges
in distribution to τ = A/√B; the lagged-series Johansen r ≤ 1 statistic LR_T converges in
distribution to τ²; LR_T − τ_T² → 0 in probability; and B = ∫(W − ∫W)² > 0 almost surely. -/
theorem lagged_series_squared_dickey_fuller_exists (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k) :
    ∃ (Q : Measure (ℝ≥0 → ℝ)) (_ : IsProbabilityMeasure Q) (W : ℝ≥0 → (ℝ≥0 → ℝ) → ℝ),
      IsBrownianReal W Q ∧
      TendstoInDistribution (dfTau ε k) atTop (tauLimit W) (fun _ => P) Q ∧
      TendstoInDistribution (lrLagged (momP0 ε k) (fun n => (n : ℝ))) atTop
        (fun ω => tauLimit W ω ^ 2) (fun _ => P) Q ∧
      TendstoInMeasure P (fun (n : ℕ) ω =>
        lrLagged (momP0 ε k) (fun n => (n : ℝ)) n ω - dfTau ε k n ω ^ 2) atTop 0 ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) := by
  obtain ⟨Q, W, hW⟩ := ProbabilityTheory.exists_isBrownianReal
  haveI : IsProbabilityMeasure Q := hW.isGaussianProcess.isProbabilityMeasure
  obtain ⟨h1, h2, h3⟩ := lagged_series_squared_dickey_fuller H hs hid hk hW
  exact ⟨Q, inferInstance, W, hW, h1, h2, h3, B_pos_ae hW⟩

end Shocks
end LaggedJohansen
