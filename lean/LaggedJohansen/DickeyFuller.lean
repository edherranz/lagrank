/-
Tier 5: the Dickey–Fuller statistic itself, and "squared Dickey–Fuller" as a theorem.

`dfTau ε k T` is the Dickey–Fuller t-ratio with a constant (τ_μ), computed on the very sample the
lagged-series test uses: regress ΔX_{t+k+1} = ε_{t+k} on a constant and X_{t+k}, t < T.
With S_xy, S_xx, S_yy the demeaned sample moments (1/T-normalised),
  ρ̂ = S_xy/S_xx,   s² = T/(T−2)·(S_yy − S_xy²/S_xx),   τ = ρ̂/se(ρ̂) = S_xy / (s·√(S_xx/T)).

Proved here (no `sorry`), for i.i.d. shocks with mean 0, variance σ² > 0, finite fourth moment:
* `dfTau_tendstoInDistribution`: **τ_T →d A/√B** (`tauLimit`), the Dickey–Fuller τ_μ limit;
  this is the hypothesis `DonskerDF` of Tier 2, now a theorem (`donskerDF_dfTau`);
* `lr_sub_dfTau_sq_tendsto`: **LR_T − τ_T² →p 0**: the lagged-series Johansen statistic and the
  squared Dickey–Fuller statistic are asymptotically the same random variable;
* `nkappa_sub_dfTau_sq_tendsto`: T·κ_T − τ_T² →p 0 (the v2/v3 hypothesis `kappa_df`).
-/
import Mathlib
import LaggedJohansen.Unconditional

open MeasureTheory Filter ProbabilityTheory Topology Finset
open MathlibExt.Probability.DonskerWanted
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

open PathFn

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-- The residual variance of the Dickey–Fuller regression, in units of σ²:
s²/σ² = T/(T−2)·(S_yy − S_xy²/S_xx)/σ². -/
noncomputable def s2n (ε : ℕ → Ω → ℝ) (σ2 : ℝ) (k n : ℕ) (ω : Ω) : ℝ :=
  ((n : ℝ) / ((n : ℝ) - 2) * (dm (e1 ε k) (e1 ε k) n ω
    - dm (e1 ε k) (Xl ε k) n ω ^ 2 / (momP0 ε k n ω).Sxx)) / σ2

/-- **The Dickey–Fuller t-ratio with a constant (τ_μ)** on the lagged pair's sample:
τ = S_xy / (s·√(S_xx/T)), with y = ΔX (the shock) and x = the lagged level. -/
noncomputable def dfTau (ε : ℕ → Ω → ℝ) (k n : ℕ) (ω : Ω) : ℝ :=
  dm (e1 ε k) (Xl ε k) n ω /
    (Real.sqrt ((n : ℝ) / ((n : ℝ) - 2) * (dm (e1 ε k) (e1 ε k) n ω
        - dm (e1 ε k) (Xl ε k) n ω ^ 2 / dm (Xl ε k) (Xl ε k) n ω))
      * Real.sqrt (dm (Xl ε k) (Xl ε k) n ω / n))

/-! ## Helpers -/

theorem tendstoInMeasure_of_tendsto {c : ℕ → ℝ} (hc : Tendsto c atTop (𝓝 0)) :
    TendstoInMeasure P (fun n (_ : Ω) => c n) atTop 0 := by
  have := tendsto_mul_of_bdd (P := P) hc (bddInProb_const 1)
  simpa using this

theorem antiConc_sqrt {D : ℕ → Ω → ℝ} (h : AntiConcSeq P D) :
    AntiConcSeq P (fun n ω => Real.sqrt (D n ω)) := by
  intro δ hδ
  obtain ⟨r, hr, hev⟩ := h δ hδ
  refine ⟨Real.sqrt r, Real.sqrt_pos.2 hr,
    hev.mono fun n hn => (measure_mono fun ω hω => ?_).trans hn⟩
  simp only [Set.mem_ofPred_eq] at hω ⊢
  exact (Real.sqrt_le_sqrt_iff hr.le).1 hω

theorem ratio_n_tendsto : Tendsto (fun n : ℕ => (n : ℝ) / ((n : ℝ) - 2) - 1) atTop (𝓝 0) := by
  have hg : Tendsto (fun n : ℕ => (n : ℝ) - 2) atTop atTop := by
    simpa [sub_eq_add_neg] using
      tendsto_atTop_add_const_right atTop (-2 : ℝ) tendsto_natCast_atTop_atTop
  have h : Tendsto (fun n : ℕ => (2 : ℝ) / ((n : ℝ) - 2)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop hg
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 2] with n hn
  have h2 : (2 : ℝ) < n := by exact_mod_cast hn
  have : (n : ℝ) - 2 ≠ 0 := by linarith
  field_simp
  ring

/-- The algebraic form τ = (S_xy/σ²)·(s/σ)⁻¹·(√(S_xx/(Tσ²)))⁻¹. -/
theorem dfTau_eq (hs : 0 < σ2) (k n : ℕ) (ω : Ω) :
    dfTau ε k n ω = dm (e1 ε k) (Xl ε k) n ω / σ2 * (Real.sqrt (s2n ε σ2 k n ω))⁻¹
      * (Real.sqrt ((momP0 ε k n ω).Sxx / (n * σ2)))⁻¹ := by
  have hσ : σ2 ≠ 0 := hs.ne'
  have hS : (momP0 ε k n ω).Sxx = dm (Xl ε k) (Xl ε k) n ω := rfl
  unfold dfTau s2n
  rw [hS]
  generalize (n : ℝ) / ((n : ℝ) - 2) * (dm (e1 ε k) (e1 ε k) n ω
    - dm (e1 ε k) (Xl ε k) n ω ^ 2 / dm (Xl ε k) (Xl ε k) n ω) = A
  generalize dm (Xl ε k) (Xl ε k) n ω = B
  generalize dm (e1 ε k) (Xl ε k) n ω = h0
  have h1 : Real.sqrt A = Real.sqrt σ2 * Real.sqrt (A / σ2) := by
    rw [← Real.sqrt_mul hs.le, mul_div_cancel₀ _ hσ]
  have hB : σ2 * (B / (n * σ2)) = B / n := by
    rcases eq_or_ne (n : ℝ) 0 with h | h
    · simp [h]
    · field_simp
  have h2 : Real.sqrt (B / n) = Real.sqrt σ2 * Real.sqrt (B / (n * σ2)) := by
    rw [← Real.sqrt_mul hs.le, hB]
  rw [h1, h2]
  generalize Real.sqrt (A / σ2) = x
  generalize Real.sqrt (B / (n * σ2)) = y
  have h3 : Real.sqrt σ2 * Real.sqrt σ2 = σ2 := Real.mul_self_sqrt hs.le
  have e : Real.sqrt σ2 * x * (Real.sqrt σ2 * y) = σ2 * x * y := by
    calc Real.sqrt σ2 * x * (Real.sqrt σ2 * y)
        = (Real.sqrt σ2 * Real.sqrt σ2) * x * y := by ring
      _ = σ2 * x * y := by rw [h3]
  rw [e]
  simp only [div_eq_mul_inv, mul_inv]
  ring

theorem measurable_dfTau (H : IIDShocks P ε σ2 v4) (k n : ℕ) : Measurable (dfTau ε k n) := by
  have me1 : ∀ t, Measurable (e1 ε k t) := fun t => H.meas (t + k)
  have mw : ∀ j, Measurable (walk ε j) := fun j =>
    Finset.measurable_sum _ fun i _ => H.meas i
  have mX : ∀ t, Measurable (Xl ε k t) := fun t => mw (t + k)
  have h1 := measurable_dm me1 mX n
  have h2 := measurable_dm me1 me1 n
  have h3 := measurable_dm mX mX n
  show Measurable fun ω => dm (e1 ε k) (Xl ε k) n ω /
    (Real.sqrt ((n : ℝ) / ((n : ℝ) - 2) * (dm (e1 ε k) (e1 ε k) n ω
        - dm (e1 ε k) (Xl ε k) n ω ^ 2 / dm (Xl ε k) (Xl ε k) n ω))
      * Real.sqrt (dm (Xl ε k) (Xl ε k) n ω / n))
  fun_prop

section WithPath

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- S_xx/(Tσ²) = Dfun(path) + o_p(1). -/
theorem Sxx_scaled_sub_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P
      (fun n ω => (momP0 ε k n ω).Sxx / (n * σ2) - Dfun (Spath ε σ2 n ω)) atTop 0 := by
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_add (den_sub_tendsto H hs hk hD) (oz_tendsto H hs hk))
  unfold Reduction.Moments.Sxxd
  ring

theorem antiConc_Sxx (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    AntiConcSeq P (fun n ω => (momP0 ε k n ω).Sxx / (n * σ2)) :=
  antiConc_of_approx (antiConc_Dfun hD hpos) (Sxx_scaled_sub_tendsto H hs hk hD)

theorem sqrt_Sxx_inv_sub (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => (Real.sqrt ((momP0 ε k n ω).Sxx / (n * σ2)))⁻¹
      - (Real.sqrt (Dfun (Spath ε σ2 n ω)))⁻¹) atTop 0 := by
  have hsq : TendstoInMeasure P (fun n ω => Real.sqrt ((momP0 ε k n ω).Sxx / (n * σ2))
      - Real.sqrt (Dfun (Spath ε σ2 n ω))) atTop 0 :=
    tendstoInMeasure_comp_perturb (P := P) ![fun n ω => Dfun (Spath ε σ2 n ω)]
      ![fun n ω => (momP0 ε k n ω).Sxx / (n * σ2)]
      (Fin.forall_fin_one.2 (bdd_of_cont (g := Dfun) hD continuous_Dfun))
      (Fin.forall_fin_one.2 (Sxx_scaled_sub_tendsto H hs hk hD))
      (fun p => Real.sqrt (p 0)) (by fun_prop)
  exact inv_approx (antiConc_sqrt (antiConc_Dfun hD hpos)) hsq

/-- S_xy²/(S_xx σ²) →p 0: the explained sum of squares is negligible under the null. -/
theorem psi_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P
      (fun n ω => dm (e1 ε k) (Xl ε k) n ω ^ 2 / (momP0 ε k n ω).Sxx / σ2) atTop 0 := by
  have hb : BddInProb P (fun n ω => σ2⁻¹ ^ 2
      * (dm (e1 ε k) (Xl ε k) n ω * dm (e1 ε k) (Xl ε k) n ω)
      * ((momP0 ε k n ω).Sxx / (n * σ2))⁻¹) :=
    bddInProb_mul (bddInProb_const_mul _ (bddInProb_mul (h_bdd H k).1 (h_bdd H k).1))
      (bddInProb_inv_of_antiConc (antiConc_Sxx H hs hk hD hpos))
  refine tendstoInMeasure_congr' ?_ (tendsto_div_n_of_bdd hb)
  filter_upwards [eventually_ne_atTop 0] with n hn ω
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  have hσ : σ2 ≠ 0 := hs.ne'
  rw [inv_div]
  generalize (momP0 ε k n ω).Sxx = S
  rcases eq_or_ne S 0 with hS | hS
  · simp [hS]
  · field_simp

/-- s²/σ² →p 1. -/
theorem s2_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => s2n ε σ2 k n ω - 1) atTop 0 := by
  have hσ : σ2 ≠ 0 := hs.ne'
  have hr : TendstoInMeasure P (fun (n : ℕ) (_ : Ω) => (n : ℝ) / ((n : ℝ) - 2) - 1) atTop 0 :=
    tendstoInMeasure_of_tendsto ratio_n_tendsto
  have hv : TendstoInMeasure P (fun n ω => dm (e1 ε k) (e1 ε k) n ω / σ2 - 1) atTop 0 := by
    have := stat_tendsto H hk Fa (by unfold Fa; fun_prop)
    refine tendstoInMeasure_congr (fun n ω => ?_) (tendstoInMeasure_const_mul σ2⁻¹ this)
    show σ2⁻¹ * (dm (e1 ε k) (e1 ε k) n ω - Fa (muLimits σ2 k)) = _
    simp only [Fa, muLimits, Matrix.cons_val]
    field_simp
    ring
  have hψ : TendstoInMeasure P (fun n ω =>
      dm (e1 ε k) (Xl ε k) n ω ^ 2 / (momP0 ε k n ω).Sxx / σ2 - 0) atTop 0 := by
    simpa using psi_tendsto H hs hk hD hpos
  have h := tendstoInMeasure_comp (P := P)
    ![fun (n : ℕ) (_ : Ω) => (n : ℝ) / ((n : ℝ) - 2),
      fun n ω => dm (e1 ε k) (e1 ε k) n ω / σ2,
      fun n ω => dm (e1 ε k) (Xl ε k) n ω ^ 2 / (momP0 ε k n ω).Sxx / σ2]
    ![1, 1, 0] (forall_fin3 hr hv hψ) (fun p => p 0 * (p 1 - p 2))
    (by fun_prop : Continuous fun p : Fin 3 → ℝ => p 0 * (p 1 - p 2)).continuousAt
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  simp only [Matrix.cons_val, s2n]
  ring

/-- (s/σ)⁻¹ →p 1. -/
theorem sig_inv_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => (Real.sqrt (s2n ε σ2 k n ω))⁻¹ - 1) atTop 0 := by
  have h := tendstoInMeasure_comp (P := P) ![fun n ω => s2n ε σ2 k n ω] ![1]
    (Fin.forall_fin_one.2 (s2_tendsto H hs hk hD hpos)) (fun p => (Real.sqrt (p 0))⁻¹)
    (ContinuousAt.inv₀ (by fun_prop : Continuous fun p : Fin 1 → ℝ => Real.sqrt (p 0)).continuousAt
      (by simp))
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  simp

/-- **τ_T is the Dickey–Fuller path functional, up to o_p(1)**: τ_T − Tfun(path_T) →p 0. -/
theorem dfTau_sub_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => dfTau ε k n ω - Tfun (Spath ε σ2 n ω)) atTop 0 := by
  have hP := tendstoInMeasure_comp_perturb (P := P)
    ![fun n ω => Nfun (Spath ε σ2 n ω), fun _ _ => 1,
      fun n ω => (Real.sqrt (Dfun (Spath ε σ2 n ω)))⁻¹]
    ![fun n ω => dm (e1 ε k) (Xl ε k) n ω / σ2, fun n ω => (Real.sqrt (s2n ε σ2 k n ω))⁻¹,
      fun n ω => (Real.sqrt ((momP0 ε k n ω).Sxx / (n * σ2)))⁻¹]
    (forall_fin3 (bdd_of_cont (g := Nfun) hD continuous_Nfun) (bddInProb_const 1)
      (bddInProb_inv_of_antiConc (antiConc_sqrt (antiConc_Dfun hD hpos))))
    (forall_fin3 (u_sub_tendsto H hs hk hD) (sig_inv_tendsto H hs hk hD hpos)
      (sqrt_Sxx_inv_sub H hs hk hD hpos))
    (fun p => p 0 * p 1 * p 2) (by fun_prop)
  refine tendstoInMeasure_congr (fun n ω => ?_) hP
  rw [dfTau_eq hs k n ω]
  simp only [Matrix.cons_val, Tfun, div_eq_mul_inv]
  ring

theorem T_tendstoInDistribution
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInDistribution (fun n => Tfun ∘ Spath ε σ2 n) atTop (Tfun ∘ Y) (fun _ => P) Q :=
  tendstoInDistribution_continuousOn_comp isOpen_Dpos continuousOn_Tfun measurable_Tfun
    (by filter_upwards [hpos] with ω h; exact h) hD

/-- τ_T² − Gfun(path_T) →p 0. -/
theorem dfTau_sq_sub_G_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => dfTau ε k n ω ^ 2 - Gfun (Spath ε σ2 n ω)) atTop 0 := by
  have hTb : BddInProb P (fun n ω => Tfun (Spath ε σ2 n ω)) :=
    bddInProb_of_tendstoInDistribution (T_tendstoInDistribution hD hpos)
  have h := tendstoInMeasure_comp_perturb (P := P) ![fun n ω => Tfun (Spath ε σ2 n ω)]
    ![fun n ω => dfTau ε k n ω] (Fin.forall_fin_one.2 hTb)
    (Fin.forall_fin_one.2 (dfTau_sub_tendsto H hs hk hD hpos)) (fun p => p 0 ^ 2) (by fun_prop)
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  simp only [Matrix.cons_val, Tfun_sq]

end WithPath

/-! ## Main results for the Dickey–Fuller statistic -/

section Main

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {W : ℝ≥0 → Ω' → ℝ}

/-- **The Dickey–Fuller theorem (τ_μ).** For i.i.d. shocks with mean 0, variance σ² > 0 and a
finite fourth moment, the Dickey–Fuller t-ratio with a constant converges in distribution to
A/√B, where A = (W(1)² − 1)/2 − W(1)∫W and B = ∫(W − ∫W)². -/
theorem dfTau_tendstoInDistribution (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    (hW : IsBrownianReal W Q) :
    TendstoInDistribution (dfTau ε k) atTop (tauLimit W) (fun _ => P) Q := by
  obtain ⟨Y, hY, hD⟩ := donsker_shocks H hs hid hW
  obtain ⟨-, hpos⟩ := Gfun_brownian hW hY
  have hTd' : TendstoInDistribution (fun n => Tfun ∘ Spath ε σ2 n) atTop (tauLimit W)
      (fun _ => P) Q :=
    (T_tendstoInDistribution hD hpos).congr (fun _ => Filter.EventuallyEq.rfl)
      (Tfun_brownian hW hY)
  refine tendstoInDistribution_of_tendstoInMeasure_sub _ _ hTd' ?_
    (fun n => (measurable_dfTau H k n).aemeasurable)
  simpa [Pi.sub_def] using dfTau_sub_tendsto H hs hk hD hpos

/-- The Tier 2 hypothesis `DonskerDF`, for the actual Dickey–Fuller statistic: a theorem. -/
theorem donskerDF_dfTau (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    (hW : IsBrownianReal W Q) : DonskerDF P Q (dfTau ε k) W :=
  ⟨hW, dfTau_tendstoInDistribution H hs hid hk hW⟩

/-- **The two statistics coincide asymptotically**: LR_T − τ_T² →p 0, where LR_T is the
Johansen r ≤ 1 statistic of the lagged pair and τ_T the Dickey–Fuller t-ratio with a constant. -/
theorem lr_sub_dfTau_sq_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    (hW : IsBrownianReal W Q) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      lrLagged (momP0 ε k) (fun n => (n : ℝ)) n ω - dfTau ε k n ω ^ 2) atTop 0 := by
  obtain ⟨Y, hY, hD⟩ := donsker_shocks H hs hid hW
  obtain ⟨-, hpos⟩ := Gfun_brownian hW hY
  have h1 := lr_sub_G_tendsto H hs hk hD hpos
  have h2 := tendstoInMeasure_const_mul (-1) (dfTau_sq_sub_G_tendsto H hs hk hD hpos)
  exact tendstoInMeasure_congr (fun n ω => by ring) (tendstoInMeasure_add h1 h2)

/-- The v2/v3 hypothesis `kappa_df`: T·κ_T − τ_T² →p 0, now a theorem. -/
theorem nkappa_sub_dfTau_sq_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    (hW : IsBrownianReal W Q) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      (n : ℝ) * (momP0 ε k n ω).kappa - dfTau ε k n ω ^ 2) atTop 0 := by
  obtain ⟨Y, hY, hD⟩ := donsker_shocks H hs hid hW
  obtain ⟨-, hpos⟩ := Gfun_brownian hW hY
  have h1 := nkappa_sub_G_tendsto H hs hk hD hpos
  have h2 := tendstoInMeasure_const_mul (-1) (dfTau_sq_sub_G_tendsto H hs hk hD hpos)
  exact tendstoInMeasure_congr (fun n ω => by ring) (tendstoInMeasure_add h1 h2)

/-- **Squared Dickey–Fuller, in one statement.** The Dickey–Fuller statistic τ_T converges in
distribution to τ = A/√B, the lagged-series Johansen statistic LR_T converges in distribution to
τ², and LR_T − τ_T² → 0 in probability. Hence the r ≤ 1 critical values of the lagged-series test
are the squared Dickey–Fuller τ_μ critical values, in the two-sided sense of
`johansenLimit_tail`: Q(τ² > c²) = Q(τ < −c) + Q(τ > c). -/
theorem lagged_series_squared_dickey_fuller (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 1 ≤ k)
    (hW : IsBrownianReal W Q) :
    TendstoInDistribution (dfTau ε k) atTop (tauLimit W) (fun _ => P) Q ∧
      TendstoInDistribution (lrLagged (momP0 ε k) (fun n => (n : ℝ))) atTop
        (fun ω => tauLimit W ω ^ 2) (fun _ => P) Q ∧
      TendstoInMeasure P (fun (n : ℕ) ω =>
        lrLagged (momP0 ε k) (fun n => (n : ℝ)) n ω - dfTau ε k n ω ^ 2) atTop 0 := by
  refine ⟨dfTau_tendstoInDistribution H hs hid hk hW, ?_, lr_sub_dfTau_sq_tendsto H hs hid hk hW⟩
  have h := (lagged_pair_p0_limit_unconditional H hs hid hk hW).1
  have hfun : johansenLimit W = fun ω => tauLimit W ω ^ 2 :=
    funext (johansenLimit_eq_tauLimit_sq W)
  rw [hfun] at h
  exact h

end Main

end Shocks
end LaggedJohansen
