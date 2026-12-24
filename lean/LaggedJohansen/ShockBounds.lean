/-
Tier 4 (continued): η_T →p 0 and T κ_T = O_p(1) from the shocks, given one anti-concentration
fact.

For the lagged pair (p = 0, unrestricted constant) we prove that, apart from the regression
denominator, every moment in η and κ is O_p(1): the stationary moments converge (LLN, `Shocks`),
and the cross-moments with the trend (h = S₀,X and S_xd) are O_p(1) (`walk_cross_bdd`,
`h_bdd`, `Sxd_bdd`). Hence s'S₀₀⁻¹s = `Qss` is O_p(1) (`Qss_bdd`).

Update (v4): `AntiConc` is now a theorem (`Unconditional.antiConc_p0`), proved from Donsker's
theorem (ATLAS); the statements below that take it as a hypothesis are kept unchanged.

What was left in v3 is the **anti-concentration of the trend's sum of squares**:
  `AntiConc`:  T / S_xx·d = O_p(1),
i.e. the demeaned Σ X²/T² does not pile up near zero. It is the finite-sample counterpart of
∫F² > 0 a.s. (proved for the Brownian limit in `BrownianLimit.B_pos_ae`), and it follows from
Donsker plus that fact; without Donsker it needs a small-ball (Kolmogorov–Rogozin) inequality,
which Mathlib does not have. In this file it is a named hypothesis, and we prove:
* `eta_lim_p0`:  η_T →p 0,
* `kappa_bdd_p0`: T κ_T = O_p(1),
* `lagged_pair_p0_limit_v3`: the main theorem with `mu_lim`, `eta_lim` and `kappa_bdd` removed.
-/
import Mathlib
import LaggedJohansen.ShockMoments

open MeasureTheory Filter ProbabilityTheory Topology Finset
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-! ## More O_p calculus -/

theorem bddInProb_neg {f : ℕ → Ω → ℝ} (hf : BddInProb P f) : BddInProb P (fun n ω => -f n ω) := by
  intro δ hδ
  obtain ⟨M, hM⟩ := hf δ hδ
  exact ⟨M, hM.mono fun n hn => by simpa using hn⟩

theorem bddInProb_const (c : ℝ) : BddInProb P (fun (_ : ℕ) (_ : Ω) => c) := by
  intro δ hδ
  exact ⟨|c|, Eventually.of_forall fun _ => by simp⟩

theorem bddInProb_inv {Y : ℕ → Ω → ℝ} {m : ℝ} (hm : 0 < m)
    (hY : TendstoInMeasure P (fun n ω => Y n ω - m) atTop 0) :
    BddInProb P (fun n ω => (Y n ω)⁻¹) := by
  intro δ hδ
  have h := measure_lt_sub_tendsto (half_pos hm) ((tendstoInMeasure_const_iff).2 hY)
  rw [ENNReal.tendsto_nhds_zero] at h
  refine ⟨2 / m, (h δ hδ).mono fun n hn => (measure_mono fun ω hω => ?_).trans hn⟩
  simp only [Set.mem_ofPred_eq] at hω ⊢
  by_contra hc
  push Not at hc
  have hpos : 0 < Y n ω := by linarith
  rw [abs_of_pos (inv_pos.2 hpos)] at hω
  have : (Y n ω)⁻¹ ≤ 2 / m := by
    rw [inv_le_comm₀ hpos (by positivity)]; rw [inv_div]; linarith
  linarith

/-- O_p(1)/T →p 0. -/
theorem tendsto_div_n_of_bdd {f : ℕ → Ω → ℝ} (hf : BddInProb P f) :
    TendstoInMeasure P (fun (n : ℕ) ω => (n : ℝ)⁻¹ * f n ω) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨M, hM⟩ := hf δ hδ
  obtain ⟨N, hN⟩ := exists_nat_gt (max M 0 / e)
  refine (hM.and (eventually_ge_atTop (N + 1))).mono fun n hn => ?_
  refine (measure_mono fun ω hω => ?_).trans hn.1
  simp only [Set.mem_ofPred_eq] at hω ⊢
  have hn1 : (N : ℝ) + 1 ≤ n := by exact_mod_cast hn.2
  have hnpos : (0 : ℝ) < n := by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
  rw [abs_mul, abs_of_pos (inv_pos.2 hnpos), le_inv_mul_iff₀ hnpos] at hω
  have h1 : max M 0 < e * n := by
    rw [div_lt_iff₀ he] at hN; nlinarith
  linarith [le_max_left M 0]

/-! ## The stationary statistics, as continuous functions of `muStats` -/

theorem stat_tendsto (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) (F : (Fin 9 → ℝ) → ℝ)
    (hF : Continuous F) :
    TendstoInMeasure P (fun n ω => F (fun i => muStats ε k i n ω) - F (muLimits σ2 k)) atTop 0 :=
  tendstoInMeasure_comp _ _ (muStats_tendsto H hk) F hF.continuousAt

theorem stat_bdd (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) (F : (Fin 9 → ℝ) → ℝ)
    (hF : Continuous F) : BddInProb P (fun n ω => F (fun i => muStats ε k i n ω)) :=
  bddInProb_of_tendsto (stat_tendsto H hk F hF)

/-- Mean of the stationary window, scaled: √T·D̄ = O_p(1). -/
theorem sqrt_avg_D_bdd (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    BddInProb P (fun (n : ℕ) ω => Real.sqrt n * avg (Dl ε k) n ω) := by
  have hs := bddInProb_sum (range k) (fun i _ => sqrt_avg_eps_bdd H i)
  refine bddInProb_congr (fun n ω => ?_) hs
  have hD : ∀ t, Dl ε k t ω = ∑ i ∈ range k, ε (t + i) ω := by
    intro t; simp only [Dl, walk]; rw [Finset.sum_range_add]; ring
  simp only [avg, hD, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- **S_xd = O_p(1)**: the demeaned cross-moment of the trend X_{t+k} with Dₜ. -/
theorem Sxd_bdd (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    BddInProb P (fun n ω => dm (Xl ε k) (Dl ε k) n ω) := by
  have h1 := bddInProb_sum (range k) (fun i _ => walk_cross_bdd H i k)
  have h2 := bddInProb_mul (scaled_avg_walk_bdd H k) (sqrt_avg_D_bdd H k)
  have := bddInProb_add h1 (bddInProb_neg h2)
  refine bddInProb_congr (fun n ω => ?_) this
  have hD : ∀ t, Dl ε k t ω = ∑ i ∈ range k, ε (t + i) ω := by
    intro t; simp only [Dl, walk]; rw [Finset.sum_range_add]; ring
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · simp [h0, dm, avg]
  have hsq : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hpos)).ne'
  simp only [dm, avg, Xl]
  have e1 : (n : ℝ)⁻¹ * ∑ t ∈ range n, walk ε (t + k) ω * Dl ε k t ω =
      ∑ i ∈ range k, (n : ℝ)⁻¹ * ∑ t ∈ range n, ε (t + i) ω * walk ε (t + k) ω := by
    simp only [hD, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun t _ => ?_
    ring
  rw [e1]
  field_simp
  ring

/-! ## Qss = s'S₀₀⁻¹s is O_p(1) -/

/-- The 9-coordinate expressions of the stationary moments. -/
def Fa (v : Fin 9 → ℝ) : ℝ := v 0 - v 6 * v 6
def Fb (v : Fin 9 → ℝ) : ℝ := v 1 - v 6 * v 7
def Fc (v : Fin 9 → ℝ) : ℝ := v 2 - v 7 * v 7
def Fg0 (v : Fin 9 → ℝ) : ℝ := v 3 - v 6 * v 8
def Fg1 (v : Fin 9 → ℝ) : ℝ := v 4 - v 7 * v 8
def Fdd (v : Fin 9 → ℝ) : ℝ := v 5 - v 8 * v 8
def Fdet (v : Fin 9 → ℝ) : ℝ := Fa v * Fc v - Fb v ^ 2

theorem bdd_F (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => Fa (fun i => muStats ε k i n ω)) ∧
    BddInProb P (fun n ω => Fb (fun i => muStats ε k i n ω)) ∧
    BddInProb P (fun n ω => Fc (fun i => muStats ε k i n ω)) ∧
    BddInProb P (fun n ω => Fg0 (fun i => muStats ε k i n ω)) ∧
    BddInProb P (fun n ω => Fg1 (fun i => muStats ε k i n ω)) :=
  ⟨stat_bdd H hk Fa (by unfold Fa; fun_prop), stat_bdd H hk Fb (by unfold Fb; fun_prop),
    stat_bdd H hk Fc (by unfold Fc; fun_prop), stat_bdd H hk Fg0 (by unfold Fg0; fun_prop),
    stat_bdd H hk Fg1 (by unfold Fg1; fun_prop)⟩

theorem inv_det_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => (Fdet (fun i => muStats ε k i n ω))⁻¹) := by
  have h := stat_tendsto H hk Fdet (by unfold Fdet Fa Fb Fc; fun_prop)
  have hv : Fdet (muLimits σ2 k) = σ2 * σ2 := by simp [Fdet, Fa, Fb, Fc, muLimits]
  rw [hv] at h
  exact bddInProb_inv (mul_pos hs hs) h

theorem inv_dd_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => (Fdd (fun i => muStats ε k i n ω))⁻¹) := by
  have h := stat_tendsto H hk Fdd (by unfold Fdd; fun_prop)
  have hv : Fdd (muLimits σ2 k) = k * σ2 := by simp [Fdd, muLimits]
  rw [hv] at h
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  exact bddInProb_inv (mul_pos hk' hs) h

/-- Q(u,v) = qn(u,v)·det⁻¹ is O_p(1) when its inputs are. -/
theorem bdd_Q {a b c u0 u1 w0 w1 di : ℕ → Ω → ℝ} (ha : BddInProb P a) (hb : BddInProb P b)
    (hc : BddInProb P c) (hu0 : BddInProb P u0) (hu1 : BddInProb P u1) (hw0 : BddInProb P w0)
    (hw1 : BddInProb P w1) (hdi : BddInProb P di) :
    BddInProb P (fun n ω => (c n ω * u0 n ω * w0 n ω
      - b n ω * (u0 n ω * w1 n ω + u1 n ω * w0 n ω) + a n ω * u1 n ω * w1 n ω) * di n ω) := by
  have t1 := bddInProb_mul (bddInProb_mul hc hu0) hw0
  have t2 := bddInProb_mul hb (bddInProb_add (bddInProb_mul hu0 hw1) (bddInProb_mul hu1 hw0))
  have t3 := bddInProb_mul (bddInProb_mul ha hu1) hw1
  have := bddInProb_mul (bddInProb_add (bddInProb_add t1 (bddInProb_neg t2)) t3) hdi
  refine bddInProb_congr (fun n ω => ?_) this
  ring

theorem momP0_fields (k n : ℕ) (ω : Ω) :
    let v := fun i => muStats ε k i n ω
    let M := momP0 ε k n ω
    M.Sdd = Fdd v ∧
    M.Ngg = Reduction.Two.Q (Fa v) (Fb v) (Fc v) ![Fg0 v, Fg1 v] ![Fg0 v, Fg1 v] ∧
    M.Ngh = Reduction.Two.Q (Fa v) (Fb v) (Fc v) ![Fg0 v, Fg1 v]
      ![dm (e1 ε k) (Xl ε k) n ω, dm (e2 ε) (Xl ε k) n ω] ∧
    M.Nhh = Reduction.Two.Q (Fa v) (Fb v) (Fc v)
      ![dm (e1 ε k) (Xl ε k) n ω, dm (e2 ε) (Xl ε k) n ω]
      ![dm (e1 ε k) (Xl ε k) n ω, dm (e2 ε) (Xl ε k) n ω] ∧
    M.Sxd = dm (Xl ε k) (Dl ε k) n ω := by
  intro v M
  simp only [M, v, momP0, Reduction.Two.mk, muStats, Fdd, Fa, Fb, Fc, Fg0, Fg1, dm]
  simp

/-- **s'S₀₀⁻¹s = O_p(1)** for the lagged pair. -/
theorem Qss_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => (momP0 ε k n ω).Qss) := by
  obtain ⟨ha, hb, hc, hg0, hg1⟩ := bdd_F H hk
  have hdi := inv_det_bdd H hs hk
  obtain ⟨hh0, hh1⟩ := h_bdd H k
  have Ngg := bdd_Q ha hb hc hg0 hg1 hg0 hg1 hdi
  have Ngh := bdd_Q ha hb hc hg0 hg1 hh0 hh1 hdi
  have Nhh := bdd_Q ha hb hc hh0 hh1 hh0 hh1 hdi
  have hbeta := bddInProb_mul (Sxd_bdd H k) (inv_dd_bdd H hs hk)
  have hsum := bddInProb_add (bddInProb_add Nhh (bddInProb_neg
    (bddInProb_mul (bddInProb_const 2) (bddInProb_mul hbeta Ngh))))
    (bddInProb_mul (bddInProb_mul hbeta hbeta) Ngg)
  refine bddInProb_congr (fun n ω => ?_) hsum
  obtain ⟨hSdd, hNgg, hNgh, hNhh, hSxd⟩ := momP0_fields (ε := ε) k n ω
  simp only [Reduction.Moments.Qss, Reduction.Moments.beta, hSdd, hNgg, hNgh, hNhh, hSxd,
    Reduction.Two.Q, Fdet, div_eq_mul_inv]
  simp
  ring

/-! ## η → 0 and T κ = O_p(1), given anti-concentration -/

/-- **Anti-concentration of the trend** (named hypothesis): T / S_xx·d = O_p(1). Equivalently,
the demeaned Σ X²/T² of the regressor does not pile up near zero. It is the sample analogue of
∫F² > 0 a.s. (`B_pos_ae`) and follows from Donsker; we do not prove it here. -/
def AntiConc (P : Measure Ω) (ε : ℕ → Ω → ℝ) (k : ℕ) : Prop :=
  BddInProb P (fun (n : ℕ) ω => (n : ℝ) * ((momP0 ε k n ω).Sxxd)⁻¹)

theorem eta_mul_n (k n : ℕ) (ω : Ω) :
    (n : ℝ) * (momP0 ε k n ω).eta = (momP0 ε k n ω).Qss * ((n : ℝ) * ((momP0 ε k n ω).Sxxd)⁻¹) := by
  simp only [Reduction.Moments.eta, div_eq_mul_inv]; ring

/-- **η_T →p 0**, given `AntiConc`. -/
theorem eta_lim_p0 (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hA : AntiConc P ε k) :
    TendstoInMeasure P (fun n ω => (momP0 ε k n ω).eta) atTop 0 := by
  have h := tendsto_div_n_of_bdd (bddInProb_mul (Qss_bdd H hs hk) hA)
  refine tendstoInMeasure_congr' ((eventually_ge_atTop 1).mono fun n hn ω => ?_) h
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (n : ℝ) ≠ 0 := by linarith
  rw [← eta_mul_n]
  field_simp

/-- **T κ_T = O_p(1)**, given `AntiConc` and regularity: 0 ≤ Tκ ≤ Tη = Qss·(T/S_xx·d)
whenever μ_T ≥ 1/(2k), and P(μ_T < 1/(2k)) → 0 by `mu_lim_p0`. -/
theorem kappa_bdd_p0 (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hreg : ∀ n ω, (momP0 ε k n ω).Regular) (hA : AntiConc P ε k) :
    BddInProb P (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa) := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  set m : ℝ := 1 / (k : ℝ) with hm
  have hmpos : 0 < m := by positivity
  have hG := bddInProb_mul (Qss_bdd H hs hk) hA
  have hmu := measure_lt_sub_tendsto (half_pos hmpos) (mu_lim_p0 H hs hk)
  rw [ENNReal.tendsto_nhds_zero] at hmu
  intro δ hδ
  by_cases htop : δ = ⊤
  · exact ⟨0, Eventually.of_forall fun _ => by simp [htop]⟩
  obtain ⟨M, hM⟩ := hG (δ / 2) (ENNReal.div_pos hδ.ne' (by simp))
  refine ⟨M, (hM.and (hmu (δ / 2) (ENNReal.div_pos hδ.ne' (by simp)))).mono fun n hn => ?_⟩
  refine (measure_mono (t := {ω | (momP0 ε k n ω).mu < m - m / 2} ∪
    {ω | M < |(momP0 ε k n ω).Qss * ((n : ℝ) * ((momP0 ε k n ω).Sxxd)⁻¹)|}) ?_).trans
    ((measure_union_le _ _).trans ?_)
  · intro ω hω
    simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
    by_contra hc
    push Not at hc
    have hR := hreg n ω
    have hmuω : 0 < (momP0 ε k n ω).mu := by linarith [hc.1]
    have hg : 0 < (momP0 ε k n ω).Ngg := by
      have h' : (momP0 ε k n ω).Ngg = (momP0 ε k n ω).mu * (momP0 ε k n ω).Sdd := by
        unfold Reduction.Moments.mu; have := hR.Sdd_pos; field_simp
      rw [h']; exact mul_pos hmuω hR.Sdd_pos
    have hk0 := Reduction.Moments.kappa_nonneg hR hg
    have hke := Reduction.Moments.kappa_le_eta hR hg
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have h1 : 0 ≤ (n : ℝ) * (momP0 ε k n ω).kappa := mul_nonneg hn0 hk0
    have h2 : (n : ℝ) * (momP0 ε k n ω).kappa ≤ (n : ℝ) * (momP0 ε k n ω).eta :=
      mul_le_mul_of_nonneg_left hke hn0
    rw [eta_mul_n] at h2
    rw [abs_of_nonneg h1] at hω
    have := le_abs_self ((momP0 ε k n ω).Qss * ((n : ℝ) * ((momP0 ε k n ω).Sxxd)⁻¹))
    linarith [hc.2]
  · calc P {ω | (momP0 ε k n ω).mu < m - m / 2} +
          P {ω | M < |(momP0 ε k n ω).Qss * ((n : ℝ) * ((momP0 ε k n ω).Sxxd)⁻¹)|}
        ≤ δ / 2 + δ / 2 := by rw [add_comm]; exact add_le_add hn.1 hn.2
      _ = δ := ENNReal.add_halves δ

/-- **Main theorem, v3.** For the lagged pair (p = 0, unrestricted constant) built from
shocks that are independent, mean zero, with common variance σ² > 0 and finite fourth moment,
the Johansen r ≤ 1 statistic converges to (τ_μ limit)², assuming only:
* `hreg`  regularity of the sample moments on every path,
* `hA`    anti-concentration T / S_xx·d = O_p(1)  (a consequence of Donsker + ∫F² > 0),
* `hdf`   T κ_T − τ_T² →p 0  (T κ_T is the squared DF t-ratio up to o_p(1)),
* `hD`    the Donsker hypothesis for τ_T.
The former hypotheses `mu_lim`, `eta_lim` and `kappa_bdd` are now theorems. -/
theorem lagged_pair_p0_limit_v3 {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'}
    [IsProbabilityMeasure Q] (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    {tauT : ℕ → Ω → ℝ} {W : ℝ≥0 → Ω' → ℝ}
    (hreg : ∀ n ω, (momP0 ε k n ω).Regular) (hA : AntiConc P ε k)
    (hdf : TendstoInMeasure P
      (fun (n : ℕ) ω => (n : ℝ) * (momP0 ε k n ω).kappa - tauT n ω ^ 2) atTop 0)
    (hD : DonskerDF P Q tauT W)
    (hLR : ∀ n, AEMeasurable (lrLagged (momP0 ε k) (fun n => (n : ℝ)) n) P) :
    TendstoInDistribution (lrLagged (momP0 ε k) (fun n => (n : ℝ))) atTop (johansenLimit W)
        (fun _ => P) Q ∧
      (∀ ω, johansenLimit W ω = tauLimit W ω ^ 2) ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) :=
  lagged_pair_p0_limit H hs hk
    ⟨hreg, fun n => Nat.cast_nonneg n, eta_lim_p0 H hs hk hA, kappa_bdd_p0 H hs hk hreg hA, hdf⟩
    hD hLR

end Shocks
end LaggedJohansen
