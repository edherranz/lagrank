/-
Tier 5: from Donsker's theorem to the moments of the lagged pair.

Shocks as in `IIDShocks`, now also identically distributed; σ = √σ². The standardised shocks
ε/σ satisfy the hypotheses of Donsker's invariance principle (ATLAS,
`MathlibExt.Probability.DonskerWanted.donsker_invariance_principle`), so the polygonal path
`Spath n` of the standardised walk converges in distribution, in C([0,1]), to Brownian motion.

Everything the lagged-series statistic needs is a functional of that one path, up to o_p(1):
* `u_sub_tendsto`:  S₀ₓ-numerator  h₀/σ² = Nfun(Spath) + o_p(1)   (Nfun = (a²−1)/2 − a∫f, the
  Itô-formula form of ∫F dW; the identity Σ ε_t X_t = (X_T² − Σ ε_t²)/2 is `sum_eps_walk`);
* `den_sub_tendsto`: S_xx·d/(Tσ²) = Dfun(Spath) + o_p(1)          (Dfun = ∫f² − (∫f)²);
* `num_sub_tendsto`, `ratio_tendsto`: the explicit κ-ratio equals Gfun(Spath) + o_p(1).
No Itô integral is used: the Riemann sums are compared with the path integrals directly
(`PathFn.I_riemann`, `PathFn.J_riemann`).
-/
import Mathlib
import LaggedJohansen.OpCalc
import LaggedJohansen.PathFunctional

open MeasureTheory Filter ProbabilityTheory Topology Finset
open MathlibExt.Probability.DonskerWanted
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

open PathFn

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-! ## Small helpers -/

theorem forall_fin3 {p : Fin 3 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) : ∀ i, p i := by
  intro i; fin_cases i <;> assumption

theorem forall_fin4 {p : Fin 4 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) (h3 : p 3) :
    ∀ i, p i := by
  intro i; fin_cases i <;> assumption

theorem forall_fin5 {p : Fin 5 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) (h3 : p 3) (h4 : p 4) :
    ∀ i, p i := by
  intro i; fin_cases i <;> assumption

theorem tendstoInMeasure_zero_fun :
    TendstoInMeasure P (fun (_ : ℕ) (_ : Ω) => (0 : ℝ)) atTop 0 :=
  tendstoInMeasure_zero_of_eq_off (bad := fun _ => ∅) (by simp) fun _ _ _ => rfl

theorem avg_congr {f g : ℕ → Ω → ℝ} (n : ℕ) (ω : Ω) (h : ∀ t, f t ω = g t ω) :
    avg f n ω = avg g n ω := by
  unfold avg; congr 1; exact Finset.sum_congr rfl fun t _ => h t

theorem avg_add (f g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    avg (fun t ω => f t ω + g t ω) n ω = avg f n ω + avg g n ω := by
  unfold avg; rw [Finset.sum_add_distrib, mul_add]

theorem avg_const_mul (c : ℝ) (f : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    avg (fun t ω => c * f t ω) n ω = c * avg f n ω := by
  unfold avg; rw [← Finset.mul_sum]; ring

/-! ## Standardised shocks and the polygonal path -/

/-- Standardised shocks ε/σ. -/
noncomputable def xs (ε : ℕ → Ω → ℝ) (σ2 : ℝ) (i : ℕ) (ω : Ω) : ℝ := (Real.sqrt σ2)⁻¹ * ε i ω

/-- The polygonal path of the standardised random walk, an element of C([0,1]). -/
noncomputable def Spath (ε : ℕ → Ω → ℝ) (σ2 : ℝ) (n : ℕ) (ω : Ω) : Path :=
  donskerProcess n (xs ε σ2) ω

/-- The scaling c_n = 1/(σ√n). -/
noncomputable def cn (σ2 : ℝ) (n : ℕ) : ℝ := (Real.sqrt σ2 * Real.sqrt n)⁻¹

theorem cn_nonneg (σ2 : ℝ) (n : ℕ) : 0 ≤ cn σ2 n :=
  inv_nonneg.2 (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

theorem cn_sq (hs : 0 < σ2) (n : ℕ) : cn σ2 n ^ 2 = (σ2 * n)⁻¹ := by
  unfold cn
  rw [inv_pow, mul_pow, Real.sq_sqrt hs.le, Real.sq_sqrt (Nat.cast_nonneg n)]

theorem sqrt_inv_tendsto : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹) atTop (𝓝 0) :=
  tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)

theorem cn_tendsto (σ2 : ℝ) : Tendsto (cn σ2) atTop (𝓝 0) := by
  have h := sqrt_inv_tendsto.const_mul (Real.sqrt σ2)⁻¹
  rw [mul_zero] at h
  refine h.congr fun n => ?_
  unfold cn; rw [mul_inv]

theorem cn_sq_tendsto (σ2 : ℝ) : Tendsto (fun n => cn σ2 n ^ 2) atTop (𝓝 0) := by
  have := (cn_tendsto σ2).pow 2
  simpa using this

/-- **Donsker's theorem for the shocks.** For i.i.d. shocks with mean 0 and variance σ² > 0 the
polygonal path of the standardised walk converges in distribution, in C([0,1]), to a Brownian
path. This is ATLAS's `donsker_invariance_principle` applied to ε/σ. -/
theorem donsker_shocks {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P)
    {W : ℝ≥0 → Ω' → ℝ} (hW : IsBrownianReal W Q) :
    ∃ Y : Ω' → Path, (∀ᵐ ω' ∂Q, ∀ t : Set.Icc (0 : ℝ) 1, Y ω' t = W (iccToNNReal t) ω') ∧
      TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q := by
  have hmeas : ∀ n, Measurable (xs ε σ2 n) := fun n => (H.meas n).const_mul _
  have hindep : iIndepFun (xs ε σ2) P :=
    H.indep.comp (fun _ x => (Real.sqrt σ2)⁻¹ * x) (fun _ => measurable_id.const_mul _)
  have hident : ∀ i, IdentDistrib (xs ε σ2 i) (xs ε σ2 0) P P := fun i =>
    (hid i).comp (measurable_id.const_mul (Real.sqrt σ2)⁻¹)
  have hL2 : MemLp (xs ε σ2 0) 2 P := (eps_memLp2 H 0).const_mul _
  have hint : Integrable (xs ε σ2 0) P := hL2.integrable one_le_two
  have hmean : P[xs ε σ2 0] = 0 := by
    show ∫ ω, (Real.sqrt σ2)⁻¹ * ε 0 ω ∂P = 0
    rw [integral_const_mul, H.mean0 0, mul_zero]
  have hvar : Var[xs ε σ2 0; P] = 1 := by
    rw [variance_of_integral_eq_zero (hmeas 0).aemeasurable hmean]
    show ∫ ω, ((Real.sqrt σ2)⁻¹ * ε 0 ω) ^ 2 ∂P = 1
    simp_rw [mul_pow]
    rw [integral_const_mul, H.var 0, inv_pow, Real.sq_sqrt hs.le, inv_mul_cancel₀ hs.ne']
  exact donsker_invariance_principle (xs ε σ2) hmeas hindep hident hint hL2 hmean hvar W hW

/-! ## Grid values of the path in terms of the walk -/

theorem sum_xs (t : ℕ) (ω : Ω) (n : ℕ) :
    (Real.sqrt n)⁻¹ * ∑ i ∈ range t, xs ε σ2 i ω = cn σ2 n * walk ε t ω := by
  simp only [xs, walk, cn, ← Finset.mul_sum, mul_inv]
  ring

theorem abs_xs (hs : 0 < σ2) (t : ℕ) (ω : Ω) (n : ℕ) :
    (Real.sqrt n)⁻¹ * |xs ε σ2 t ω| = cn σ2 n * |ε t ω| := by
  simp only [xs, cn, abs_mul, abs_of_pos (inv_pos.2 (Real.sqrt_pos.2 hs)), mul_inv]
  ring

theorem endv_Spath {n : ℕ} (hn : n ≠ 0) (ω : Ω) :
    endv (Spath ε σ2 n ω) = cn σ2 n * walk ε n ω := by
  unfold endv Spath
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  rw [donskerProcess_grid hn _ ω le_rfl one01 (by simp [one01, hn']), sum_xs]

theorem I_Spath_bound (hs : 0 < σ2) {n : ℕ} (hn : n ≠ 0) (ω : Ω) :
    |I (Spath ε σ2 n ω) - cn σ2 n * avg (walk ε) n ω|
      ≤ cn σ2 n * avg (fun t ω => |ε t ω|) n ω := by
  have h := I_riemann hn (xs ε σ2) ω
  simp only [sum_xs, abs_xs hs] at h
  have e1 : cn σ2 n * avg (walk ε) n ω = (n : ℝ)⁻¹ * ∑ t ∈ range n, cn σ2 n * walk ε t ω := by
    unfold avg; rw [← Finset.mul_sum]; ring
  have e2 : cn σ2 n * avg (fun t ω => |ε t ω|) n ω
      = (n : ℝ)⁻¹ * ∑ t ∈ range n, cn σ2 n * |ε t ω| := by
    unfold avg; rw [← Finset.mul_sum]; ring
  rw [e1, e2]
  exact h

theorem J_Spath_bound (hs : 0 < σ2) {n : ℕ} (hn : n ≠ 0) (ω : Ω) :
    |J (Spath ε σ2 n ω) - cn σ2 n ^ 2 * avg (fun t ω => walk ε t ω * walk ε t ω) n ω|
      ≤ cn σ2 n * avg (fun t ω => |ε t ω|) n ω * (2 * ‖Spath ε σ2 n ω‖) := by
  have h := J_riemann hn (xs ε σ2) ω
  simp only [sum_xs, abs_xs hs] at h
  have e1 : cn σ2 n ^ 2 * avg (fun t ω => walk ε t ω * walk ε t ω) n ω
      = (n : ℝ)⁻¹ * ∑ t ∈ range n, (cn σ2 n * walk ε t ω) ^ 2 := by
    unfold avg
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun t _ => by ring
  have e2 : cn σ2 n * avg (fun t ω => |ε t ω|) n ω * (2 * ‖Spath ε σ2 n ω‖)
      = (n : ℝ)⁻¹ * ∑ t ∈ range n, cn σ2 n * |ε t ω| * (2 * ‖Spath ε σ2 n ω‖) := by
    unfold avg
    simp only [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun t _ => by ring
  rw [e1, e2]
  exact h

theorem avg_abs_le (n : ℕ) (ω : Ω) :
    avg (fun t ω => |ε t ω|) n ω ≤ (1 + avg (fun t ω => e2 ε t ω * e2 ε t ω) n ω) / 2 := by
  simp only [avg, e2]
  have h1 : ∑ t ∈ range n, |ε t ω| ≤ ∑ t ∈ range n, (1 + ε t ω * ε t ω) / 2 :=
    Finset.sum_le_sum fun t _ => by nlinarith [sq_nonneg (|ε t ω| - 1), sq_abs (ε t ω)]
  have h2 : ∑ t ∈ range n, (1 + ε t ω * ε t ω) / 2
      = ((n : ℝ) + ∑ t ∈ range n, ε t ω * ε t ω) / 2 := by
    rw [← Finset.sum_div, Finset.sum_add_distrib]; simp
  have hn0 : (0 : ℝ) ≤ (n : ℝ)⁻¹ := by positivity
  have hn1 : (n : ℝ)⁻¹ * n ≤ 1 := by
    rcases Nat.eq_zero_or_pos n with h | h
    · simp [h]
    · rw [inv_mul_cancel₀ (Nat.cast_ne_zero.2 h.ne')]
  calc (n : ℝ)⁻¹ * ∑ t ∈ range n, |ε t ω|
      ≤ (n : ℝ)⁻¹ * (((n : ℝ) + ∑ t ∈ range n, ε t ω * ε t ω) / 2) := by
        rw [← h2]; exact mul_le_mul_of_nonneg_left h1 hn0
    _ = ((n : ℝ)⁻¹ * n + (n : ℝ)⁻¹ * ∑ t ∈ range n, ε t ω * ε t ω) / 2 := by ring
    _ ≤ (1 + (n : ℝ)⁻¹ * ∑ t ∈ range n, ε t ω * ε t ω) / 2 := by linarith

/-- The Riemann-error bound, as a statistic: c_n·(1 + mean ε²)/2 ≥ c_n·mean|ε|. -/
noncomputable def Rb (ε : ℕ → Ω → ℝ) (σ2 : ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  cn σ2 n * ((1 + avg (fun t ω => e2 ε t ω * e2 ε t ω) n ω) / 2)

theorem Rb_tendsto (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P (Rb ε σ2) atTop 0 := by
  refine tendsto_mul_of_bdd (cn_tendsto σ2) ?_
  have h2 : BddInProb P (fun n ω => avg (fun t ω => e2 ε t ω * e2 ε t ω) n ω) :=
    bddInProb_of_tendsto (muStats_tendsto H hk 2)
  have := bddInProb_const_mul (1 / 2 : ℝ) (bddInProb_add (bddInProb_const 1) h2)
  exact bddInProb_congr (fun n ω => by ring) this

/-! ## O_p(1) facts -/

theorem Dl_eq_sum (k n : ℕ) (ω : Ω) : Dl ε k n ω = ∑ j ∈ range k, ε (n + j) ω := by
  simp [Dl, walk, Finset.sum_range_add]

theorem eps_shift_bdd (H : IIDShocks P ε σ2 v4) (j : ℕ) :
    BddInProb P (fun n ω => ε (n + j) ω) :=
  bddInProb_of_sq _ (fun n => eps_memLp2 H (n + j)) (C := σ2)
    (Eventually.of_forall fun n => (H.var (n + j)).le)

theorem Dl_bdd (H : IIDShocks P ε σ2 v4) (k : ℕ) : BddInProb P (fun n ω => Dl ε k n ω) :=
  bddInProb_congr (fun n ω => (Dl_eq_sum k n ω).symm)
    (bddInProb_sum (range k) fun j _ => eps_shift_bdd H j)

theorem walk_fixed_bdd (H : IIDShocks P ε σ2 v4) (j : ℕ) :
    BddInProb P (fun (_ : ℕ) ω => walk ε j ω) :=
  bddInProb_of_sq _ (fun _ => (walk_memLp H j).mono_exponent (by norm_num)) (C := j * σ2)
    (Eventually.of_forall fun _ => (walk_sq_integral H j).le)

theorem walkD_avg_eq (k n : ℕ) (ω : Ω) :
    avg (fun t ω => walk ε t ω * Dl ε k t ω) n ω
      = ∑ j ∈ range k, (n : ℝ)⁻¹ * ∑ t ∈ range n, ε (t + j) ω * walk ε (t + 0) ω := by
  unfold avg
  simp_rw [Dl_eq_sum, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun t _ => by rw [add_zero]; ring

theorem walkD_bdd (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    BddInProb P (fun n ω => avg (fun t ω => walk ε t ω * Dl ε k t ω) n ω) :=
  bddInProb_congr (fun n ω => (walkD_avg_eq k n ω).symm)
    (bddInProb_sum (range k) fun j _ => walk_cross_bdd H j 0)

theorem Sdd_inv_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => ((momP0 ε k n ω).Sdd)⁻¹) :=
  bddInProb_congr (fun n ω => by rw [(momP0_fields k n ω).1]) (inv_dd_bdd H hs hk)

section WithPath

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- Continuous functionals of the path are O_p(1). -/
theorem bdd_of_cont (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    {g : Path → ℝ} (hg : Continuous g) : BddInProb P (fun n ω => g (Spath ε σ2 n ω)) := by
  have h : TendstoInDistribution (fun n => g ∘ Spath ε σ2 n) atTop (g ∘ Y) (fun _ => P) Q :=
    hD.continuous_comp (g := g) hg
  exact bddInProb_of_tendstoInDistribution h

/-- The denominator functional is anti-concentrated: ∫F² > 0 a.s. in the limit. -/
theorem antiConc_Dfun (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) : AntiConcSeq P (fun n ω => Dfun (Spath ε σ2 n ω)) := by
  have h : TendstoInDistribution (fun n => Dfun ∘ Spath ε σ2 n) atTop (Dfun ∘ Y) (fun _ => P) Q :=
    hD.continuous_comp (g := Dfun) continuous_Dfun
  exact antiConc_of_tendstoInDistribution h hpos

end WithPath

/-! ## o_p(1) facts -/

theorem ob_tendsto (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    TendstoInMeasure P (fun n ω => cn σ2 n * walk ε (n + k) ω - endv (Spath ε σ2 n ω))
      atTop 0 := by
  refine tendstoInMeasure_congr' ?_ (tendsto_mul_of_bdd (cn_tendsto σ2) (Dl_bdd H k))
  filter_upwards [eventually_ne_atTop 0] with n hn ω
  rw [endv_Spath hn]; unfold Dl; ring

theorem ov_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P
      (fun n ω => avg (fun t ω => e1 ε k t ω * e1 ε k t ω) n ω / σ2 - 1) atTop 0 := by
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_const_mul σ2⁻¹ (muStats_tendsto H hk 0))
  show σ2⁻¹ * (avg (fun t ω => e1 ε k t ω * e1 ε k t ω) n ω - σ2) = _
  have hσ : σ2 ≠ 0 := hs.ne'
  field_simp

theorem om_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P (fun n ω => cn σ2 n * avg (Xl ε k) n ω - I (Spath ε σ2 n ω))
      atTop 0 := by
  have hDb : BddInProb P (fun n ω => avg (Dl ε k) n ω) :=
    bddInProb_of_tendsto (muStats_tendsto H hk 8)
  have h1 : TendstoInMeasure P (fun n ω => cn σ2 n * avg (Dl ε k) n ω) atTop 0 :=
    tendsto_mul_of_bdd (cn_tendsto σ2) hDb
  have h2 : TendstoInMeasure P
      (fun n ω => cn σ2 n * avg (walk ε) n ω - I (Spath ε σ2 n ω)) atTop 0 := by
    refine tendstoInMeasure_of_abs_le ?_ (Rb_tendsto H hk)
    filter_upwards [eventually_ne_atTop 0] with n hn ω
    rw [abs_sub_comm]
    exact (I_Spath_bound hs hn ω).trans
      (mul_le_mul_of_nonneg_left (avg_abs_le n ω) (cn_nonneg _ _))
  refine tendstoInMeasure_congr (fun n ω => ?_) (tendstoInMeasure_add h1 h2)
  have : avg (Xl ε k) n ω = avg (walk ε) n ω + avg (Dl ε k) n ω := by
    rw [← avg_add (walk ε) (Dl ε k)]
    exact avg_congr n ω fun t => by simp only [Xl, Dl]; ring
  rw [this]; ring

theorem oz_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P
      (fun n ω => (momP0 ε k n ω).Sxd ^ 2 / (momP0 ε k n ω).Sdd / (n * σ2)) atTop 0 := by
  have hx : BddInProb P (fun n ω => (momP0 ε k n ω).Sxd) := Sxd_bdd H k
  have hb : BddInProb P (fun n ω => σ2⁻¹ *
      ((momP0 ε k n ω).Sxd * (momP0 ε k n ω).Sxd * ((momP0 ε k n ω).Sdd)⁻¹)) :=
    bddInProb_const_mul _ (bddInProb_mul (bddInProb_mul hx hx) (Sdd_inv_bdd H hs hk))
  refine tendstoInMeasure_congr (fun n ω => ?_) (tendsto_div_n_of_bdd hb)
  simp only [div_eq_mul_inv, mul_inv]
  ring

section WithPath

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

theorem oq_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P
      (fun n ω => cn σ2 n ^ 2 * avg (fun t ω => Xl ε k t ω * Xl ε k t ω) n ω
        - J (Spath ε σ2 n ω)) atTop 0 := by
  have hDD : BddInProb P (fun n ω => avg (fun t ω => Dl ε k t ω * Dl ε k t ω) n ω) :=
    bddInProb_of_tendsto (muStats_tendsto H hk 5)
  have h1 : TendstoInMeasure P (fun n ω => cn σ2 n ^ 2 *
      (2 * avg (fun t ω => walk ε t ω * Dl ε k t ω) n ω
        + avg (fun t ω => Dl ε k t ω * Dl ε k t ω) n ω)) atTop 0 :=
    tendsto_mul_of_bdd (cn_sq_tendsto σ2)
      (bddInProb_add (bddInProb_const_mul 2 (walkD_bdd H k)) hDD)
  have hnorm : BddInProb P (fun n ω => 2 * ‖Spath ε σ2 n ω‖) :=
    bddInProb_const_mul 2 (bdd_of_cont (g := fun f : Path => ‖f‖) hD continuous_norm)
  have h2 : TendstoInMeasure P
      (fun n ω => cn σ2 n ^ 2 * avg (fun t ω => walk ε t ω * walk ε t ω) n ω
        - J (Spath ε σ2 n ω)) atTop 0 := by
    refine tendstoInMeasure_of_abs_le ?_ (tendstoInMeasure_mul_bdd (Rb_tendsto H hk) hnorm)
    filter_upwards [eventually_ne_atTop 0] with n hn ω
    rw [abs_sub_comm]
    refine (J_Spath_bound hs hn ω).trans ?_
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (avg_abs_le n ω) (cn_nonneg _ _)) (by positivity)
  refine tendstoInMeasure_congr (fun n ω => ?_) (tendstoInMeasure_add h1 h2)
  have : avg (fun t ω => Xl ε k t ω * Xl ε k t ω) n ω
      = avg (fun t ω => walk ε t ω * walk ε t ω) n ω
        + (2 * avg (fun t ω => walk ε t ω * Dl ε k t ω) n ω
          + avg (fun t ω => Dl ε k t ω * Dl ε k t ω) n ω) := by
    rw [← avg_const_mul 2 (fun t ω => walk ε t ω * Dl ε k t ω),
      ← avg_add (fun t ω => 2 * (walk ε t ω * Dl ε k t ω)) (fun t ω => Dl ε k t ω * Dl ε k t ω),
      ← avg_add (fun t ω => walk ε t ω * walk ε t ω)
        (fun t ω => 2 * (walk ε t ω * Dl ε k t ω) + Dl ε k t ω * Dl ε k t ω)]
    exact avg_congr n ω fun t => by simp only [Xl, Dl]; ring
  rw [this]; ring

end WithPath

/-! ## The numerator h₀ = S₀ₓ: Σ ε_t X_t = (X_T² − Σ ε_t²)/2 -/

theorem walk_succ_shift (k n : ℕ) (ω : Ω) :
    walk ε (n + 1 + k) ω = walk ε (n + k) ω + ε (n + k) ω := by
  rw [show n + 1 + k = (n + k) + 1 by ring]
  simp [walk, Finset.sum_range_succ]

theorem sum_eps_shift (k n : ℕ) (ω : Ω) :
    ∑ t ∈ range n, ε (t + k) ω = walk ε (n + k) ω - walk ε k ω := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih, walk_succ_shift]; ring

/-- The discrete Itô formula: 2 Σ ε_t X_t = X_end² − X_start² − Σ ε_t². -/
theorem sum_eps_walk (k n : ℕ) (ω : Ω) :
    2 * ∑ t ∈ range n, ε (t + k) ω * walk ε (t + k) ω
      = walk ε (n + k) ω ^ 2 - walk ε k ω ^ 2 - ∑ t ∈ range n, ε (t + k) ω ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, mul_add, ih, walk_succ_shift]; ring

/-- (a,c,v,m) ↦ (a² − c²)/2 − v/2 − (a − c)·m. -/
noncomputable def F4 (p : Fin 4 → ℝ) : ℝ := (p 0 ^ 2 - p 1 ^ 2) / 2 - p 2 / 2 - (p 0 - p 1) * p 3

theorem continuous_F4 : Continuous F4 := by unfold F4; fun_prop

theorem u_eq (hs : 0 < σ2) (k : ℕ) {n : ℕ} (hn : n ≠ 0) (ω : Ω) :
    dm (e1 ε k) (Xl ε k) n ω / σ2
      = ((cn σ2 n * walk ε (n + k) ω) ^ 2 - (cn σ2 n * walk ε k ω) ^ 2) / 2
        - (avg (fun t ω => e1 ε k t ω * e1 ε k t ω) n ω / σ2) / 2
        - (cn σ2 n * walk ε (n + k) ω - cn σ2 n * walk ε k ω)
          * (cn σ2 n * avg (Xl ε k) n ω) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  have hσ : σ2 ≠ 0 := hs.ne'
  have hc' : cn σ2 n ^ 2 = (σ2 * n)⁻¹ := cn_sq hs n
  have h1 := sum_eps_walk (ε := ε) k n ω
  have h2 := sum_eps_shift (ε := ε) k n ω
  have hA : avg (fun t ω => e1 ε k t ω * Xl ε k t ω) n ω
      = (n : ℝ)⁻¹ * ((walk ε (n + k) ω ^ 2 - walk ε k ω ^ 2
          - ∑ t ∈ range n, ε (t + k) ω ^ 2) / 2) := by
    simp only [avg, e1, Xl]; rw [← h1]; ring
  have hB : avg (e1 ε k) n ω = (n : ℝ)⁻¹ * (walk ε (n + k) ω - walk ε k ω) := by
    simp only [avg, e1]; rw [h2]
  have hC : avg (fun t ω => e1 ε k t ω * e1 ε k t ω) n ω
      = (n : ℝ)⁻¹ * ∑ t ∈ range n, ε (t + k) ω ^ 2 := by
    simp only [avg, e1]; congr 1; exact Finset.sum_congr rfl fun t _ => by ring
  unfold dm
  rw [hA, hB, hC]
  generalize cn σ2 n = c at hc' ⊢
  generalize walk ε (n + k) ω = A
  generalize walk ε k ω = B
  generalize ∑ t ∈ range n, ε (t + k) ω ^ 2 = S2
  generalize avg (Xl ε k) n ω = Xb
  have e : ((c * A) ^ 2 - (c * B) ^ 2) / 2 - ((n : ℝ)⁻¹ * S2 / σ2) / 2
        - (c * A - c * B) * (c * Xb)
      = c ^ 2 * ((A ^ 2 - B ^ 2) / 2 - (A - B) * Xb) - ((n : ℝ)⁻¹ * S2 / σ2) / 2 := by ring
  rw [e, hc']
  field_simp
  ring

section WithPath

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- **The numerator.** h₀/σ² = Nfun(path) + o_p(1): the sample S₀ₓ moment is the Itô-formula
functional (a² − 1)/2 − a·∫f of the polygonal path, up to o_p(1). -/
theorem u_sub_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P
      (fun n ω => dm (e1 ε k) (Xl ε k) n ω / σ2 - Nfun (Spath ε σ2 n ω)) atTop 0 := by
  have hP := tendstoInMeasure_comp_perturb (P := P)
    ![fun n ω => endv (Spath ε σ2 n ω), fun _ _ => 0, fun _ _ => 1,
      fun n ω => I (Spath ε σ2 n ω)]
    ![fun n ω => cn σ2 n * walk ε (n + k) ω, fun n ω => cn σ2 n * walk ε k ω,
      fun n ω => avg (fun t ω => e1 ε k t ω * e1 ε k t ω) n ω / σ2,
      fun n ω => cn σ2 n * avg (Xl ε k) n ω]
    (forall_fin4 (bdd_of_cont (g := endv) hD continuous_endv) (bddInProb_const 0) (bddInProb_const 1)
      (bdd_of_cont (g := I) hD continuous_I))
    (forall_fin4 (ob_tendsto H k)
      (by simpa using tendsto_mul_of_bdd (cn_tendsto σ2) (walk_fixed_bdd H k))
      (ov_tendsto H hs hk) (om_tendsto H hs hk))
    F4 continuous_F4
  refine tendstoInMeasure_congr' ?_ hP
  filter_upwards [eventually_ne_atTop 0] with n hn ω
  rw [u_eq hs k hn ω]
  simp only [F4, Nfun, Matrix.cons_val]
  ring

/-! ## The denominator S_xx·d -/

/-- (q,m,z) ↦ q − m² − z. -/
def F3 (p : Fin 3 → ℝ) : ℝ := p 0 - p 1 ^ 2 - p 2

theorem continuous_F3 : Continuous F3 := by unfold F3; fun_prop

theorem den_eq (hs : 0 < σ2) (k n : ℕ) (ω : Ω) :
    (momP0 ε k n ω).Sxxd / (n * σ2)
      = cn σ2 n ^ 2 * avg (fun t ω => Xl ε k t ω * Xl ε k t ω) n ω
        - (cn σ2 n * avg (Xl ε k) n ω) ^ 2
        - (momP0 ε k n ω).Sxd ^ 2 / (momP0 ε k n ω).Sdd / (n * σ2) := by
  have hc := cn_sq hs n
  have hS : (momP0 ε k n ω).Sxx = avg (fun t ω => Xl ε k t ω * Xl ε k t ω) n ω
      - avg (Xl ε k) n ω * avg (Xl ε k) n ω := rfl
  unfold Reduction.Moments.Sxxd
  rw [hS, mul_pow, hc, mul_comm (n : ℝ) σ2]
  simp only [div_eq_mul_inv]
  ring

/-- **The denominator.** S_xx·d/(Tσ²) = Dfun(path) + o_p(1). -/
theorem den_sub_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P
      (fun n ω => (momP0 ε k n ω).Sxxd / (n * σ2) - Dfun (Spath ε σ2 n ω)) atTop 0 := by
  have hP := tendstoInMeasure_comp_perturb (P := P)
    ![fun n ω => J (Spath ε σ2 n ω), fun n ω => I (Spath ε σ2 n ω), fun _ _ => 0]
    ![fun n ω => cn σ2 n ^ 2 * avg (fun t ω => Xl ε k t ω * Xl ε k t ω) n ω,
      fun n ω => cn σ2 n * avg (Xl ε k) n ω,
      fun n ω => (momP0 ε k n ω).Sxd ^ 2 / (momP0 ε k n ω).Sdd / (n * σ2)]
    (forall_fin3 (bdd_of_cont (g := J) hD continuous_J) (bdd_of_cont (g := I) hD continuous_I)
      (bddInProb_const 0))
    (forall_fin3 (oq_tendsto H hs hk hD) (om_tendsto H hs hk)
      (by simpa using oz_tendsto H hs hk))
    F3 continuous_F3
  refine tendstoInMeasure_congr (fun n ω => ?_) hP
  rw [den_eq hs k n ω]
  simp only [F3, Dfun, Matrix.cons_val]
  ring

/-! ## The κ-ratio -/

/-- qn(g,g) = c·g₀² − 2b·g₀g₁ + a·g₁² as a function of the nine statistics. -/
def qnFun (v : Fin 9 → ℝ) : ℝ :=
  Fc v * Fg0 v * Fg0 v - Fb v * (Fg0 v * Fg1 v + Fg1 v * Fg0 v) + Fa v * Fg1 v * Fg1 v

theorem continuous_qnFun : Continuous qnFun := by unfold qnFun Fa Fb Fc Fg0 Fg1; fun_prop

theorem qnFun_limit (σ2 : ℝ) (k : ℕ) : qnFun (muLimits σ2 k) = σ2 ^ 3 := by
  simp [qnFun, Fa, Fb, Fc, Fg0, Fg1, muLimits]
  ring

/-- (u,h₁,g₀,g₁,ι) ↦ (g₀h₁ − g₁σ²u)²·ι/σ². -/
noncomputable def F5 (σ2 : ℝ) (p : Fin 5 → ℝ) : ℝ := (p 2 * p 1 - p 3 * (σ2 * p 0)) ^ 2 * p 4 / σ2

theorem continuous_F5 (σ2 : ℝ) : Continuous (F5 σ2) := by unfold F5; fun_prop

/-- The numerator of T·κ, in units of σ²: (g₀h₁ − g₁h₀)² / (qn(g,g)·σ²). -/
noncomputable def NumS (ε : ℕ → Ω → ℝ) (σ2 : ℝ) (k n : ℕ) (ω : Ω) : ℝ :=
  (Fg0 (fun i => muStats ε k i n ω) * dm (e2 ε) (Xl ε k) n ω
    - Fg1 (fun i => muStats ε k i n ω) * dm (e1 ε k) (Xl ε k) n ω) ^ 2
    * (qnFun (fun i => muStats ε k i n ω))⁻¹ / σ2

theorem num_sub_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P (fun n ω => NumS ε σ2 k n ω - Nfun (Spath ε σ2 n ω) ^ 2) atTop 0 := by
  have hg0 : TendstoInMeasure P (fun n ω => Fg0 (fun i => muStats ε k i n ω) - 0) atTop 0 := by
    have := stat_tendsto H hk Fg0 (by unfold Fg0; fun_prop)
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    simp [Fg0, muLimits]
  have hg1 : TendstoInMeasure P (fun n ω => Fg1 (fun i => muStats ε k i n ω) - σ2) atTop 0 := by
    have := stat_tendsto H hk Fg1 (by unfold Fg1; fun_prop)
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    simp [Fg1, muLimits]
  have hι : TendstoInMeasure P
      (fun n ω => (qnFun (fun i => muStats ε k i n ω))⁻¹ - (σ2 ^ 3)⁻¹) atTop 0 := by
    have := tendstoInMeasure_comp (muStats ε k) (muLimits σ2 k) (muStats_tendsto H hk)
      (fun v => (qnFun v)⁻¹)
      (continuous_qnFun.continuousAt.inv₀ (by rw [qnFun_limit]; positivity))
    refine tendstoInMeasure_congr (fun n ω => ?_) this
    simp only [qnFun_limit]
  have hP := tendstoInMeasure_comp_perturb (P := P)
    ![fun n ω => Nfun (Spath ε σ2 n ω), fun n ω => dm (e2 ε) (Xl ε k) n ω, fun _ _ => 0,
      fun _ _ => σ2, fun _ _ => (σ2 ^ 3)⁻¹]
    ![fun n ω => dm (e1 ε k) (Xl ε k) n ω / σ2, fun n ω => dm (e2 ε) (Xl ε k) n ω,
      fun n ω => Fg0 (fun i => muStats ε k i n ω), fun n ω => Fg1 (fun i => muStats ε k i n ω),
      fun n ω => (qnFun (fun i => muStats ε k i n ω))⁻¹]
    (forall_fin5 (bdd_of_cont (g := Nfun) hD continuous_Nfun) (h_bdd H k).2 (bddInProb_const 0)
      (bddInProb_const σ2) (bddInProb_const _))
    (forall_fin5 (u_sub_tendsto H hs hk hD) (by simpa using tendstoInMeasure_zero_fun (P := P))
      hg0 hg1 hι)
    (F5 σ2) (continuous_F5 σ2)
  refine tendstoInMeasure_congr (fun n ω => ?_) hP
  have hσ : σ2 ≠ 0 := hs.ne'
  simp only [F5, NumS, Matrix.cons_val]
  generalize (qnFun (fun i => muStats ε k i n ω))⁻¹ = ι
  field_simp
  ring

/-- **The κ-ratio is the path functional, up to o_p(1).** -/
theorem ratio_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    (hD : TendstoInDistribution (Spath ε σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P
      (fun n ω => NumS ε σ2 k n ω / ((momP0 ε k n ω).Sxxd / (n * σ2))
        - Gfun (Spath ε σ2 n ω)) atTop 0 :=
  ratio_approx (num_sub_tendsto H hs hk hD) (den_sub_tendsto H hs hk hD)
    (bdd_of_cont (g := fun f : Path => Nfun f ^ 2) hD (continuous_Nfun.pow 2)) (antiConc_Dfun hD hpos)

end WithPath

end Shocks
end LaggedJohansen
