/-
Tier 6: one lagged difference (p = 1).

Johansen's procedure for the lagged pair Z_s = (X_s, X_{s−k}) with an unrestricted constant and
ONE lagged difference: regress ΔZ_s and Z_{s−1} on (1, ΔZ_{s−1}), and solve the eigenproblem for
the residual moment matrices. In terms of the shocks (X_n = ε₀ + ⋯ + ε_{n−1}), for the
observation s = t + k + 2, t < T:
  ΔZ_s      = (ε_{t+k+1}, ε_{t+1})        = (e1 ε⁺ k, e2 ε⁺)   with ε⁺_i = ε_{i+1}  (`shiftE`)
  ΔZ_{s−1}  = (ε_{t+k},   ε_t)            = (e1 ε k,  e2 ε)    (the lagged differences)
  Z_{s−1}   = (X_{t+k+1}, X_{t+1}),  rotated to  D = X_{t+k+1} − X_{t+1} = Dl ε⁺ k  and
              X = X_{t+k+1} = `X1 ε k`.
By Frisch–Waugh the residual moments are the demeaned moments minus the part explained by the
two lagged differences: `pm f g = dm f g − S_fw S_ww⁻¹ S_wg`. `momP1` is the resulting Johansen
moment system. (`scripts/fidelity_check.py` checks that it reproduces a textbook Johansen
computation, and statsmodels' `coint_johansen(det_order=0, k_ar_diff=1)`, to 1e-13.)

Proved here (no `sorry`), for i.i.d. shocks with mean 0, variance σ² > 0, finite fourth moment,
and lag k ≥ 2 (one lagged difference needs k ≥ 2: for k = 1 the regressors are collinear):
* `pairLimitData_p1`: the moment system satisfies `PairLimitData` with d = k − 1, relative to
  the polygonal path of ε⁺. In particular the first eigenvalue tends to 1/(k − 1);
* `lagged_pair_p1_limit`: LR_T →d A·B⁻¹·A = τ², and LR_T − τ_T² →p 0, where τ_T is the
  Dickey–Fuller t-ratio with a constant on the same sample;
* `lagged_series_p1_squared_dickey_fuller_exists`: the same with the Brownian motion constructed.
-/
import Mathlib
import MathlibExt.Probability.BrownianMotionExistence
import LaggedJohansen.AbstractLimit

open MeasureTheory Filter ProbabilityTheory Topology Finset
open MathlibExt.Probability.DonskerWanted
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

open PathFn

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

theorem forall_fin8 {p : Fin 8 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) (h3 : p 3) (h4 : p 4)
    (h5 : p 5) (h6 : p 6) (h7 : p 7) : ∀ i, p i := by
  intro i; fin_cases i <;> assumption

/-! ## The shifted shocks -/

/-- The shocks from period 1 on: ε⁺_i = ε_{i+1}. -/
def shiftE (ε : ℕ → Ω → ℝ) (i : ℕ) (ω : Ω) : ℝ := ε (i + 1) ω

theorem IIDShocks.shift (H : IIDShocks P ε σ2 v4) : IIDShocks P (shiftE ε) σ2 v4 where
  meas i := H.meas (i + 1)
  indep := H.indep.precomp (g := fun i : ℕ => i + 1) (add_left_injective 1)
  memLp4 i := H.memLp4 (i + 1)
  mean0 i := H.mean0 (i + 1)
  var i := H.var (i + 1)
  var4 i := H.var4 (i + 1)

theorem ident_shift (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) (i : ℕ) :
    IdentDistrib (shiftE ε i) (shiftE ε 0) P P :=
  (hid (i + 1)).trans (hid 1).symm

theorem walk_shift (n : ℕ) (ω : Ω) : walk ε (n + 1) ω = ε 0 ω + walk (shiftE ε) n ω := by
  simp only [walk, shiftE]
  rw [Finset.sum_range_succ', add_comm]

/-- The lagged level X_{t+k+1} of the observed walk. -/
def X1 (ε : ℕ → Ω → ℝ) (k t : ℕ) (ω : Ω) : ℝ := walk ε (t + k + 1) ω

theorem X1_eq_shift (k : ℕ) : X1 ε k = fun t ω => ε 0 ω + Xl (shiftE ε) k t ω := by
  funext t ω; exact walk_shift (t + k) ω

theorem X1_eq_add (k : ℕ) : X1 ε k = fun t ω => Xl ε k t ω + e1 ε k t ω := by
  funext t ω
  simp only [X1, Xl, e1, walk]
  rw [Finset.sum_range_succ]

/-- The stationary direction is the level difference X_{t+k+1} − X_{t+1}. -/
theorem Dl_shift_apply (k t : ℕ) (ω : Ω) :
    Dl (shiftE ε) k t ω = walk ε (t + k + 1) ω - walk ε (t + 1) ω := by
  simp only [Dl]
  rw [walk_shift, walk_shift]
  ring

theorem Dl_shift_sum (k : ℕ) :
    Dl (shiftE ε) k = fun t ω => ∑ j ∈ range k, e1 ε (j + 1) t ω := by
  funext t ω; exact Dl_eq_sum k t ω

/-! ## Algebra of the demeaned moments -/

theorem dm_comm (f g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : dm f g n ω = dm g f n ω := by
  simp only [dm]
  rw [mul_comm (avg f n ω), avg_congr (f := fun t ω => f t ω * g t ω)
    (g := fun t ω => g t ω * f t ω) n ω fun t => mul_comm _ _]

theorem dm_add_left (f1 f2 g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    dm (fun t ω => f1 t ω + f2 t ω) g n ω = dm f1 g n ω + dm f2 g n ω := by
  simp only [dm]
  have h1 : avg (fun t ω => (f1 t ω + f2 t ω) * g t ω) n ω
      = avg (fun t ω => f1 t ω * g t ω) n ω + avg (fun t ω => f2 t ω * g t ω) n ω := by
    rw [← avg_add (fun t ω => f1 t ω * g t ω) (fun t ω => f2 t ω * g t ω)]
    exact avg_congr n ω fun t => by ring
  rw [h1, avg_add f1 f2]
  ring

theorem dm_sum_left {ι : Type*} (s : Finset ι) (f : ι → ℕ → Ω → ℝ) (g : ℕ → Ω → ℝ) (n : ℕ)
    (ω : Ω) : dm (fun t ω => ∑ j ∈ s, f j t ω) g n ω = ∑ j ∈ s, dm (f j) g n ω := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [dm, avg]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, ← ih, ← dm_add_left]
    congr 1
    funext t ω
    rw [Finset.sum_insert ha]

/-- Adding a constant (in t) to one argument does not change a demeaned moment. -/
theorem dm_add_const_right (f g : ℕ → Ω → ℝ) (c : Ω → ℝ) (n : ℕ) (ω : Ω) :
    dm f (fun t ω => c ω + g t ω) n ω = dm f g n ω := by
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h; simp [dm, avg]
  · have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 h.ne'
    have e1' : ∑ t ∈ range n, f t ω * (c ω + g t ω)
        = c ω * ∑ t ∈ range n, f t ω + ∑ t ∈ range n, f t ω * g t ω := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun t _ => by ring
    have e2' : ∑ t ∈ range n, (c ω + g t ω) = n * c ω + ∑ t ∈ range n, g t ω := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    simp only [dm, avg]
    rw [e1', e2']
    field_simp
    ring

theorem dm_add_const_left (f g : ℕ → Ω → ℝ) (c : Ω → ℝ) (n : ℕ) (ω : Ω) :
    dm (fun t ω => c ω + f t ω) g n ω = dm f g n ω := by
  rw [dm_comm, dm_add_const_right, dm_comm]

theorem dm_X1_right (k : ℕ) (f : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    dm f (X1 ε k) n ω = dm f (Xl (shiftE ε) k) n ω := by
  rw [X1_eq_shift, dm_add_const_right]

theorem dm_X1_left (k : ℕ) (g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    dm (X1 ε k) g n ω = dm (Xl (shiftE ε) k) g n ω := by
  rw [X1_eq_shift, dm_add_const_left]

theorem dm_X1_X1 (k n : ℕ) (ω : Ω) :
    dm (X1 ε k) (X1 ε k) n ω = dm (Xl (shiftE ε) k) (Xl (shiftE ε) k) n ω := by
  rw [dm_X1_right, dm_X1_left]

/-! ## Laws of large numbers for single shocks -/

theorem avg_e1_tendsto (H : IIDShocks P ε σ2 v4) (i : ℕ) :
    TendstoInMeasure P (fun n ω => avg (e1 ε i) n ω) atTop 0 := by
  have h := window_mean H (i + 1) (cE1 i)
  rw [win_e1 i] at h
  exact h

theorem dm_e1_e1 (H : IIDShocks P ε σ2 v4) (i j : ℕ) :
    TendstoInMeasure P
      (fun n ω => dm (e1 ε i) (e1 ε j) n ω - σ2 * (if i = j then 1 else 0)) atTop 0 := by
  have h1 := lagProd_lln H i j
  have h2 := tendstoInMeasure_mul_bdd (avg_e1_tendsto H i)
    (bddInProb_of_tendsto (f := fun n ω => avg (e1 ε j) n ω) (m := 0)
      (by simpa using avg_e1_tendsto H j))
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_add h1 (tendstoInMeasure_const_mul (-1) h2))
  simp only [dm, avg, e1]
  ring

theorem dm_e1_ne (H : IIDShocks P ε σ2 v4) {i j : ℕ} (hij : i ≠ j) :
    TendstoInMeasure P (fun n ω => dm (e1 ε i) (e1 ε j) n ω) atTop 0 := by
  have h := dm_e1_e1 H i j
  rw [if_neg hij, mul_zero] at h
  simpa using h

/-- S_Dw for a single lagged shock: the window D = ε_{t+1} + ⋯ + ε_{t+k} against ε_{t+i}. -/
theorem dm_D_e1 (H : IIDShocks P ε σ2 v4) (k i : ℕ) :
    TendstoInMeasure P (fun n ω => dm (Dl (shiftE ε) k) (e1 ε i) n ω
      - σ2 * ∑ j ∈ range k, (if j + 1 = i then (1 : ℝ) else 0)) atTop 0 := by
  have h := tendstoInMeasure_sum (P := P) (range k) (fun j _ => dm_e1_e1 H (j + 1) i)
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [Dl_shift_sum, dm_sum_left, Finset.mul_sum, ← Finset.sum_sub_distrib]

theorem Dw1 (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P (fun n ω => dm (Dl (shiftE ε) k) (e1 ε k) n ω - σ2) atTop 0 := by
  have h := dm_D_e1 H k k
  have hsum : ∑ j ∈ range k, (if j + 1 = k then (1 : ℝ) else 0) = 1 := by
    obtain ⟨m, rfl⟩ : ∃ m, k = m + 1 := ⟨k - 1, by omega⟩
    rw [Finset.sum_range_succ, if_pos rfl, Finset.sum_eq_zero, zero_add]
    intro j hj
    exact if_neg (by have := Finset.mem_range.1 hj; omega)
  rw [hsum, mul_one] at h
  exact h

theorem Dw2 (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    TendstoInMeasure P (fun n ω => dm (Dl (shiftE ε) k) (e2 ε) n ω) atTop 0 := by
  have h := dm_D_e1 H k 0
  have hsum : ∑ j ∈ range k, (if j + 1 = 0 then (1 : ℝ) else 0) = 0 :=
    Finset.sum_eq_zero fun j _ => if_neg (by omega)
  rw [hsum, mul_zero] at h
  have h' : TendstoInMeasure P (fun n ω => dm (Dl (shiftE ε) k) (e1 ε 0) n ω) atTop 0 := by
    simpa using h
  exact h'

/-- The six stationary limits of the p = 0 system, in `dm` form. -/
theorem stat6_p0 (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P (fun n ω => dm (e1 ε k) (e1 ε k) n ω - σ2) atTop 0 ∧
    TendstoInMeasure P (fun n ω => dm (e1 ε k) (e2 ε) n ω - 0) atTop 0 ∧
    TendstoInMeasure P (fun n ω => dm (e2 ε) (e2 ε) n ω - σ2) atTop 0 ∧
    TendstoInMeasure P (fun n ω => dm (e1 ε k) (Dl ε k) n ω - 0) atTop 0 ∧
    TendstoInMeasure P (fun n ω => dm (e2 ε) (Dl ε k) n ω - σ2) atTop 0 ∧
    TendstoInMeasure P (fun n ω => dm (Dl ε k) (Dl ε k) n ω - k * σ2) atTop 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := stat_tendsto H hk Fa (by unfold Fa; fun_prop)
    have e : Fa (muLimits σ2 k) = σ2 := by simp [Fa, muLimits]
    rw [e] at h; exact h
  · have h := stat_tendsto H hk Fb (by unfold Fb; fun_prop)
    have e : Fb (muLimits σ2 k) = 0 := by simp [Fb, muLimits]
    rw [e] at h; exact h
  · have h := stat_tendsto H hk Fc (by unfold Fc; fun_prop)
    have e : Fc (muLimits σ2 k) = σ2 := by simp [Fc, muLimits]
    rw [e] at h; exact h
  · have h := stat_tendsto H hk Fg0 (by unfold Fg0; fun_prop)
    have e : Fg0 (muLimits σ2 k) = 0 := by simp [Fg0, muLimits]
    rw [e] at h; exact h
  · have h := stat_tendsto H hk Fg1 (by unfold Fg1; fun_prop)
    have e : Fg1 (muLimits σ2 k) = σ2 := by simp [Fg1, muLimits]
    rw [e] at h; exact h
  · have h := stat_tendsto H hk Fdd (by unfold Fdd; fun_prop)
    have e : Fdd (muLimits σ2 k) = k * σ2 := by simp [Fdd, muLimits]
    rw [e] at h; exact h

/-! ## Partialling out the lagged differences -/

/-- The part of S_fg explained by the two lagged differences: S_fw S_ww⁻¹ S_wg. -/
noncomputable def Qw (ε : ℕ → Ω → ℝ) (k : ℕ) (f g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  Reduction.Two.Q (dm (e1 ε k) (e1 ε k) n ω) (dm (e1 ε k) (e2 ε) n ω) (dm (e2 ε) (e2 ε) n ω)
    ![dm f (e1 ε k) n ω, dm f (e2 ε) n ω] ![dm g (e1 ε k) n ω, dm g (e2 ε) n ω]

/-- Residual moment after regressing on a constant and the two lagged differences
(Frisch–Waugh): S_fg − S_fw S_ww⁻¹ S_wg. -/
noncomputable def pm (ε : ℕ → Ω → ℝ) (k : ℕ) (f g : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  dm f g n ω - Qw ε k f g n ω

theorem Qw_bdd (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    {f g : ℕ → Ω → ℝ}
    (hf0 : BddInProb P (fun n ω => dm f (e1 ε k) n ω))
    (hf1 : BddInProb P (fun n ω => dm f (e2 ε) n ω))
    (hg0 : BddInProb P (fun n ω => dm g (e1 ε k) n ω))
    (hg1 : BddInProb P (fun n ω => dm g (e2 ε) n ω)) :
    BddInProb P (fun n ω => Qw ε k f g n ω) := by
  obtain ⟨ba, bb, bc, -, -⟩ := bdd_F H hk
  have h := bdd_Q ba bb bc hf0 hf1 hg0 hg1 (inv_det_bdd H hs hk)
  refine bddInProb_congr (fun n ω => ?_) h
  show (dm (e2 ε) (e2 ε) n ω * dm f (e1 ε k) n ω * dm g (e1 ε k) n ω
      - dm (e1 ε k) (e2 ε) n ω
        * (dm f (e1 ε k) n ω * dm g (e2 ε) n ω + dm f (e2 ε) n ω * dm g (e1 ε k) n ω)
      + dm (e1 ε k) (e1 ε k) n ω * dm f (e2 ε) n ω * dm g (e2 ε) n ω)
      * (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)⁻¹ = _
  simp only [Qw, Reduction.Two.Q, Matrix.cons_val, div_eq_mul_inv]

theorem Qw_small (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    {f g : ℕ → Ω → ℝ}
    (hf0 : TendstoInMeasure P (fun n ω => dm f (e1 ε k) n ω) atTop 0)
    (hf1 : TendstoInMeasure P (fun n ω => dm f (e2 ε) n ω) atTop 0)
    (hg0 : BddInProb P (fun n ω => dm g (e1 ε k) n ω))
    (hg1 : BddInProb P (fun n ω => dm g (e2 ε) n ω)) :
    TendstoInMeasure P (fun n ω => Qw ε k f g n ω) atTop 0 := by
  obtain ⟨ba, bb, bc, -, -⟩ := bdd_F H hk
  have bi := inv_det_bdd H hs hk
  have t1 := tendstoInMeasure_mul_bdd hf0 (bddInProb_mul (bddInProb_mul bc hg0) bi)
  have t2 := tendstoInMeasure_mul_bdd hf0 (bddInProb_mul (bddInProb_mul bb hg1) bi)
  have t3 := tendstoInMeasure_mul_bdd hf1 (bddInProb_mul (bddInProb_mul bb hg0) bi)
  have t4 := tendstoInMeasure_mul_bdd hf1 (bddInProb_mul (bddInProb_mul ba hg1) bi)
  have h := tendstoInMeasure_add
    (tendstoInMeasure_add t1 (tendstoInMeasure_const_mul (-1) t2))
    (tendstoInMeasure_add (tendstoInMeasure_const_mul (-1) t3) t4)
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  show dm f (e1 ε k) n ω * (dm (e2 ε) (e2 ε) n ω * dm g (e1 ε k) n ω
        * (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)⁻¹)
      + -1 * (dm f (e1 ε k) n ω * (dm (e1 ε k) (e2 ε) n ω * dm g (e2 ε) n ω
        * (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)⁻¹))
      + (-1 * (dm f (e2 ε) n ω * (dm (e1 ε k) (e2 ε) n ω * dm g (e1 ε k) n ω
        * (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)⁻¹))
      + dm f (e2 ε) n ω * (dm (e1 ε k) (e1 ε k) n ω * dm g (e2 ε) n ω
        * (dm (e1 ε k) (e1 ε k) n ω * dm (e2 ε) (e2 ε) n ω - dm (e1 ε k) (e2 ε) n ω ^ 2)⁻¹))
      = _
  simp only [Qw, Reduction.Two.Q, Matrix.cons_val, div_eq_mul_inv]
  ring

def pmNum (v : Fin 8 → ℝ) : ℝ := v 3 * v 4 * v 6 - v 2 * (v 4 * v 7 + v 5 * v 6) + v 1 * v 5 * v 7

def pmDen (v : Fin 8 → ℝ) : ℝ := v 1 * v 3 - v 2 ^ 2

theorem continuous_pmNum : Continuous pmNum := by unfold pmNum; fun_prop

theorem continuous_pmDen : Continuous pmDen := by unfold pmDen; fun_prop

theorem pmDen_lim (m σ2 uf0 uf1 ug0 ug1 : ℝ) :
    pmDen ![m, σ2, 0, σ2, uf0, uf1, ug0, ug1] = σ2 ^ 2 := by
  simp only [pmDen, Matrix.cons_val]; ring

theorem pmNum_lim (m σ2 uf0 uf1 ug0 ug1 : ℝ) :
    pmNum ![m, σ2, 0, σ2, uf0, uf1, ug0, ug1] = σ2 * (uf0 * ug0 + uf1 * ug1) := by
  simp only [pmNum, Matrix.cons_val]; ring

/-- **Limits of partialled moments.** If S_fg →p m and the cross moments with the two lagged
differences converge, then the residual moment converges to m − (u_f·u_g)/σ². -/
theorem pm_tendsto (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    {f g : ℕ → Ω → ℝ} {m uf0 uf1 ug0 ug1 : ℝ}
    (hfg : TendstoInMeasure P (fun n ω => dm f g n ω - m) atTop 0)
    (hf0 : TendstoInMeasure P (fun n ω => dm f (e1 ε k) n ω - uf0) atTop 0)
    (hf1 : TendstoInMeasure P (fun n ω => dm f (e2 ε) n ω - uf1) atTop 0)
    (hg0 : TendstoInMeasure P (fun n ω => dm g (e1 ε k) n ω - ug0) atTop 0)
    (hg1 : TendstoInMeasure P (fun n ω => dm g (e2 ε) n ω - ug1) atTop 0) :
    TendstoInMeasure P
      (fun n ω => pm ε k f g n ω - (m - (uf0 * ug0 + uf1 * ug1) / σ2)) atTop 0 := by
  obtain ⟨wa, wb, wc, -, -, -⟩ := stat6_p0 H hk
  have hσ : σ2 ≠ 0 := hs.ne'
  have hne : pmDen ![m, σ2, 0, σ2, uf0, uf1, ug0, ug1] ≠ 0 := by
    rw [pmDen_lim]; exact (pow_pos hs 2).ne'
  have hc : ContinuousAt (fun v : Fin 8 → ℝ => v 0 - pmNum v / pmDen v)
      ![m, σ2, 0, σ2, uf0, uf1, ug0, ug1] :=
    ContinuousAt.sub (continuous_apply 0).continuousAt
      (ContinuousAt.div continuous_pmNum.continuousAt continuous_pmDen.continuousAt hne)
  have h := tendstoInMeasure_comp (P := P)
    ![fun n ω => dm f g n ω, fun n ω => dm (e1 ε k) (e1 ε k) n ω,
      fun n ω => dm (e1 ε k) (e2 ε) n ω, fun n ω => dm (e2 ε) (e2 ε) n ω,
      fun n ω => dm f (e1 ε k) n ω, fun n ω => dm f (e2 ε) n ω,
      fun n ω => dm g (e1 ε k) n ω, fun n ω => dm g (e2 ε) n ω]
    ![m, σ2, 0, σ2, uf0, uf1, ug0, ug1] (forall_fin8 hfg wa wb wc hf0 hf1 hg0 hg1) _ hc
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [pmNum_lim, pmDen_lim]
  simp only [pmNum, pmDen, pm, Qw, Reduction.Two.Q, Matrix.cons_val]
  congr 1
  congr 1
  field_simp

/-! ## The trend against the lagged differences -/

theorem X1_w_bdd (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) :
    BddInProb P (fun n ω => dm (X1 ε k) (e1 ε k) n ω) ∧
      BddInProb P (fun n ω => dm (X1 ε k) (e2 ε) n ω) := by
  obtain ⟨ba, bb, -, -, -⟩ := bdd_F H hk
  obtain ⟨h0, h1⟩ := h_bdd H k
  constructor
  · refine bddInProb_congr (fun n ω => ?_) (bddInProb_add h0 ba)
    rw [X1_eq_add, dm_add_left, dm_comm (Xl ε k) (e1 ε k)]
    rfl
  · refine bddInProb_congr (fun n ω => ?_) (bddInProb_add h1 bb)
    rw [X1_eq_add, dm_add_left, dm_comm (Xl ε k) (e2 ε)]
    rfl

/-! ## The moment system with one lagged difference -/

/-- **Johansen's moment system for the lagged pair with one lagged difference** (unrestricted
constant): all moments are residual moments after regressing on a constant and ΔZ_{s−1}. -/
noncomputable def momP1 (ε : ℕ → Ω → ℝ) (k : ℕ) : ℕ → Ω → Reduction.Moments :=
  momOf (pm ε k (e1 (shiftE ε) k) (e1 (shiftE ε) k)) (pm ε k (e1 (shiftE ε) k) (e2 (shiftE ε)))
    (pm ε k (e2 (shiftE ε)) (e2 (shiftE ε)))
    (pm ε k (e1 (shiftE ε) k) (Dl (shiftE ε) k)) (pm ε k (e2 (shiftE ε)) (Dl (shiftE ε) k))
    (pm ε k (e1 (shiftE ε) k) (X1 ε k)) (pm ε k (e2 (shiftE ε)) (X1 ε k))
    (pm ε k (Dl (shiftE ε) k) (Dl (shiftE ε) k)) (pm ε k (X1 ε k) (Dl (shiftE ε) k))
    (pm ε k (X1 ε k) (X1 ε k))

section P1

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- **The p = 1 moment system satisfies `PairLimitData` with d = k − 1.** -/
theorem pairLimitData_p1 (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 2 ≤ k)
    (hD : TendstoInDistribution (Spath (shiftE ε) σ2) atTop Y (fun _ => P) Q) :
    PairLimitData P σ2 ((k : ℝ) - 1) (Spath (shiftE ε) σ2)
      (pm ε k (e1 (shiftE ε) k) (e1 (shiftE ε) k))
      (pm ε k (e1 (shiftE ε) k) (e2 (shiftE ε)))
      (pm ε k (e2 (shiftE ε)) (e2 (shiftE ε)))
      (pm ε k (e1 (shiftE ε) k) (Dl (shiftE ε) k)) (pm ε k (e2 (shiftE ε)) (Dl (shiftE ε) k))
      (pm ε k (e1 (shiftE ε) k) (X1 ε k)) (pm ε k (e2 (shiftE ε)) (X1 ε k))
      (pm ε k (Dl (shiftE ε) k) (Dl (shiftE ε) k)) (pm ε k (X1 ε k) (Dl (shiftE ε) k))
      (pm ε k (X1 ε k) (X1 ε k)) := by
  have hk1 : 1 ≤ k := by omega
  have hσ : σ2 ≠ 0 := hs.ne'
  have Hp := H.shift
  obtain ⟨s1, s2, s3, s4, s5, s6⟩ := stat6_p0 Hp hk1
  -- cross moments of the current differences with the lagged differences vanish
  have y1w1 : TendstoInMeasure P (fun n ω => dm (e1 (shiftE ε) k) (e1 ε k) n ω) atTop 0 :=
    dm_e1_ne H (i := k + 1) (j := k) (by omega)
  have y1w2 : TendstoInMeasure P (fun n ω => dm (e1 (shiftE ε) k) (e2 ε) n ω) atTop 0 :=
    dm_e1_ne H (i := k + 1) (j := 0) (by omega)
  have y2w1 : TendstoInMeasure P (fun n ω => dm (e2 (shiftE ε)) (e1 ε k) n ω) atTop 0 :=
    dm_e1_ne H (i := 1) (j := k) (by omega)
  have y2w2 : TendstoInMeasure P (fun n ω => dm (e2 (shiftE ε)) (e2 ε) n ω) atTop 0 :=
    dm_e1_ne H (i := 1) (j := 0) (by omega)
  have dw1 := Dw1 H hk1
  have dw2 := Dw2 H k
  have z : ∀ {f : ℕ → Ω → ℝ}, TendstoInMeasure P f atTop 0 →
      TendstoInMeasure P (fun n ω => f n ω - 0) atTop 0 := fun h => by simpa using h
  have zb : ∀ {f : ℕ → Ω → ℝ}, TendstoInMeasure P f atTop 0 → BddInProb P f := fun h =>
    bddInProb_of_tendsto (m := 0) (z h)
  obtain ⟨xw1, xw2⟩ := X1_w_bdd H hk1
  have bdw1 : BddInProb P (fun n ω => dm (Dl (shiftE ε) k) (e1 ε k) n ω) :=
    bddInProb_of_tendsto dw1
  have bdw2 : BddInProb P (fun n ω => dm (Dl (shiftE ε) k) (e2 ε) n ω) := zb dw2
  refine { ha := ?_, hb := ?_, hc := ?_, hg0 := ?_, hg1 := ?_, hdd := ?_, hh0 := ?_,
           hh1 := ?_, hxd := ?_, hxx := ?_ }
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s1 (z y1w1) (z y1w2) (z y1w1) (z y1w2))
    simp
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s2 (z y1w1) (z y1w2) (z y2w1) (z y2w2))
    simp
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s3 (z y2w1) (z y2w2) (z y2w1) (z y2w2))
    simp
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s4 (z y1w1) (z y1w2) dw1 (z dw2))
    simp
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s5 (z y2w1) (z y2w2) dw1 (z dw2))
    simp
  · refine tendstoInMeasure_congr (fun n ω => ?_)
      (pm_tendsto H hs hk1 s6 dw1 (z dw2) dw1 (z dw2))
    congr 1
    field_simp
    ring
  · -- numerator: the lagged differences do not affect S₀ₓ in the limit
    have hu := u_sub_tendsto Hp hs hk1 hD
    have hq := Qw_small H hs hk1 (f := e1 (shiftE ε) k) (g := X1 ε k) y1w1 y1w2 xw1 xw2
    refine tendstoInMeasure_congr (fun n ω => ?_)
      (tendstoInMeasure_add hu (tendstoInMeasure_const_mul (-σ2⁻¹) hq))
    have e : pm ε k (e1 (shiftE ε) k) (X1 ε k) n ω
        = dm (e1 (shiftE ε) k) (Xl (shiftE ε) k) n ω
          - Qw ε k (e1 (shiftE ε) k) (X1 ε k) n ω := by
      unfold pm; rw [dm_X1_right]
    rw [e]
    ring
  · have hq := Qw_bdd H hs hk1 (f := e2 (shiftE ε)) (g := X1 ε k) (zb y2w1) (zb y2w2) xw1 xw2
    refine bddInProb_congr (fun n ω => ?_) (bddInProb_add (h_bdd Hp k).2 (bddInProb_neg hq))
    unfold pm; rw [dm_X1_right]; ring
  · have hq := Qw_bdd H hs hk1 (f := X1 ε k) (g := Dl (shiftE ε) k) xw1 xw2 bdw1 bdw2
    refine bddInProb_congr (fun n ω => ?_) (bddInProb_add (Sxd_bdd Hp k) (bddInProb_neg hq))
    unfold pm; rw [dm_X1_left]; ring
  · have hS := Sxx_scaled_sub_tendsto Hp hs hk1 hD
    have hq := tendsto_div_n_of_bdd (bddInProb_const_mul σ2⁻¹
      (Qw_bdd H hs hk1 (f := X1 ε k) (g := X1 ε k) xw1 xw2 xw1 xw2))
    refine tendstoInMeasure_congr (fun n ω => ?_)
      (tendstoInMeasure_add hS (tendstoInMeasure_const_mul (-1) hq))
    have e : pm ε k (X1 ε k) (X1 ε k) n ω
        = (momP0 (shiftE ε) k n ω).Sxx - Qw ε k (X1 ε k) (X1 ε k) n ω := by
      unfold pm; rw [dm_X1_X1]; rfl
    rw [e]
    simp only [div_eq_mul_inv, mul_inv]
    ring

/-- With one lagged difference, the statistic is the path functional up to o_p(1). -/
theorem lr1_sub_G (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 2 ≤ k)
    (hD : TendstoInDistribution (Spath (shiftE ε) σ2) atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      lrLagged (momP1 ε k) (fun n => (n : ℝ)) n ω - Gfun (Spath (shiftE ε) σ2 n ω)) atTop 0 := by
  have hd : (0 : ℝ) < (k : ℝ) - 1 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  exact abstract_lr_sub_G (pairLimitData_p1 H hs hk hD) hs hd hD hpos

/-- With one lagged difference, the first eigenvalue's leading part μ tends to 1/(k − 1). -/
theorem mu_lim_p1 (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 2 ≤ k)
    (hD : TendstoInDistribution (Spath (shiftE ε) σ2) atTop Y (fun _ => P) Q) :
    TendstoInMeasure P (fun n ω => (momP1 ε k n ω).mu) atTop (fun _ => 1 / ((k : ℝ) - 1)) := by
  have hd : (0 : ℝ) < (k : ℝ) - 1 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  exact mu_tendsto (pairLimitData_p1 H hs hk hD) hs hd

end P1

/-! ## Measurability -/

theorem measurable_lam2_of_fields {M : Ω → Reduction.Moments}
    (h1 : Measurable fun ω => (M ω).Sdd) (h2 : Measurable fun ω => (M ω).Sxd)
    (h3 : Measurable fun ω => (M ω).Sxx) (h4 : Measurable fun ω => (M ω).Ngg)
    (h5 : Measurable fun ω => (M ω).Ngh) (h6 : Measurable fun ω => (M ω).Nhh) :
    Measurable fun ω => (M ω).lam2 := by
  simp only [Reduction.Moments.lam2, Reduction.Moments.mu, Reduction.Moments.eta,
    Reduction.Moments.disc, Reduction.Moments.csq, Reduction.Moments.Qss,
    Reduction.Moments.Qsg, Reduction.Moments.Sxxd, Reduction.Moments.beta]
  fun_prop

theorem measurable_pm (H : IIDShocks P ε σ2 v4) (k n : ℕ) {f g : ℕ → Ω → ℝ}
    (hf : ∀ t, Measurable (f t)) (hg : ∀ t, Measurable (g t)) :
    Measurable (pm ε k f g n) := by
  have me1 : ∀ t, Measurable (e1 ε k t) := fun t => H.meas (t + k)
  have me2 : ∀ t, Measurable (e2 ε t) := fun t => H.meas t
  show Measurable fun ω => dm f g n ω - Qw ε k f g n ω
  exact (measurable_dm hf hg n).sub
    (measurable_Q (measurable_dm me1 me1 n) (measurable_dm me1 me2 n) (measurable_dm me2 me2 n)
      (measurable_dm hf me1 n) (measurable_dm hf me2 n) (measurable_dm hg me1 n)
      (measurable_dm hg me2 n))

/-- The statistic with one lagged difference is a measurable function of the shocks. -/
theorem measurable_lr1 (H : IIDShocks P ε σ2 v4) (k n : ℕ) :
    Measurable (lrLagged (momP1 ε k) (fun n => (n : ℝ)) n) := by
  have Hp := H.shift
  have my1 : ∀ t, Measurable (e1 (shiftE ε) k t) := fun t => Hp.meas (t + k)
  have my2 : ∀ t, Measurable (e2 (shiftE ε) t) := fun t => Hp.meas t
  have mwp : ∀ j, Measurable (walk (shiftE ε) j) := fun j =>
    Finset.measurable_sum _ fun i _ => Hp.meas i
  have mw : ∀ j, Measurable (walk ε j) := fun j =>
    Finset.measurable_sum _ fun i _ => H.meas i
  have mD : ∀ t, Measurable (Dl (shiftE ε) k t) := fun t => (mwp (t + k)).sub (mwp t)
  have mX : ∀ t, Measurable (X1 ε k t) := fun t => mw (t + k + 1)
  have hSdd : Measurable fun ω => (momP1 ε k n ω).Sdd := measurable_pm H k n mD mD
  have hSxd : Measurable fun ω => (momP1 ε k n ω).Sxd := measurable_pm H k n mX mD
  have hSxx : Measurable fun ω => (momP1 ε k n ω).Sxx := measurable_pm H k n mX mX
  have hNgg : Measurable fun ω => (momP1 ε k n ω).Ngg :=
    measurable_Q (measurable_pm H k n my1 my1) (measurable_pm H k n my1 my2)
      (measurable_pm H k n my2 my2) (measurable_pm H k n my1 mD) (measurable_pm H k n my2 mD)
      (measurable_pm H k n my1 mD) (measurable_pm H k n my2 mD)
  have hNgh : Measurable fun ω => (momP1 ε k n ω).Ngh :=
    measurable_Q (measurable_pm H k n my1 my1) (measurable_pm H k n my1 my2)
      (measurable_pm H k n my2 my2) (measurable_pm H k n my1 mD) (measurable_pm H k n my2 mD)
      (measurable_pm H k n my1 mX) (measurable_pm H k n my2 mX)
  have hNhh : Measurable fun ω => (momP1 ε k n ω).Nhh :=
    measurable_Q (measurable_pm H k n my1 my1) (measurable_pm H k n my1 my2)
      (measurable_pm H k n my2 my2) (measurable_pm H k n my1 mX) (measurable_pm H k n my2 mX)
      (measurable_pm H k n my1 mX) (measurable_pm H k n my2 mX)
  have hlam := measurable_lam2_of_fields hSdd hSxd hSxx hNgg hNgh hNhh
  show Measurable fun ω => -(n : ℝ) * Real.log (1 - (momP1 ε k n ω).lam2)
  fun_prop

/-! ## Main results with one lagged difference -/

section Main

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {W : ℝ≥0 → Ω' → ℝ}

/-- **Squared Dickey–Fuller with one lagged difference.** For i.i.d. shocks with mean 0,
variance σ² > 0 and a finite fourth moment, lag k ≥ 2, an unrestricted constant and one lagged
difference, with τ_T the Dickey–Fuller t-ratio with a constant on the same sample
(`dfTau (shiftE ε) k`):
τ_T →d τ = A/√B,   LR_T →d τ²,   LR_T − τ_T² →p 0. -/
theorem lagged_pair_p1_limit (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 2 ≤ k)
    (hW : IsBrownianReal W Q) :
    TendstoInDistribution (dfTau (shiftE ε) k) atTop (tauLimit W) (fun _ => P) Q ∧
      TendstoInDistribution (lrLagged (momP1 ε k) (fun n => (n : ℝ))) atTop
        (fun ω => tauLimit W ω ^ 2) (fun _ => P) Q ∧
      TendstoInMeasure P (fun (n : ℕ) ω =>
        lrLagged (momP1 ε k) (fun n => (n : ℝ)) n ω - dfTau (shiftE ε) k n ω ^ 2) atTop 0 := by
  have hk1 : 1 ≤ k := by omega
  have Hp := H.shift
  have hidp := ident_shift hid
  obtain ⟨Y, hY, hD⟩ := donsker_shocks Hp hs hidp hW
  obtain ⟨hGY, hpos⟩ := Gfun_brownian hW hY
  have hlr := lr1_sub_G H hs hk hD hpos
  have hfun : johansenLimit W = fun ω => tauLimit W ω ^ 2 :=
    funext (johansenLimit_eq_tauLimit_sq W)
  have hGd' : TendstoInDistribution (fun n => Gfun ∘ Spath (shiftE ε) σ2 n) atTop
      (fun ω => tauLimit W ω ^ 2) (fun _ => P) Q := by
    rw [← hfun]
    exact (G_distA hD hpos).congr (fun _ => Filter.EventuallyEq.rfl) hGY
  refine ⟨dfTau_tendstoInDistribution Hp hs hidp hk1 hW,
    tendstoInDistribution_of_tendstoInMeasure_sub _ _ hGd' ?_
      (fun n => (measurable_lr1 H k n).aemeasurable), ?_⟩
  · simpa [Pi.sub_def] using hlr
  · have h2 := tendstoInMeasure_const_mul (-1) (dfTau_sq_sub_G_tendsto Hp hs hk1 hD hpos)
    exact tendstoInMeasure_congr (fun n ω => by ring) (tendstoInMeasure_add hlr h2)

end Main

/-- **One lagged difference, nothing assumed beyond the shocks.** There is a probability space
carrying a standard Brownian motion W such that the Dickey–Fuller statistic converges in
distribution to τ = A/√B, the lagged-series Johansen r ≤ 1 statistic with one lagged difference
converges in distribution to τ², their difference tends to zero in probability, and
B = ∫(W − ∫W)² > 0 almost surely. -/
theorem lagged_series_p1_squared_dickey_fuller_exists (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2)
    (hid : ∀ i, IdentDistrib (ε i) (ε 0) P P) {k : ℕ} (hk : 2 ≤ k) :
    ∃ (Q : Measure (ℝ≥0 → ℝ)) (_ : IsProbabilityMeasure Q) (W : ℝ≥0 → (ℝ≥0 → ℝ) → ℝ),
      IsBrownianReal W Q ∧
      TendstoInDistribution (dfTau (shiftE ε) k) atTop (tauLimit W) (fun _ => P) Q ∧
      TendstoInDistribution (lrLagged (momP1 ε k) (fun n => (n : ℝ))) atTop
        (fun ω => tauLimit W ω ^ 2) (fun _ => P) Q ∧
      TendstoInMeasure P (fun (n : ℕ) ω =>
        lrLagged (momP1 ε k) (fun n => (n : ℝ)) n ω - dfTau (shiftE ε) k n ω ^ 2) atTop 0 ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) := by
  obtain ⟨Q, W, hW⟩ := ProbabilityTheory.exists_isBrownianReal
  haveI : IsProbabilityMeasure Q := hW.isGaussianProcess.isProbabilityMeasure
  obtain ⟨h1, h2, h3⟩ := lagged_pair_p1_limit H hs hid hk hW
  exact ⟨Q, inferInstance, W, hW, h1, h2, h3, B_pos_ae hW⟩

end Shocks
end LaggedJohansen
