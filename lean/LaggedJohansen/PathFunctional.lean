/-
Tier 5: functionals of a continuous path on [0,1], and the polygonal random-walk path.

`Path = C([0,1], ℝ)` is the space in which Donsker's theorem (vendored from Meta's ATLAS
library, `MathlibExt.Probability.Donsker`) is stated. For a path f we put
  endv f = f(1),   I f = ∫₀¹ f,   J f = ∫₀¹ f²,
  Nfun f = (f(1)² − 1)/2 − f(1)·I f,     Dfun f = J f − (I f)²,     Gfun f = Nfun f² / Dfun f.
On a Brownian path these are A = "∫F dW" (in its Itô-formula form), B = ∫F² and the Johansen
one-trend limit A·B⁻¹·A.

Proved here (no `sorry`):
* continuity of `endv`, `I`, `J`, `Nfun`, `Dfun`; `Gfun` is measurable and continuous on the
  open set {Dfun > 0};
* `riemann_error`: a left Riemann sum differs from the integral by at most the average
  oscillation over the cells;
* the polygonal partial-sum path (`donskerProcess`): its values on the grid, the oscillation
  on each cell, and hence `I_riemann`, `J_riemann`;
* `Gfun_brownian`: on a Brownian path, Gfun = `johansenLimit`, Dfun = `Bfun` > 0 a.s.
-/
import Mathlib
import MathlibExt.Probability.Donsker
import LaggedJohansen.BrownianLimit

open MeasureTheory Filter ProbabilityTheory Topology Finset
open MathlibExt.Probability.DonskerWanted
open scoped NNReal

namespace LaggedJohansen
namespace PathFn

/-- Continuous paths on [0,1]. -/
abbrev Path := C(Set.Icc (0 : ℝ) 1, ℝ)

/-- A path extended to all of ℝ by clamping the time to [0,1]. -/
noncomputable def extd (f : Path) (s : ℝ) : ℝ := f (Set.projIcc 0 1 zero_le_one s)

theorem extd_continuous (f : Path) : Continuous (extd f) :=
  f.continuous.comp continuous_projIcc

theorem extd_of_mem (f : Path) {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) : extd f s = f ⟨s, hs⟩ := by
  unfold extd; rw [Set.projIcc_of_mem zero_le_one hs]

/-- The right end point of [0,1]. -/
def one01 : Set.Icc (0 : ℝ) 1 := ⟨1, zero_le_one, le_rfl⟩

/-- f(1). -/
noncomputable def endv (f : Path) : ℝ := f one01

/-- ∫₀¹ f. -/
noncomputable def I (f : Path) : ℝ := ∫ s in (0 : ℝ)..1, extd f s

/-- ∫₀¹ f². -/
noncomputable def J (f : Path) : ℝ := ∫ s in (0 : ℝ)..1, extd f s ^ 2

/-- (f(1)² − 1)/2 − f(1)·∫f : the value of "∫F dW" on the path, by Itô's formula. -/
noncomputable def Nfun (f : Path) : ℝ := (endv f ^ 2 - 1) / 2 - endv f * I f

/-- ∫f² − (∫f)² = ∫(f − ∫f)². -/
noncomputable def Dfun (f : Path) : ℝ := J f - I f ^ 2

/-- The Johansen one-trend functional A·B⁻¹·A = A²/B. -/
noncomputable def Gfun (f : Path) : ℝ := Nfun f ^ 2 / Dfun f

/-! ## Continuity -/

theorem I_sub_le (f g : Path) : |I f - I g| ≤ dist f g := by
  unfold I
  rw [← intervalIntegral.integral_sub ((extd_continuous f).intervalIntegrable _ _)
    ((extd_continuous g).intervalIntegrable _ _)]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := (0 : ℝ)) (b := 1)
    (C := dist f g) (f := fun s => extd f s - extd g s) (fun s _ => by
      rw [Real.norm_eq_abs, ← Real.dist_eq]
      exact ContinuousMap.dist_apply_le_dist _)
  simpa using this

theorem continuous_I : Continuous I :=
  (LipschitzWith.of_dist_le_mul (K := 1) fun f g => by
    rw [Real.dist_eq]; simpa using I_sub_le f g).continuous

theorem J_eq (f : Path) : J f = I (f * f) := by
  unfold J I
  refine intervalIntegral.integral_congr fun s _ => ?_
  simp [extd, sq]

theorem continuous_J : Continuous J := by
  have : J = fun f => I (f * f) := funext J_eq
  rw [this]
  exact continuous_I.comp (continuous_id.mul continuous_id)

theorem continuous_endv : Continuous endv := by
  unfold endv
  exact continuous_eval_const one01

theorem continuous_Nfun : Continuous Nfun := by
  unfold Nfun
  exact (((continuous_endv.pow 2).sub continuous_const).div_const 2).sub
    (continuous_endv.mul continuous_I)

theorem continuous_Dfun : Continuous Dfun := by
  unfold Dfun
  exact continuous_J.sub (continuous_I.pow 2)

theorem measurable_Gfun : Measurable Gfun := by
  unfold Gfun
  exact (continuous_Nfun.measurable.pow_const 2).div continuous_Dfun.measurable

theorem isOpen_Dpos : IsOpen {f : Path | 0 < Dfun f} :=
  isOpen_lt continuous_const continuous_Dfun

theorem continuousOn_Gfun : ContinuousOn Gfun {f : Path | 0 < Dfun f} := by
  unfold Gfun
  exact (continuous_Nfun.pow 2).continuousOn.div continuous_Dfun.continuousOn
    fun f hf => ne_of_gt hf

/-! ## Riemann sums -/

/-- A left Riemann sum on the uniform grid differs from the integral by at most the average of
the cell-wise bounds `c t` on |f(s) − y t|. -/
theorem riemann_error {f : ℝ → ℝ} (hf : Continuous f) {n : ℕ} (hn : 0 < n) (y c : ℕ → ℝ)
    (h : ∀ t < n, ∀ s ∈ Set.Icc ((t : ℝ) / n) (((t : ℝ) + 1) / n), |f s - y t| ≤ c t) :
    |(∫ s in (0 : ℝ)..1, f s) - (n : ℝ)⁻¹ * ∑ t ∈ range n, y t|
      ≤ (n : ℝ)⁻¹ * ∑ t ∈ range n, c t := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsum : ∑ t ∈ range n, ∫ s in ((t : ℕ) : ℝ) / n..((t + 1 : ℕ) : ℝ) / n, f s
      = ∫ s in ((0 : ℕ) : ℝ) / n..((n : ℕ) : ℝ) / n, f s :=
    intervalIntegral.sum_integral_adjacent_intervals (a := fun t : ℕ => (t : ℝ) / n)
      fun t _ => hf.intervalIntegrable _ _
  rw [Nat.cast_zero, zero_div, div_self hn'.ne'] at hsum
  have hcell : ∀ t ∈ range n,
      |(∫ s in ((t : ℕ) : ℝ) / n..((t + 1 : ℕ) : ℝ) / n, f s) - (n : ℝ)⁻¹ * y t|
        ≤ (n : ℝ)⁻¹ * c t := by
    intro t ht
    have htn := mem_range.1 ht
    have hlen : ((t + 1 : ℕ) : ℝ) / n - (t : ℝ) / n = (n : ℝ)⁻¹ := by
      push_cast; field_simp; ring
    have hconst : ∫ _s in ((t : ℕ) : ℝ) / n..((t + 1 : ℕ) : ℝ) / n, y t = (n : ℝ)⁻¹ * y t := by
      rw [intervalIntegral.integral_const, hlen, smul_eq_mul]
    rw [← hconst, ← intervalIntegral.integral_sub (hf.intervalIntegrable _ _)
      intervalIntegrable_const]
    have hle : (t : ℝ) / n ≤ ((t + 1 : ℕ) : ℝ) / n := by
      rw [← sub_nonneg, hlen]; positivity
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := (t : ℝ) / n)
      (b := ((t + 1 : ℕ) : ℝ) / n) (C := c t) (f := fun s => f s - y t) (fun s hs => by
        rw [Set.uIoc_of_le hle] at hs
        rw [Real.norm_eq_abs]
        refine h t htn s ⟨hs.1.le, ?_⟩
        have := hs.2
        push_cast at this
        exact this)
    rw [Real.norm_eq_abs, hlen, abs_of_pos (inv_pos.2 hn')] at this
    linarith [this]
  calc |(∫ s in (0 : ℝ)..1, f s) - (n : ℝ)⁻¹ * ∑ t ∈ range n, y t|
      = |∑ t ∈ range n,
          ((∫ s in ((t : ℕ) : ℝ) / n..((t + 1 : ℕ) : ℝ) / n, f s) - (n : ℝ)⁻¹ * y t)| := by
        rw [Finset.sum_sub_distrib, hsum, Finset.mul_sum]
    _ ≤ ∑ t ∈ range n,
          |(∫ s in ((t : ℕ) : ℝ) / n..((t + 1 : ℕ) : ℝ) / n, f s) - (n : ℝ)⁻¹ * y t| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ t ∈ range n, (n : ℝ)⁻¹ * c t := Finset.sum_le_sum hcell
    _ = (n : ℝ)⁻¹ * ∑ t ∈ range n, c t := by rw [Finset.mul_sum]

/-! ## The polygonal partial-sum path -/

theorem clamp_of_one_le {x : ℝ} (h : 1 ≤ x) : donskerClamp x = 1 := by
  unfold donskerClamp; rw [max_eq_left (zero_le_one.trans h), min_eq_right h]

theorem clamp_of_nonpos {x : ℝ} (h : x ≤ 0) : donskerClamp x = 0 := by
  unfold donskerClamp; rw [max_eq_right h, min_eq_left zero_le_one]

theorem clamp_nonneg (x : ℝ) : 0 ≤ donskerClamp x := le_min (le_max_right _ _) zero_le_one

theorem clamp_le_one (x : ℝ) : donskerClamp x ≤ 1 := min_le_right _ _

variable {Ω : Type*}

theorem donskerProcess_apply {n : ℕ} (hn : n ≠ 0) (X : ℕ → Ω → ℝ) (ω : Ω)
    (t : Set.Icc (0 : ℝ) 1) :
    donskerProcess n X ω t
      = (Real.sqrt n)⁻¹ * ∑ i ∈ range n, X i ω * donskerClamp ((n : ℝ) * t.1 - i) := by
  simp only [donskerProcess, hn, ↓reduceIte]
  simp only [ContinuousMap.smul_apply, ContinuousMap.sum_apply]
  rfl

/-- Values on the grid: S_n(j/n) = (X₀ + ⋯ + X_{j−1})/√n. -/
theorem donskerProcess_grid {n : ℕ} (hn : n ≠ 0) (X : ℕ → Ω → ℝ) (ω : Ω) {j : ℕ} (hj : j ≤ n)
    (t : Set.Icc (0 : ℝ) 1) (ht : t.1 = (j : ℝ) / n) :
    donskerProcess n X ω t = (Real.sqrt n)⁻¹ * ∑ i ∈ range j, X i ω := by
  rw [donskerProcess_apply hn]
  congr 1
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  have hnt : (n : ℝ) * t.1 = j := by rw [ht]; field_simp
  rw [Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le j) hj]
  rw [Finset.sum_eq_zero (s := Finset.Ico j n), add_zero]
  · refine Finset.sum_congr (by rw [Finset.range_eq_Ico]) fun i hi => ?_
    have hij : i < j := Finset.mem_range.1 hi
    rw [hnt, clamp_of_one_le, mul_one]
    have : (i : ℝ) + 1 ≤ j := by exact_mod_cast hij
    linarith
  · intro i hi
    have hij : j ≤ i := (Finset.mem_Ico.1 hi).1
    rw [hnt, clamp_of_nonpos, mul_zero]
    have : (j : ℝ) ≤ i := by exact_mod_cast hij
    linarith

/-- On the cell [j/n, (j+1)/n] the path stays within |X_j|/√n of its value at j/n. -/
theorem donskerProcess_cell {n : ℕ} (hn : n ≠ 0) (X : ℕ → Ω → ℝ) (ω : Ω) {j : ℕ} (hj : j < n)
    (t : Set.Icc (0 : ℝ) 1) (h1 : (j : ℝ) / n ≤ t.1) (h2 : t.1 ≤ ((j : ℝ) + 1) / n) :
    |donskerProcess n X ω t - (Real.sqrt n)⁻¹ * ∑ i ∈ range j, X i ω|
      ≤ (Real.sqrt n)⁻¹ * |X j ω| := by
  rw [donskerProcess_apply hn]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.pos_of_ne_zero hn)
  have hlo : (j : ℝ) ≤ n * t.1 := by rw [div_le_iff₀ hn'] at h1; linarith
  have hhi : (n : ℝ) * t.1 ≤ j + 1 := by rw [le_div_iff₀ hn'] at h2; linarith
  have key : ∑ i ∈ range n, X i ω * donskerClamp ((n : ℝ) * t.1 - i)
      = ∑ i ∈ range j, X i ω + X j ω * donskerClamp ((n : ℝ) * t.1 - j) := by
    rw [Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le j) hj.le,
      Finset.sum_eq_sum_Ico_succ_bot hj]
    rw [Finset.sum_eq_zero (s := Finset.Ico (j + 1) n), add_zero]
    · congr 1
      refine Finset.sum_congr (by rw [Finset.range_eq_Ico]) fun i hi => ?_
      have hij : i < j := Finset.mem_range.1 hi
      rw [clamp_of_one_le, mul_one]
      have : (i : ℝ) + 1 ≤ j := by exact_mod_cast hij
      linarith
    · intro i hi
      have hij : j + 1 ≤ i := (Finset.mem_Ico.1 hi).1
      rw [clamp_of_nonpos, mul_zero]
      have : (j : ℝ) + 1 ≤ i := by exact_mod_cast hij
      linarith
  rw [key, mul_add, add_sub_cancel_left, abs_mul, abs_mul,
    abs_of_nonneg (inv_nonneg.2 (Real.sqrt_nonneg _)), abs_of_nonneg (clamp_nonneg _)]
  exact mul_le_mul_of_nonneg_left
    (mul_le_of_le_one_right (abs_nonneg _) (clamp_le_one _)) (inv_nonneg.2 (Real.sqrt_nonneg _))

theorem cell_subset {n t : ℕ} (ht : t < n) {s : ℝ}
    (hs : s ∈ Set.Icc ((t : ℝ) / n) (((t : ℝ) + 1) / n)) : s ∈ Set.Icc (0 : ℝ) 1 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.zero_lt_of_lt ht)
  refine ⟨le_trans (by positivity) hs.1, hs.2.trans ?_⟩
  rw [div_le_one hn']
  exact_mod_cast ht

theorem grid_mem {n t : ℕ} (ht : t < n) : (t : ℝ) / n ∈ Set.Icc (0 : ℝ) 1 :=
  cell_subset ht ⟨le_rfl, by
    have hn' : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.zero_lt_of_lt ht)
    gcongr; linarith⟩

/-- ∫₀¹ S_n versus the average of the grid values. -/
theorem I_riemann {n : ℕ} (hn : n ≠ 0) (X : ℕ → Ω → ℝ) (ω : Ω) :
    |I (donskerProcess n X ω)
        - (n : ℝ)⁻¹ * ∑ t ∈ range n, (Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω|
      ≤ (n : ℝ)⁻¹ * ∑ t ∈ range n, (Real.sqrt n)⁻¹ * |X t ω| := by
  refine riemann_error (extd_continuous _) (Nat.pos_of_ne_zero hn) _ _ fun t ht s hs => ?_
  have hs01 : s ∈ Set.Icc (0 : ℝ) 1 := cell_subset ht hs
  rw [extd_of_mem _ hs01]
  exact donskerProcess_cell hn X ω ht ⟨s, hs01⟩ hs.1 hs.2

/-- ∫₀¹ S_n² versus the average of the squared grid values. -/
theorem J_riemann {n : ℕ} (hn : n ≠ 0) (X : ℕ → Ω → ℝ) (ω : Ω) :
    |J (donskerProcess n X ω)
        - (n : ℝ)⁻¹ * ∑ t ∈ range n, ((Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω) ^ 2|
      ≤ (n : ℝ)⁻¹ * ∑ t ∈ range n,
          (Real.sqrt n)⁻¹ * |X t ω| * (2 * ‖donskerProcess n X ω‖) := by
  refine riemann_error (f := fun s => extd (donskerProcess n X ω) s ^ 2)
    ((extd_continuous _).pow 2) (Nat.pos_of_ne_zero hn) _ _ fun t ht s hs => ?_
  have hs01 : s ∈ Set.Icc (0 : ℝ) 1 := cell_subset ht hs
  simp only [extd_of_mem _ hs01]
  have hcell := donskerProcess_cell hn X ω ht ⟨s, hs01⟩ hs.1 hs.2
  have hgrid := donskerProcess_grid hn X ω ht.le ⟨(t : ℝ) / n, grid_mem ht⟩ rfl
  have hu : |donskerProcess n X ω ⟨s, hs01⟩| ≤ ‖donskerProcess n X ω‖ := by
    rw [← Real.norm_eq_abs]; exact ContinuousMap.norm_coe_le_norm _ _
  have hw : |(Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω| ≤ ‖donskerProcess n X ω‖ := by
    rw [← hgrid, ← Real.norm_eq_abs]; exact ContinuousMap.norm_coe_le_norm _ _
  have hsum : |donskerProcess n X ω ⟨s, hs01⟩ + (Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω|
      ≤ 2 * ‖donskerProcess n X ω‖ := by
    have := abs_add_le (donskerProcess n X ω ⟨s, hs01⟩)
      ((Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω)
    linarith
  calc |donskerProcess n X ω ⟨s, hs01⟩ ^ 2 - ((Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω) ^ 2|
      = |donskerProcess n X ω ⟨s, hs01⟩ - (Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω|
          * |donskerProcess n X ω ⟨s, hs01⟩ + (Real.sqrt n)⁻¹ * ∑ i ∈ range t, X i ω| := by
        rw [← abs_mul]; congr 1; ring
    _ ≤ (Real.sqrt n)⁻¹ * |X t ω| * (2 * ‖donskerProcess n X ω‖) :=
        mul_le_mul hcell hsum (abs_nonneg _)
          (mul_nonneg (inv_nonneg.2 (Real.sqrt_nonneg _)) (abs_nonneg _))

/-! ## The functionals on a Brownian path -/

/-- ∫₀¹ (p − ∫p)² = ∫₀¹ p² − (∫₀¹ p)². -/
theorem integral_demean (p : ℝ → ℝ) (hp : Continuous p) :
    ∫ s in (0 : ℝ)..1, (p s - ∫ u in (0 : ℝ)..1, p u) ^ 2
      = (∫ s in (0 : ℝ)..1, p s ^ 2) - (∫ s in (0 : ℝ)..1, p s) ^ 2 := by
  set m := ∫ u in (0 : ℝ)..1, p u with hm
  have h1 : ∀ s, (p s - m) ^ 2 = p s ^ 2 - (2 * m) * p s + m ^ 2 := fun s => by ring
  simp_rw [h1]
  have i1 : IntervalIntegrable (fun s => p s ^ 2) volume 0 1 :=
    (hp.pow 2).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun s => (2 * m) * p s) volume 0 1 :=
    (continuous_const.mul hp).intervalIntegrable _ _
  have i3 : IntervalIntegrable (fun _ : ℝ => m ^ 2) volume 0 1 := intervalIntegrable_const
  rw [intervalIntegral.integral_add (i1.sub i2) i3, intervalIntegral.integral_sub i1 i2,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const]
  simp only [sub_zero, one_smul]
  rw [← hm]
  ring

theorem iccToNNReal_eq (t : Set.Icc (0 : ℝ) 1) : iccToNNReal t = t.1.toNNReal :=
  (Real.toNNReal_of_nonneg t.2.1).symm

/-- On a Brownian path the numerator and denominator functionals are the limit objects of
`BrownianLimit`: Nfun = A and Dfun = B. -/
theorem ND_brownian {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} {W : ℝ≥0 → Ω' → ℝ}
    (hW : IsBrownianReal W Q) {Y : Ω' → Path}
    (hY : ∀ᵐ ω ∂Q, ∀ t : Set.Icc (0 : ℝ) 1, Y ω t = W (iccToNNReal t) ω) :
    ∀ᵐ ω ∂Q, Nfun (Y ω) = Afun W ω ∧ Dfun (Y ω) = Bfun W ω := by
  filter_upwards [hY, hW.cont] with ω hYω hc
  have hp : Continuous (path W ω) := path_continuous hc
  have hext : ∀ s ∈ Set.Icc (0 : ℝ) 1, extd (Y ω) s = path W ω s := by
    intro s hs
    rw [extd_of_mem _ hs, hYω ⟨s, hs⟩, iccToNNReal_eq]
    rfl
  have hI : I (Y ω) = pathMean W ω := by
    unfold I pathMean
    refine intervalIntegral.integral_congr fun s hs => ?_
    rw [Set.uIcc_of_le zero_le_one] at hs
    exact hext s hs
  have hJ : J (Y ω) = ∫ s in (0 : ℝ)..1, path W ω s ^ 2 := by
    unfold J
    refine intervalIntegral.integral_congr fun s hs => ?_
    rw [Set.uIcc_of_le zero_le_one] at hs
    simp only [hext s hs]
  have hend : endv (Y ω) = W 1 ω := by
    unfold endv
    rw [hYω one01, iccToNNReal_eq]
    simp [one01]
  have hB : Bfun W ω = (∫ s in (0 : ℝ)..1, path W ω s ^ 2) - pathMean W ω ^ 2 :=
    integral_demean (path W ω) hp
  refine ⟨?_, ?_⟩
  · unfold Nfun Afun; rw [hend, hI]
  · unfold Dfun; rw [hJ, hI, hB]

/-- On a Brownian path, Gfun = A·B⁻¹·A and Dfun = B > 0 almost surely. -/
theorem Gfun_brownian {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} {W : ℝ≥0 → Ω' → ℝ}
    (hW : IsBrownianReal W Q) {Y : Ω' → Path}
    (hY : ∀ᵐ ω ∂Q, ∀ t : Set.Icc (0 : ℝ) 1, Y ω t = W (iccToNNReal t) ω) :
    (∀ᵐ ω ∂Q, Gfun (Y ω) = johansenLimit W ω) ∧ (∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) := by
  have hmain := ND_brownian hW hY
  refine ⟨?_, ?_⟩
  · filter_upwards [hmain] with ω h
    unfold Gfun johansenLimit
    rw [h.1, h.2, div_eq_mul_inv]
    ring
  · filter_upwards [hmain, B_pos_ae hW] with ω h hB
    rw [h.2]; exact hB

/-! ## The Dickey–Fuller functional A/√B -/

theorem Dfun_eq (f : Path) : Dfun f = ∫ s in (0 : ℝ)..1, (extd f s - I f) ^ 2 := by
  unfold Dfun J I
  exact (integral_demean (extd f) (extd_continuous f)).symm

theorem Dfun_nonneg (f : Path) : 0 ≤ Dfun f := by
  rw [Dfun_eq]
  exact intervalIntegral.integral_nonneg zero_le_one fun _ _ => sq_nonneg _

/-- The Dickey–Fuller τ_μ functional A/√B. -/
noncomputable def Tfun (f : Path) : ℝ := Nfun f / Real.sqrt (Dfun f)

theorem Tfun_sq (f : Path) : Tfun f ^ 2 = Gfun f := by
  unfold Tfun Gfun
  rw [div_pow, Real.sq_sqrt (Dfun_nonneg f)]

theorem measurable_Tfun : Measurable Tfun := by
  have h1 := continuous_Nfun.measurable
  have h2 := continuous_Dfun.measurable
  unfold Tfun
  fun_prop

theorem continuousOn_Tfun : ContinuousOn Tfun {f : Path | 0 < Dfun f} := by
  unfold Tfun
  exact continuous_Nfun.continuousOn.div
    (Real.continuous_sqrt.comp continuous_Dfun).continuousOn
    fun f hf => (Real.sqrt_pos.2 hf).ne'

/-- On a Brownian path, Tfun = A/√B, the Dickey–Fuller τ_μ limit. -/
theorem Tfun_brownian {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} {W : ℝ≥0 → Ω' → ℝ}
    (hW : IsBrownianReal W Q) {Y : Ω' → Path}
    (hY : ∀ᵐ ω ∂Q, ∀ t : Set.Icc (0 : ℝ) 1, Y ω t = W (iccToNNReal t) ω) :
    ∀ᵐ ω ∂Q, Tfun (Y ω) = tauLimit W ω := by
  filter_upwards [ND_brownian hW hY] with ω h
  unfold Tfun tauLimit
  rw [h.1, h.2]

end PathFn
end LaggedJohansen
