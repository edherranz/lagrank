/-
Tier 1(a)–(b): finite-sample algebra behind "the r ≤ 1 Johansen statistic is a squared
Dickey–Fuller t-statistic".

Setting.  After the cointegrating direction (1, -1) has been removed and the short-run
lags / deterministic terms have been partialled out (Frisch–Waugh), the last Johansen step is a
one-dimensional problem: `y i` are the (partialled) differences Δuₜ and `x i` are the
(partialled) lagged levels uₜ₋₁ of the single remaining common-trend direction, over a sample
indexed by the finite set `s` (size T).

We prove, with no `sorry`:
* the scalar Johansen eigenvalue equation  λ·S₁₁ − S₁₀ S₀₀⁻¹ S₀₁ = 0  has the unique root R²;
* 0 ≤ R² ≤ 1 (Cauchy–Schwarz);
* the OLS residual sum of squares is  S_yy (1 − R²);
* t² = df · R² / (1 − R²) exactly, for the OLS t-ratio of the slope;
* LR := −T log(1 − R²) = T log(1 + t²/df) exactly;
* T R² ≤ LR ≤ T t²/df, and explicit bounds
    |LR − t²|  ≤ |T/df − 1|·t² + (T/df)·(t²)²/df,
    |T R² − t²| ≤ t²·(|T − df| + t²)/df,
  so all three statistics agree up to terms that vanish when T/df → 1 and t² = O_p(1).
-/
import Mathlib

open Finset Real

namespace LaggedJohansen

variable {ι : Type*} (s : Finset ι) (x y : ι → ℝ)

/-- Σ xᵢ² (moment of the lagged levels, Johansen's S₁₁ in the scalar case). -/
def Sxx : ℝ := ∑ i ∈ s, x i ^ 2
/-- Σ yᵢ² (moment of the differences, Johansen's S₀₀ in the scalar case). -/
def Syy : ℝ := ∑ i ∈ s, y i ^ 2
/-- Σ xᵢ yᵢ (cross moment, Johansen's S₀₁ = S₁₀ in the scalar case). -/
def Sxy : ℝ := ∑ i ∈ s, x i * y i

/-- Squared sample correlation (uncentred, i.e. after partialling) between `x` and `y`. -/
noncomputable def rsq : ℝ := Sxy s x y ^ 2 / (Sxx s x * Syy s y)

/-- The scalar Johansen eigenvalue  S₁₀ S₀₀⁻¹ S₀₁ / S₁₁. -/
noncomputable def johansenEigen : ℝ := Sxy s x y * (Syy s y)⁻¹ * Sxy s x y / Sxx s x

section Eigen

variable {s x y}

/-- The Johansen eigenvalue solves the scalar eigen-equation  λ S₁₁ − S₁₀ S₀₀⁻¹ S₀₁ = 0. -/
theorem johansenEigen_solves (hx : Sxx s x ≠ 0) :
    johansenEigen s x y * Sxx s x - Sxy s x y * (Syy s y)⁻¹ * Sxy s x y = 0 := by
  unfold johansenEigen
  field_simp
  ring

/-- ... and it is the only root of that equation. -/
theorem johansenEigen_unique (hx : Sxx s x ≠ 0) {lam : ℝ}
    (h : lam * Sxx s x - Sxy s x y * (Syy s y)⁻¹ * Sxy s x y = 0) :
    lam = johansenEigen s x y := by
  have h2 := johansenEigen_solves (y := y) hx
  have : (lam - johansenEigen s x y) * Sxx s x = 0 := by linarith
  rcases mul_eq_zero.1 this with h3 | h3
  · linarith
  · exact absurd h3 hx

/-- **Johansen's eigenvalue is the squared correlation R².** -/
theorem johansenEigen_eq_rsq : johansenEigen s x y = rsq s x y := by
  unfold johansenEigen rsq
  by_cases hx : Sxx s x = 0
  · simp [hx]
  by_cases hy : Syy s y = 0
  · simp [hy]
  field_simp

/-- Cauchy–Schwarz:  (Σ x y)² ≤ (Σ x²)(Σ y²). -/
theorem Sxy_sq_le : Sxy s x y ^ 2 ≤ Sxx s x * Syy s y :=
  Finset.sum_mul_sq_le_sq_mul_sq s x y

theorem Sxx_nonneg : 0 ≤ Sxx s x := Finset.sum_nonneg fun _ _ => sq_nonneg _
theorem Syy_nonneg : 0 ≤ Syy s y := Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem rsq_nonneg : 0 ≤ rsq s x y :=
  div_nonneg (sq_nonneg _) (mul_nonneg Sxx_nonneg Syy_nonneg)

theorem rsq_le_one : rsq s x y ≤ 1 := by
  unfold rsq
  rcases (mul_nonneg (Sxx_nonneg (s := s) (x := x)) (Syy_nonneg (s := s) (y := y))).eq_or_lt
    with h | h
  · rw [← h]; simp
  · exact (div_le_one h).2 Sxy_sq_le

end Eigen

/-! ### OLS regression of `y` on `x` (the Dickey–Fuller regression) -/

/-- OLS slope  β̂ = Σxy / Σx². -/
noncomputable def betaHat : ℝ := Sxy s x y / Sxx s x
/-- Residual sum of squares  Σ (yᵢ − β̂ xᵢ)². -/
noncomputable def ssr : ℝ := ∑ i ∈ s, (y i - betaHat s x y * x i) ^ 2
/-- Squared standard error of β̂ with `df` degrees of freedom:  (SSR/df) / Σx². -/
noncomputable def seSq (df : ℝ) : ℝ := ssr s x y / df / Sxx s x
/-- OLS t-ratio of the slope (this is the Dickey–Fuller τ when x = lagged level, y = Δ). -/
noncomputable def tStat (df : ℝ) : ℝ := betaHat s x y / Real.sqrt (seSq s x y df)
/-- The likelihood-ratio (Johansen λ-max for the last eigenvalue)  −T log(1 − R²). -/
noncomputable def lrStat (T : ℝ) : ℝ := -T * Real.log (1 - rsq s x y)

section OLS

variable {s x y}

theorem ssr_eq (hx : Sxx s x ≠ 0) :
    ssr s x y = Syy s y - Sxy s x y ^ 2 / Sxx s x := by
  unfold ssr
  set b := betaHat s x y with hb
  have h : ∀ i, (y i - b * x i) ^ 2 = y i ^ 2 - 2 * b * (x i * y i) + b ^ 2 * x i ^ 2 :=
    fun i => by ring
  simp_rw [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  change Syy s y - 2 * b * Sxy s x y + b ^ 2 * Sxx s x = _
  rw [hb, betaHat]
  field_simp
  ring

theorem ssr_eq_rsq (hx : Sxx s x ≠ 0) (hy : Syy s y ≠ 0) :
    ssr s x y = Syy s y * (1 - rsq s x y) := by
  rw [ssr_eq hx, rsq]
  field_simp

/-- **Exact identity**  t² = df · R² / (1 − R²). -/
theorem tStat_sq (hx : 0 < Sxx s x) (hy : 0 < Syy s y) (hr : rsq s x y < 1)
    {df : ℝ} (hdf : 0 < df) :
    tStat s x y df ^ 2 = df * rsq s x y / (1 - rsq s x y) := by
  have hssr : 0 < ssr s x y := by
    rw [ssr_eq_rsq hx.ne' hy.ne']; exact mul_pos hy (by linarith)
  have hse : 0 < seSq s x y df := div_pos (div_pos hssr hdf) hx
  rw [tStat, div_pow, Real.sq_sqrt hse.le, seSq, ssr_eq_rsq hx.ne' hy.ne', betaHat]
  have h1 : (1 - rsq s x y) ≠ 0 := by linarith
  rw [rsq] at h1 ⊢
  field_simp

/-- **Exact identity**  LR = −T log(1 − R²) = T log(1 + t²/df). -/
theorem lrStat_eq_log_tStat (hx : 0 < Sxx s x) (hy : 0 < Syy s y) (hr : rsq s x y < 1)
    {df : ℝ} (hdf : 0 < df) (T : ℝ) :
    lrStat s x y T = T * Real.log (1 + tStat s x y df ^ 2 / df) := by
  rw [tStat_sq hx hy hr hdf, lrStat]
  have h1 : 0 < 1 - rsq s x y := by linarith
  have : 1 + df * rsq s x y / (1 - rsq s x y) / df = (1 - rsq s x y)⁻¹ := by
    field_simp; ring
  rw [this, Real.log_inv]
  ring

/-- T R² ≤ LR  (from log(1 − r) ≤ −r). -/
theorem T_rsq_le_lrStat (hr : rsq s x y < 1) {T : ℝ} (hT : 0 ≤ T) :
    T * rsq s x y ≤ lrStat s x y T := by
  have h1 : 0 < 1 - rsq s x y := by linarith
  have := Real.log_le_sub_one_of_pos h1
  rw [lrStat]; nlinarith

/-- Elementary bounds  0 ≤ u − log(1+u) ≤ u²  for u ≥ 0. -/
theorem log_one_add_bounds {u : ℝ} (hu : 0 ≤ u) :
    0 ≤ u - Real.log (1 + u) ∧ u - Real.log (1 + u) ≤ u ^ 2 := by
  have h1 : 0 < 1 + u := by linarith
  refine ⟨by linarith [Real.log_le_sub_one_of_pos h1], ?_⟩
  have h2 := Real.one_sub_inv_le_log_of_pos h1
  have h3 : u - (1 - (1 + u)⁻¹) ≤ u ^ 2 := by
    rw [show u - (1 - (1 + u)⁻¹) = u ^ 2 / (1 + u) by field_simp; ring]
    exact div_le_self (sq_nonneg u) (by linarith)
  linarith

/-- LR ≤ T t²/df  (from log(1+u) ≤ u). -/
theorem lrStat_le (hx : 0 < Sxx s x) (hy : 0 < Syy s y) (hr : rsq s x y < 1)
    {df : ℝ} (hdf : 0 < df) {T : ℝ} (hT : 0 ≤ T) :
    lrStat s x y T ≤ T * (tStat s x y df ^ 2 / df) := by
  rw [lrStat_eq_log_tStat hx hy hr hdf]
  have hu : 0 ≤ tStat s x y df ^ 2 / df := div_nonneg (sq_nonneg _) hdf.le
  exact mul_le_mul_of_nonneg_left (by linarith [(log_one_add_bounds hu).1]) hT

/-- **LR ≈ t²**:  |LR − t²| ≤ |T/df − 1|·t² + (T/df)·(t²)²/df. -/
theorem abs_lrStat_sub_tSq_le (hx : 0 < Sxx s x) (hy : 0 < Syy s y) (hr : rsq s x y < 1)
    {df : ℝ} (hdf : 0 < df) {T : ℝ} (hT : 0 ≤ T) :
    |lrStat s x y T - tStat s x y df ^ 2| ≤
      |T / df - 1| * tStat s x y df ^ 2 + T / df * (tStat s x y df ^ 2) ^ 2 / df := by
  rw [lrStat_eq_log_tStat hx hy hr hdf]
  set t2 := tStat s x y df ^ 2
  set u := t2 / df with hu_def
  have hu : 0 ≤ u := div_nonneg (sq_nonneg _) hdf.le
  obtain ⟨b1, b2⟩ := log_one_add_bounds hu
  have split : T * Real.log (1 + u) - t2 = -(T * (u - Real.log (1 + u))) + (T / df - 1) * t2 := by
    rw [hu_def]; field_simp; ring
  have e2 : T * u ^ 2 = T / df * t2 ^ 2 / df := by rw [hu_def]; field_simp
  rw [split]
  calc |-(T * (u - Real.log (1 + u))) + (T / df - 1) * t2|
      ≤ |-(T * (u - Real.log (1 + u)))| + |(T / df - 1) * t2| := abs_add_le _ _
    _ = T * (u - Real.log (1 + u)) + |T / df - 1| * t2 := by
        rw [abs_neg, abs_of_nonneg (mul_nonneg hT b1), abs_mul,
          abs_of_nonneg (show (0:ℝ) ≤ t2 from sq_nonneg _)]
    _ ≤ T * u ^ 2 + |T / df - 1| * t2 := by gcongr
    _ = |T / df - 1| * t2 + T / df * t2 ^ 2 / df := by rw [e2]; ring

/-- **T R² ≈ t²**:  |T R² − t²| ≤ t²·(|T − df| + t²)/df. -/
theorem abs_T_rsq_sub_tSq_le (hx : 0 < Sxx s x) (hy : 0 < Syy s y) (hr : rsq s x y < 1)
    {df : ℝ} (hdf : 0 < df) (T : ℝ) :
    |T * rsq s x y - tStat s x y df ^ 2| ≤
      tStat s x y df ^ 2 * (|T - df| + tStat s x y df ^ 2) / df := by
  have ht := tStat_sq hx hy hr hdf
  set t2 := tStat s x y df ^ 2
  set r := rsq s x y
  have h1 : 0 < 1 - r := by linarith
  -- r = t2 / (df + t2)
  have ht2 : 0 ≤ t2 := sq_nonneg _
  have hden : 0 < df + t2 := by linarith
  have hr' : r = t2 / (df + t2) := by
    rw [ht]; field_simp; ring
  have key : T * r - t2 = t2 * (T - df - t2) / (df + t2) := by
    rw [hr']; field_simp; ring
  rw [key, abs_div, abs_of_pos hden, abs_mul, abs_of_nonneg ht2]
  have h3 : |T - df - t2| ≤ |T - df| + t2 := by
    calc |T - df - t2| ≤ |T - df| + |t2| := abs_sub _ _
      _ = |T - df| + t2 := by rw [abs_of_nonneg ht2]
  calc t2 * |T - df - t2| / (df + t2) ≤ t2 * (|T - df| + t2) / (df + t2) := by gcongr
    _ ≤ t2 * (|T - df| + t2) / df := by
        apply div_le_div_of_nonneg_left (by positivity) hdf (by linarith)

end OLS

end LaggedJohansen
