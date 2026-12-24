/-
Tier 3(A): the one-dimensional reduction for the lagged pair, exact finite-sample linear algebra.

Johansen's procedure on Z_t = (X_t, X_{t-k}) with p lagged differences:
  R₀ₜ = partialled ΔZₜ,   R₁ₜ = partialled Z_{t-1},
  S_ij = Σₜ R_iₜ R_jₜ' (any common scaling),
  eigenvalues λ solve  det(λ S₁₁ − S₁₀ S₀₀⁻¹ S₀₁) = 0.

What is proved here (no `sorry`):

1. **Change of basis.**
   * `det_basis_change`: det(λ·(A S Aᵀ) − A N Aᵀ) = (det A)²·det(λ S − N), so a nonsingular
     change of basis of the lagged levels leaves the eigenvalues unchanged.
   * `N_invariant_R0`: S₁₀Cᵀ (C S₀₀ Cᵀ)⁻¹ C S₀₁ = S₁₀ S₀₀⁻¹ S₀₁ for invertible C (the same for
     the differences).
   * `moment_mulVec`: moments of transformed series are A·S·Bᵀ.
   * `resid_mulVec`: partialling (any linear residual-maker applied to each coordinate series)
     commutes with a fixed linear map, so one can rotate before or after partialling.
   * `rotation`: the matrix (X_{t-1}, X_{t-k-1}) ↦ (D_{t-1}, X_{t-1}), with D = X − X_lag, has det 1.
   * `lagged_diff_eq_sum`: under a random walk, X_{t+k} − X_t = e_{t+1} + … + e_{t+k} exactly.

2. **The 2×2 eigenproblem in the basis (D, X)** (`Moments`).
   With μ := g'S₀₀⁻¹g / S_dd (squared canonical correlation of R₀ with D alone),
   s := h − (S_xd/S_dd)·g (cross moment of R₀ with X after partialling D), S_xx·d the
   partialled moment of X,
     η := s'S₀₀⁻¹s / S_xx·d,   c² := (s'S₀₀⁻¹g)² / (S_dd S_xx·d),
     κ := (s'S₀₀⁻¹s − (s'S₀₀⁻¹g)²/(g'S₀₀⁻¹g)) / S_xx·d   (the part of s orthogonal to g):
   * `charDet_factor`: det(λS₁₁ − N) = S_dd·S_xx·d·(λ² − (μ+η)λ + (μη − c²));
   * `lam1`, `lam2` are its two roots, and the only ones (`charDet_eq_zero_iff`);
   * Vieta: λ₁+λ₂ = μ+η, and **λ₁λ₂ = μη − c² = μκ** (`lam_mul_eq`);
   * interlacing λ₂ ≤ μ ≤ λ₁, 0 ≤ λ₂ ≤ κ ≤ η, λ₁ − μ ≤ η;
   * **the exact reduction** `lam2_eq`: λ₂ = (μ/λ₁)·κ, hence
       |T·λ₂ − T·κ| ≤ (T·κ)·η/μ          (`abs_T_lam2_sub_T_kappa_le`);
   * `one_sub_mul_one_sub`: (1−λ₁)(1−λ₂) = (1−μ)(1−ρ²) with ρ² = η + c²/(1−μ) (the paper's route);
   * `abs_lr_sub_le`: with LR := −T·log(1 − λ₂),
       |LR − τ²| ≤ (2 + 1/μ)·(T κ)·η + |T κ − τ²|   when η ≤ 1/2.

3. **Explicit 2-dimensional R₀** (`Two`): Q(u,v) = u'Σ⁻¹v for Σ = [[a,b],[b,c]]:
   * `Sinv_mul`: the explicit inverse is the inverse;
   * `gram_two`: Q(u,u)Q(v,v) − Q(u,v)² = (u₁v₂ − u₂v₁)²/det Σ (so Gram matrices are PSD and
     κ = (s₁g₂ − s₂g₁)² / (det Σ · Q(g,g) · S_xx·d), `kappa_two`);
   * `sherman_morrison_two`: for Σ_d = Σ − g g'/S_dd,
       s'Σ_d⁻¹s = s'Σ⁻¹s + (s'Σ⁻¹g)²/(S_dd − g'Σ⁻¹g),
     so the paper's ρ² = s'S₀₀·d⁻¹s / S_xx·d equals η + c²/(1−μ) (`rho_sq_two`).
-/
import Mathlib

open Real Matrix

namespace LaggedJohansen
namespace Reduction

/-! ## 1. Change of basis -/

section Basis

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- det(λ·(A S Aᵀ) − A N Aᵀ) = (det A)² · det(λ S − N). -/
theorem det_basis_change (A S N : Matrix n n ℝ) (l : ℝ) :
    det (l • (A * S * Aᵀ) - A * N * Aᵀ) = det A ^ 2 * det (l • S - N) := by
  have h : l • (A * S * Aᵀ) - A * N * Aᵀ = A * (l • S - N) * Aᵀ := by
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul]
  rw [h, det_mul, det_mul, det_transpose]
  ring

/-- Hence the eigenvalues (roots of the determinant) are unchanged when det A ≠ 0. -/
theorem det_basis_change_eq_zero_iff (A S N : Matrix n n ℝ) (hA : det A ≠ 0) (l : ℝ) :
    det (l • (A * S * Aᵀ) - A * N * Aᵀ) = 0 ↔ det (l • S - N) = 0 := by
  rw [det_basis_change]
  constructor
  · intro h
    rcases mul_eq_zero.1 h with h | h
    · exact absurd ((pow_eq_zero_iff two_ne_zero).mp h) hA
    · exact h
  · intro h; rw [h, mul_zero]

/-- Transforming the differences by an invertible C leaves N = S₁₀ S₀₀⁻¹ S₀₁ unchanged. -/
theorem N_invariant_R0 {m : Type*} [Fintype m] [DecidableEq m]
    (C S00 : Matrix n n ℝ) (S01 : Matrix n m ℝ) (hC : IsUnit C.det) :
    (C * S01)ᵀ * (C * S00 * Cᵀ)⁻¹ * (C * S01) = S01ᵀ * S00⁻¹ * S01 := by
  have hCt : IsUnit Cᵀ.det := by rwa [det_transpose]
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, Matrix.transpose_mul]
  calc S01ᵀ * Cᵀ * (Cᵀ⁻¹ * (S00⁻¹ * C⁻¹)) * (C * S01)
      = S01ᵀ * (Cᵀ * Cᵀ⁻¹) * S00⁻¹ * (C⁻¹ * C) * S01 := by
        simp only [Matrix.mul_assoc]
    _ = S01ᵀ * S00⁻¹ * S01 := by
        rw [mul_nonsing_inv _ hCt, nonsing_inv_mul _ hC]; simp [Matrix.mul_assoc]

/-- The sample moment matrix Σₜ uₜ vₜ'. -/
def moment {ι m k : Type*} (s : Finset ι) (u : ι → m → ℝ) (v : ι → k → ℝ) : Matrix m k ℝ :=
  ∑ t ∈ s, vecMulVec (u t) (v t)

/-- Moments of linearly transformed series: Σ (A uₜ)(B vₜ)' = A (Σ uₜ vₜ') Bᵀ. -/
theorem moment_mulVec {ι m k m' k' : Type*} [Fintype m] [Fintype k]
    (s : Finset ι) (A : Matrix m' m ℝ) (B : Matrix k' k ℝ) (u : ι → m → ℝ) (v : ι → k → ℝ) :
    moment s (fun t => A *ᵥ u t) (fun t => B *ᵥ v t) = A * moment s u v * Bᵀ := by
  unfold moment
  rw [Matrix.mul_sum, Matrix.sum_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [vecMulVec_eq Unit, vecMulVec_eq Unit, replicateCol_mulVec, replicateRow_mulVec,
    Matrix.transpose_mul, transpose_replicateCol]
  simp only [Matrix.mul_assoc]

/-- Partialling commutes with fixed linear maps.  `P` is any linear residual-maker on sample
series (e.g. I − W(W'W)⁻¹W' for short-run regressors W), applied coordinatewise. -/
def resid {ι m : Type*} (P : (ι → ℝ) →ₗ[ℝ] (ι → ℝ)) (r : ι → m → ℝ) : ι → m → ℝ :=
  fun t i => P (fun t' => r t' i) t

theorem resid_mulVec {ι m m' : Type*} [Fintype m] (P : (ι → ℝ) →ₗ[ℝ] (ι → ℝ))
    (A : Matrix m' m ℝ) (r : ι → m → ℝ) (t : ι) :
    resid P (fun t' => A *ᵥ r t') t = A *ᵥ resid P r t := by
  funext i
  simp only [resid, mulVec, dotProduct]
  have : (fun t' => ∑ j, A i j * r t' j) = ∑ j, A i j • (fun t' => r t' j) := by
    funext t'; simp [Finset.sum_apply]
  rw [this, map_sum]
  simp [Finset.sum_apply, map_smul]

/-- The rotation (X_{t-1}, X_{t-k-1}) ↦ (D_{t-1}, X_{t-1}) with D = X_{t-1} − X_{t-k-1}. -/
def rotation : Matrix (Fin 2) (Fin 2) ℝ := !![1, -1; 1, 0]

theorem rotation_det : det rotation = 1 := by
  simp [rotation, det_fin_two_of]

theorem rotation_mulVec (x xl : ℝ) : rotation *ᵥ ![x, xl] = ![x - xl, x] := by
  ext i; fin_cases i <;> simp [rotation, mulVec, dotProduct, Fin.sum_univ_two] <;> ring

/-- Under a random walk X_{t+1} = X_t + e_{t+1}, the lagged difference is a finite sum of
shocks: X_{t+k} − X_t = Σ_{j<k} e_{t+1+j}. This is why (1, −1) cointegrates under H₀. -/
theorem lagged_diff_eq_sum (X e : ℕ → ℝ) (h : ∀ t, X (t + 1) = X t + e (t + 1)) (t k : ℕ) :
    X (t + k) - X t = ∑ j ∈ Finset.range k, e (t + 1 + j) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ← ih, show t + (k + 1) = (t + k) + 1 by ring, h (t + k),
      show t + 1 + k = t + k + 1 by ring]
    ring

end Basis

/-! ## 2. The 2×2 eigenproblem in the basis (D, X) -/

/-- Sufficient statistics of the Johansen problem after rotating the lagged levels to (D, X).
`Ngg = g'S₀₀⁻¹g`, `Ngh = g'S₀₀⁻¹h`, `Nhh = h'S₀₀⁻¹h` where g = S₀,D and h = S₀,X.
(The differences R₀ may have any dimension; only this Gram matrix enters.) -/
structure Moments where
  Sdd : ℝ
  Sxd : ℝ
  Sxx : ℝ
  Ngg : ℝ
  Ngh : ℝ
  Nhh : ℝ

namespace Moments

variable (M : Moments)

/-- Regression coefficient of X on D. -/
noncomputable def beta : ℝ := M.Sxd / M.Sdd
/-- Moment of X after partialling D:  S_xx·d = S_xx − S_xd²/S_dd. -/
noncomputable def Sxxd : ℝ := M.Sxx - M.Sxd ^ 2 / M.Sdd
/-- s'S₀₀⁻¹g with s = h − βg. -/
noncomputable def Qsg : ℝ := M.Ngh - M.beta * M.Ngg
/-- s'S₀₀⁻¹s with s = h − βg. -/
noncomputable def Qss : ℝ := M.Nhh - 2 * M.beta * M.Ngh + M.beta ^ 2 * M.Ngg
/-- Squared canonical correlation of R₀ with the stationary direction D alone. -/
noncomputable def mu : ℝ := M.Ngg / M.Sdd
/-- Partial R²-type quantity of the trend direction (uses S₀₀⁻¹). -/
noncomputable def eta : ℝ := M.Qss / M.Sxxd
/-- c² = (s'S₀₀⁻¹g)² / (S_dd S_xx·d). -/
noncomputable def csq : ℝ := M.Qsg ^ 2 / (M.Sdd * M.Sxxd)
/-- κ: the part of s orthogonal (in S₀₀⁻¹) to g, normalised by S_xx·d. -/
noncomputable def kappa : ℝ := (M.Qss - M.Qsg ^ 2 / M.Ngg) / M.Sxxd
/-- The paper's ρ² (partial correlation after partialling D from both sides). -/
noncomputable def rhoSq : ℝ := M.eta + M.csq / (1 - M.mu)

/-- Johansen's determinant det(λS₁₁ − N), S₁₁ = [[S_dd, S_xd],[S_xd, S_xx]],
N = [[Ngg, Ngh],[Ngh, Nhh]]. -/
def charDet (l : ℝ) : ℝ := (l * M.Sdd - M.Ngg) * (l * M.Sxx - M.Nhh) - (l * M.Sxd - M.Ngh) ^ 2

theorem charDet_eq_det (l : ℝ) :
    det (l • !![M.Sdd, M.Sxd; M.Sxd, M.Sxx] - !![M.Ngg, M.Ngh; M.Ngh, M.Nhh]) = M.charDet l := by
  rw [Matrix.det_fin_two, charDet]
  simp
  ring

noncomputable def disc : ℝ := (M.mu - M.eta) ^ 2 + 4 * M.csq
/-- Largest Johansen eigenvalue. -/
noncomputable def lam1 : ℝ := (M.mu + M.eta + Real.sqrt M.disc) / 2
/-- Second (smallest) Johansen eigenvalue: the one in the r ≤ 1 statistic. -/
noncomputable def lam2 : ℝ := (M.mu + M.eta - Real.sqrt M.disc) / 2

/-- Regularity: positive moments and a PSD Gram matrix (automatic when S₀₀ is positive definite,
see `Two.gram_two`). -/
structure Regular : Prop where
  Sdd_pos : 0 < M.Sdd
  Sxxd_pos : 0 < M.Sxxd
  gram : M.Ngh ^ 2 ≤ M.Ngg * M.Nhh

variable {M}

/-- The Gram determinant is unchanged by s = h − βg. -/
theorem gram_s : M.Ngg * M.Qss - M.Qsg ^ 2 = M.Ngg * M.Nhh - M.Ngh ^ 2 := by
  unfold Qss Qsg; ring

/-- **Characteristic polynomial**: det(λS₁₁ − N) = S_dd·S_xx·d·(λ² − (μ+η)λ + (μη − c²)). -/
theorem charDet_factor (hd : M.Sdd ≠ 0) (hx : M.Sxxd ≠ 0) (l : ℝ) :
    M.charDet l = M.Sdd * M.Sxxd * (l ^ 2 - (M.mu + M.eta) * l + (M.mu * M.eta - M.csq)) := by
  have hSxx : M.Sxx = M.Sxxd + M.Sxd ^ 2 / M.Sdd := by unfold Sxxd; ring
  unfold charDet mu eta csq Qss Qsg beta
  rw [hSxx]
  field_simp
  ring

theorem csq_nonneg (h : M.Regular) : 0 ≤ M.csq :=
  div_nonneg (sq_nonneg _) (mul_nonneg h.Sdd_pos.le h.Sxxd_pos.le)

theorem disc_nonneg (h : M.Regular) : 0 ≤ M.disc :=
  add_nonneg (sq_nonneg _) (mul_nonneg (by norm_num) (csq_nonneg h))

theorem lam_add_eq : M.lam1 + M.lam2 = M.mu + M.eta := by unfold lam1 lam2; ring

theorem lam_mul_eq' (h : M.Regular) : M.lam1 * M.lam2 = M.mu * M.eta - M.csq := by
  have hs := Real.sq_sqrt (disc_nonneg h)
  unfold lam1 lam2
  have : (M.mu + M.eta + √M.disc) / 2 * ((M.mu + M.eta - √M.disc) / 2)
      = ((M.mu + M.eta) ^ 2 - √M.disc ^ 2) / 4 := by ring
  rw [this, hs, disc]; ring

/-- μη − c² = μκ (needs g'S₀₀⁻¹g ≠ 0). -/
theorem mu_eta_sub_csq (h : M.Regular) (hg : M.Ngg ≠ 0) :
    M.mu * M.eta - M.csq = M.mu * M.kappa := by
  have := h.Sdd_pos.ne'; have := h.Sxxd_pos.ne'
  unfold mu eta csq kappa
  field_simp

/-- **Vieta**: λ₁λ₂ = μκ. -/
theorem lam_mul_eq (h : M.Regular) (hg : M.Ngg ≠ 0) : M.lam1 * M.lam2 = M.mu * M.kappa := by
  rw [lam_mul_eq' h, mu_eta_sub_csq h hg]

/-- The quadratic factors through the two roots. -/
theorem quad_factor (h : M.Regular) (l : ℝ) :
    l ^ 2 - (M.mu + M.eta) * l + (M.mu * M.eta - M.csq) = (l - M.lam1) * (l - M.lam2) := by
  rw [← lam_mul_eq' h, ← lam_add_eq]; ring

/-- λ₁ and λ₂ are exactly the Johansen eigenvalues (the roots of det(λS₁₁ − N)). -/
theorem charDet_eq_zero_iff (h : M.Regular) (l : ℝ) :
    M.charDet l = 0 ↔ l = M.lam1 ∨ l = M.lam2 := by
  rw [charDet_factor h.Sdd_pos.ne' h.Sxxd_pos.ne', quad_factor h]
  have hc : M.Sdd * M.Sxxd ≠ 0 := mul_ne_zero h.Sdd_pos.ne' h.Sxxd_pos.ne'
  simp [hc, sub_eq_zero]

theorem mu_pos (h : M.Regular) (hg : 0 < M.Ngg) : 0 < M.mu := div_pos hg h.Sdd_pos

theorem kappa_nonneg (h : M.Regular) (hg : 0 < M.Ngg) : 0 ≤ M.kappa := by
  have hk : M.Qss - M.Qsg ^ 2 / M.Ngg = (M.Ngg * M.Qss - M.Qsg ^ 2) / M.Ngg := by
    field_simp
  unfold kappa
  rw [hk, gram_s]
  exact div_nonneg (div_nonneg (by linarith [h.gram]) hg.le) h.Sxxd_pos.le

/-- η = κ + c²/μ. -/
theorem eta_eq (h : M.Regular) (hg : 0 < M.Ngg) : M.eta = M.kappa + M.csq / M.mu := by
  have := h.Sdd_pos.ne'; have := h.Sxxd_pos.ne'; have := hg.ne'
  unfold eta kappa csq mu
  field_simp
  ring

theorem kappa_le_eta (h : M.Regular) (hg : 0 < M.Ngg) : M.kappa ≤ M.eta := by
  rw [eta_eq h hg]
  have := div_nonneg (csq_nonneg h) (mu_pos h hg).le
  linarith

theorem sqrt_disc_ge (h : M.Regular) : |M.mu - M.eta| ≤ Real.sqrt M.disc := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (by have := csq_nonneg h; unfold disc; linarith)

/-- Interlacing, upper: μ ≤ λ₁. -/
theorem mu_le_lam1 (h : M.Regular) : M.mu ≤ M.lam1 := by
  have := sqrt_disc_ge h
  have := le_abs_self (M.mu - M.eta)
  unfold lam1; linarith

/-- Interlacing, lower: λ₂ ≤ μ. -/
theorem lam2_le_mu (h : M.Regular) : M.lam2 ≤ M.mu := by
  have := sqrt_disc_ge h
  have := neg_abs_le (M.mu - M.eta)
  unfold lam2; linarith

theorem lam1_pos (h : M.Regular) (hg : 0 < M.Ngg) : 0 < M.lam1 :=
  lt_of_lt_of_le (mu_pos h hg) (mu_le_lam1 h)

/-- **The exact one-dimensional reduction**: λ₂ = (μ/λ₁)·κ. -/
theorem lam2_eq (h : M.Regular) (hg : 0 < M.Ngg) : M.lam2 = M.mu / M.lam1 * M.kappa := by
  have h1 := lam1_pos h hg
  have := lam_mul_eq h hg.ne'
  field_simp
  linarith

theorem lam2_nonneg (h : M.Regular) (hg : 0 < M.Ngg) : 0 ≤ M.lam2 := by
  rw [lam2_eq h hg]
  exact mul_nonneg (div_nonneg (mu_pos h hg).le (lam1_pos h hg).le) (kappa_nonneg h hg)

theorem lam2_le_kappa (h : M.Regular) (hg : 0 < M.Ngg) : M.lam2 ≤ M.kappa := by
  rw [lam2_eq h hg]
  have : M.mu / M.lam1 ≤ 1 := (div_le_one (lam1_pos h hg)).2 (mu_le_lam1 h)
  exact mul_le_of_le_one_left (kappa_nonneg h hg) this

theorem lam2_le_eta (h : M.Regular) (hg : 0 < M.Ngg) : M.lam2 ≤ M.eta :=
  (lam2_le_kappa h hg).trans (kappa_le_eta h hg)

theorem lam1_sub_mu_le_eta (h : M.Regular) (hg : 0 < M.Ngg) : M.lam1 - M.mu ≤ M.eta := by
  have := lam_add_eq (M := M); have := lam2_nonneg h hg; linarith

/-- **|Tλ₂ − Tκ| ≤ (Tκ)·η/μ**: the r ≤ 1 eigenvalue, scaled by T, equals T·κ up to a term
that vanishes when Tκ = O_p(1), η → 0 and μ stays away from 0. -/
theorem abs_T_lam2_sub_T_kappa_le (h : M.Regular) (hg : 0 < M.Ngg) {T : ℝ} (hT : 0 ≤ T) :
    |T * M.lam2 - T * M.kappa| ≤ T * M.kappa * M.eta / M.mu := by
  have hl1 := lam1_pos h hg
  have hmu := mu_pos h hg
  have hk := kappa_nonneg h hg
  have hd : T * M.kappa - T * M.lam2 = T * M.kappa * (M.lam1 - M.mu) / M.lam1 := by
    rw [lam2_eq h hg]; field_simp
  have hnn : 0 ≤ T * M.kappa - T * M.lam2 := by
    rw [hd]; exact div_nonneg (mul_nonneg (mul_nonneg hT hk)
      (by linarith [mu_le_lam1 h])) hl1.le
  rw [abs_sub_comm, abs_of_nonneg hnn, hd]
  have hTk : 0 ≤ T * M.kappa := mul_nonneg hT hk
  calc T * M.kappa * (M.lam1 - M.mu) / M.lam1 ≤ T * M.kappa * M.eta / M.lam1 := by
        gcongr; exact lam1_sub_mu_le_eta h hg
    _ ≤ T * M.kappa * M.eta / M.mu := by
        apply div_le_div_of_nonneg_left _ hmu (mu_le_lam1 h)
        exact mul_nonneg hTk (le_trans hk (kappa_le_eta h hg))

/-- The paper's route: (1 − λ₁)(1 − λ₂) = (1 − μ)(1 − ρ²) (determinant chain rule), μ ≠ 1. -/
theorem one_sub_mul_one_sub (h : M.Regular) (hmu : M.mu ≠ 1) :
    (1 - M.lam1) * (1 - M.lam2) = (1 - M.mu) * (1 - M.rhoSq) := by
  have h1 : (1 : ℝ) - M.mu ≠ 0 := sub_ne_zero.2 (Ne.symm hmu)
  have e : (1 - M.lam1) * (1 - M.lam2) = 1 - (M.lam1 + M.lam2) + M.lam1 * M.lam2 := by ring
  rw [e, lam_add_eq, lam_mul_eq' h, rhoSq]
  field_simp
  ring

/-- ρ² − κ = c²/(μ(1−μ)) ≥ 0: the paper's ρ² overshoots κ by a term of order c². In the
lagged pair, c² is O_p(T⁻²)·T only thanks to the sketch's "key lemma" (Σcⱼ = 0); the route
through κ (`lam2_eq`) does not need it. -/
theorem rhoSq_sub_kappa (h : M.Regular) (hg : 0 < M.Ngg) (hmu : M.mu ≠ 1) :
    M.rhoSq - M.kappa = M.csq / (M.mu * (1 - M.mu)) := by
  have h1 : (1 : ℝ) - M.mu ≠ 0 := sub_ne_zero.2 (Ne.symm hmu)
  have h2 := (mu_pos h hg).ne'
  rw [rhoSq, eta_eq h hg]
  field_simp
  ring

/-! ### From λ₂ to the likelihood-ratio statistic -/

/-- 0 ≤ −log(1−x) − x ≤ x²/(1−x) for 0 ≤ x < 1. -/
theorem neg_log_one_sub_bounds {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x < 1) :
    0 ≤ -Real.log (1 - x) - x ∧ -Real.log (1 - x) - x ≤ x ^ 2 / (1 - x) := by
  have hpos : 0 < 1 - x := by linarith
  refine ⟨by linarith [Real.log_le_sub_one_of_pos hpos], ?_⟩
  have h := Real.log_le_sub_one_of_pos (inv_pos.2 hpos)
  rw [Real.log_inv] at h
  have : (1 - x)⁻¹ - 1 - x = x ^ 2 / (1 - x) := by field_simp; ring
  linarith

/-- **LR ≈ τ²**: with LR = −T log(1 − λ₂) and any τ,
  |LR − τ²| ≤ (2 + 1/μ)·(Tκ)·η + |Tκ − τ²|  whenever η ≤ 1/2. -/
theorem abs_lr_sub_le (h : M.Regular) (hg : 0 < M.Ngg) {T : ℝ} (hT : 0 ≤ T)
    (heta : M.eta ≤ 1 / 2) (tau : ℝ) :
    |-T * Real.log (1 - M.lam2) - tau ^ 2| ≤
      (2 + 1 / M.mu) * (T * M.kappa) * M.eta + |T * M.kappa - tau ^ 2| := by
  have hl0 := lam2_nonneg h hg
  have hle := lam2_le_eta h hg
  have hlk := lam2_le_kappa h hg
  have hk := kappa_nonneg h hg
  have hmu := mu_pos h hg
  have hl1 : M.lam2 < 1 := by linarith
  obtain ⟨b0, b1⟩ := neg_log_one_sub_bounds hl0 hl1
  -- |LR − Tλ₂| ≤ 2 (Tκ) η
  have hA : |-T * Real.log (1 - M.lam2) - T * M.lam2| ≤ 2 * (T * M.kappa) * M.eta := by
    have e : -T * Real.log (1 - M.lam2) - T * M.lam2 = T * (-Real.log (1 - M.lam2) - M.lam2) := by
      ring
    rw [e, abs_of_nonneg (mul_nonneg hT b0)]
    have h2 : M.lam2 ^ 2 / (1 - M.lam2) ≤ 2 * M.lam2 * M.lam2 := by
      rw [div_le_iff₀ (by linarith)]; nlinarith
    calc T * (-Real.log (1 - M.lam2) - M.lam2) ≤ T * (2 * M.lam2 * M.lam2) :=
          mul_le_mul_of_nonneg_left (b1.trans h2) hT
      _ ≤ T * (2 * M.kappa * M.eta) := by
          apply mul_le_mul_of_nonneg_left _ hT
          have := mul_le_mul hlk hle hl0 hk
          nlinarith
      _ = 2 * (T * M.kappa) * M.eta := by ring
  have hB := abs_T_lam2_sub_T_kappa_le h hg hT
  have hB' : T * M.kappa * M.eta / M.mu = 1 / M.mu * (T * M.kappa) * M.eta := by ring
  calc |-T * Real.log (1 - M.lam2) - tau ^ 2|
      = |(-T * Real.log (1 - M.lam2) - T * M.lam2) + (T * M.lam2 - T * M.kappa)
          + (T * M.kappa - tau ^ 2)| := by ring_nf
    _ ≤ |-T * Real.log (1 - M.lam2) - T * M.lam2| + |T * M.lam2 - T * M.kappa|
          + |T * M.kappa - tau ^ 2| := abs_add_three _ _ _
    _ ≤ 2 * (T * M.kappa) * M.eta + 1 / M.mu * (T * M.kappa) * M.eta
          + |T * M.kappa - tau ^ 2| := by rw [← hB']; gcongr
    _ = (2 + 1 / M.mu) * (T * M.kappa) * M.eta + |T * M.kappa - tau ^ 2| := by ring

end Moments

/-! ## 3. Explicit two-dimensional differences R₀ (the lagged pair has R₀ₜ ∈ ℝ²) -/

namespace Two

/-- u'Σ⁻¹v for Σ = [[a,b],[b,c]], written with the explicit inverse. -/
noncomputable def Q (a b c : ℝ) (u v : Fin 2 → ℝ) : ℝ :=
  (c * u 0 * v 0 - b * (u 0 * v 1 + u 1 * v 0) + a * u 1 * v 1) / (a * c - b ^ 2)

/-- Numerator of Q: u' adj(Σ) v. -/
def qn (a b c : ℝ) (u v : Fin 2 → ℝ) : ℝ :=
  c * u 0 * v 0 - b * (u 0 * v 1 + u 1 * v 0) + a * u 1 * v 1

/-- The explicit inverse used in `Q` is the inverse of Σ. -/
theorem Sinv_mul (a b c : ℝ) (hdet : a * c - b ^ 2 ≠ 0) :
    !![a, b; b, c] * ((a * c - b ^ 2)⁻¹ • !![c, -b; -b, a]) = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring

theorem Q_eq_dot (a b c : ℝ) (u v : Fin 2 → ℝ) :
    Q a b c u v = u ⬝ᵥ (((a * c - b ^ 2)⁻¹ • !![c, -b; -b, a]) *ᵥ v) := by
  simp [Q, dotProduct, mulVec, Fin.sum_univ_two]
  ring

/-- **Gram identity in two dimensions**: Q(u,u)Q(v,v) − Q(u,v)² = (u₁v₂ − u₂v₁)²/det Σ. -/
theorem gram_two (a b c : ℝ) (hdet : a * c - b ^ 2 ≠ 0) (u v : Fin 2 → ℝ) :
    Q a b c u u * Q a b c v v - Q a b c u v ^ 2 = (u 0 * v 1 - u 1 * v 0) ^ 2 / (a * c - b ^ 2) := by
  have key : (c * u 0 * u 0 - b * (u 0 * u 1 + u 1 * u 0) + a * u 1 * u 1) *
      (c * v 0 * v 0 - b * (v 0 * v 1 + v 1 * v 0) + a * v 1 * v 1) -
      (c * u 0 * v 0 - b * (u 0 * v 1 + u 1 * v 0) + a * u 1 * v 1) ^ 2 =
      (a * c - b ^ 2) * (u 0 * v 1 - u 1 * v 0) ^ 2 := by ring
  unfold Q
  rw [div_mul_div_comm, div_pow, ← sq, ← sub_div, key, sq (a * c - b ^ 2),
    mul_div_mul_left _ _ hdet]

/-- Hence the Gram matrix is PSD when det Σ > 0 (Σ positive definite). -/
theorem gram_two_nonneg (a b c : ℝ) (hdet : 0 < a * c - b ^ 2) (u v : Fin 2 → ℝ) :
    Q a b c u v ^ 2 ≤ Q a b c u u * Q a b c v v := by
  have := gram_two a b c hdet.ne' u v
  have : 0 ≤ (u 0 * v 1 - u 1 * v 0) ^ 2 / (a * c - b ^ 2) := div_nonneg (sq_nonneg _) hdet.le
  linarith

/-- Build the `Moments` record from Σ = S₀₀, g = S₀,D, h = S₀,X and the regressor moments. -/
noncomputable def mk (a b c : ℝ) (g h : Fin 2 → ℝ) (Sdd Sxd Sxx : ℝ) : Moments :=
  ⟨Sdd, Sxd, Sxx, Q a b c g g, Q a b c g h, Q a b c h h⟩

theorem mk_regular (a b c : ℝ) (hdet : 0 < a * c - b ^ 2) (g h : Fin 2 → ℝ) {Sdd Sxd Sxx : ℝ}
    (hd : 0 < Sdd) (hx : 0 < Sxx - Sxd ^ 2 / Sdd) : (mk a b c g h Sdd Sxd Sxx).Regular :=
  ⟨hd, hx, by
    have := gram_two_nonneg a b c hdet g h
    simpa [mk] using this⟩

/-- **κ explicitly** (2-dim R₀): κ = (s₁g₂ − s₂g₁)² / (det Σ · Q(g,g) · S_xx·d), with
s = h − βg. Only the component of s orthogonal to g survives. In the lagged pair g → (0, σ²),
so κ → s₁²/(σ²·S_xx·d): the Dickey–Fuller R², and s₂ only needs to be bounded. -/
theorem kappa_two (a b c : ℝ) (hdet : a * c - b ^ 2 ≠ 0) (g h : Fin 2 → ℝ) (Sdd Sxd Sxx : ℝ)
    (hg : Q a b c g g ≠ 0) :
    let M := mk a b c g h Sdd Sxd Sxx
    M.kappa = ((h 0 - M.beta * g 0) * g 1 - (h 1 - M.beta * g 1) * g 0) ^ 2 /
      ((a * c - b ^ 2) * Q a b c g g * M.Sxxd) := by
  intro M
  have hs : M.Qss = Q a b c (fun i => h i - M.beta * g i) (fun i => h i - M.beta * g i) := by
    simp only [Moments.Qss, M, mk, Q]; field_simp; ring
  have hsg : M.Qsg = Q a b c (fun i => h i - M.beta * g i) g := by
    simp only [Moments.Qsg, M, mk, Q]; field_simp; ring
  have hgg : M.Ngg = Q a b c g g := rfl
  have key := gram_two a b c hdet (fun i => h i - M.beta * g i) g
  simp only [Moments.kappa]
  rw [hs, hsg, hgg]
  set qs := Q a b c (fun i => h i - M.beta * g i) (fun i => h i - M.beta * g i)
  set qsg := Q a b c (fun i => h i - M.beta * g i) g
  set qg := Q a b c g g
  have e : qs - qsg ^ 2 / qg = (qs * qg - qsg ^ 2) / qg := by field_simp
  rw [e, key, div_div, div_div]
  ring

theorem Q_eq_qn (a b c : ℝ) (u v : Fin 2 → ℝ) : Q a b c u v = qn a b c u v / (a * c - b ^ 2) :=
  rfl

/-- **Sherman–Morrison, 2×2**: with Σ_d = Σ − g g'/S_dd (S₀₀ after partialling D),
s'Σ_d⁻¹s = s'Σ⁻¹s + (s'Σ⁻¹g)²/(S_dd − g'Σ⁻¹g). -/
theorem sherman_morrison_two (a b c Sdd : ℝ) (g s : Fin 2 → ℝ) (hdet : a * c - b ^ 2 ≠ 0)
    (hd : Sdd ≠ 0) (hgg : Sdd - Q a b c g g ≠ 0) :
    Q (a - g 0 ^ 2 / Sdd) (b - g 0 * g 1 / Sdd) (c - g 1 ^ 2 / Sdd) s s =
      Q a b c s s + Q a b c s g ^ 2 / (Sdd - Q a b c g g) := by
  have h1 : qn (a - g 0 ^ 2 / Sdd) (b - g 0 * g 1 / Sdd) (c - g 1 ^ 2 / Sdd) s s
      = (qn a b c s s * Sdd - (g 1 * s 0 - g 0 * s 1) ^ 2) / Sdd := by
    unfold qn; field_simp; ring
  have h2 : (a - g 0 ^ 2 / Sdd) * (c - g 1 ^ 2 / Sdd) - (b - g 0 * g 1 / Sdd) ^ 2
      = ((a * c - b ^ 2) * Sdd - qn a b c g g) / Sdd := by
    unfold qn; field_simp; ring
  have key : qn a b c s s * qn a b c g g - qn a b c s g ^ 2
      = (a * c - b ^ 2) * (g 1 * s 0 - g 0 * s 1) ^ 2 := by
    unfold qn; ring
  simp only [Q_eq_qn] at hgg ⊢
  rw [h1, h2]
  generalize a * c - b ^ 2 = D at hdet hgg key ⊢
  generalize qn a b c s s = qs at key ⊢
  generalize qn a b c g g = qg at hgg key ⊢
  generalize qn a b c s g = qsg at key ⊢
  generalize (g 1 * s 0 - g 0 * s 1) = w at key ⊢
  have hE : D * Sdd - qg ≠ 0 := by
    intro h0; apply hgg; field_simp; linarith
  rw [div_div_div_cancel_right₀ hd]
  rw [show Sdd - qg / D = (D * Sdd - qg) / D by field_simp]
  rw [show (qsg / D) ^ 2 / ((D * Sdd - qg) / D) = qsg ^ 2 / (D * (D * Sdd - qg)) by
    field_simp]
  rw [div_add_div _ _ hdet (mul_ne_zero hdet hE),
    div_eq_div_iff hE (mul_ne_zero hdet (mul_ne_zero hdet hE))]
  linear_combination (D * (D * Sdd - qg)) * key

/-- The paper's ρ² := s'S₀₀·d⁻¹s / S_xx·d agrees with `rhoSq` = η + c²/(1−μ). -/
theorem rho_sq_two (a b c : ℝ) (hdet : a * c - b ^ 2 ≠ 0) (g h : Fin 2 → ℝ) (Sdd Sxd Sxx : ℝ)
    (hd : Sdd ≠ 0) (hgg : Sdd - Q a b c g g ≠ 0) :
    let M := mk a b c g h Sdd Sxd Sxx
    let s : Fin 2 → ℝ := fun i => h i - M.beta * g i
    Q (a - g 0 ^ 2 / Sdd) (b - g 0 * g 1 / Sdd) (c - g 1 ^ 2 / Sdd) s s / M.Sxxd = M.rhoSq := by
  intro M s
  rw [sherman_morrison_two a b c Sdd g s hdet hd hgg]
  have hs : M.Qss = Q a b c s s := by
    simp only [Moments.Qss, M, mk, Q, s]; field_simp; ring
  have hsg : M.Qsg = Q a b c s g := by
    simp only [Moments.Qsg, M, mk, Q, s]; field_simp; ring
  have hmu : 1 - M.mu = (Sdd - Q a b c g g) / Sdd := by
    simp only [Moments.mu, M, mk]; field_simp
  simp only [Moments.rhoSq, Moments.eta, Moments.csq]
  rw [hs, hsg, hmu]
  have hS : M.Sdd = Sdd := rfl
  rw [hS]
  by_cases hx : M.Sxxd = 0
  · simp [hx]
  field_simp

end Two

end Reduction
end LaggedJohansen
