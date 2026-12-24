/-
Tier 7: the vector version, exact form.

Setting. Y_t is an n-dimensional series. The stacked system is Z_t = (Y_t, Y_{t-k}). Johansen's
procedure with p lagged differences regresses ΔZ_t and Z_{t-1} on W = (1, ΔZ_{t-1}, …, ΔZ_{t-p})
and solves det(λ S₁₁ − S₁₀ S₀₀⁻¹ S₀₁) = 0 for the residual moment matrices.

Write the blocks as
  A  = ΔY_t,   C = ΔY_{t-k}            (the two halves of ΔZ_t),
  X  = Y_{t-1}, D = Y_{t-1} − Y_{t-1-k} (Z_{t-1} in a rotated basis).
Since D = ΔY_{t-1} + ⋯ + ΔY_{t-k}, when p = k − 1 every term except ΔY_{t-k} = C is one of the
partialled regressors, so the residual of D equals the residual of C. The stacked moment matrices
then share a block, and this file proves, for arbitrary block sizes and arbitrary real moment
blocks (no symmetry or positivity assumed):

* `det_stacked_shared`: the stacked characteristic determinant equals
  (λ − 1)^{dim C} · det(S_cc)² · (the characteristic determinant after partialling C out).
  So the stacked system has dim C eigenvalues equal to 1, and its other eigenvalues are exactly
  those of the system (A, X) with C added to the partialled regressors: Johansen on Y_t with
  2k − 1 lagged differences.
* `stacked_root_iff`: for λ ≠ 1 the two systems have the same roots.
* `stacked_data_identity`: the same statement for data matrices and any symmetric residual
  maker M with M·D = M·C; the right-hand side uses the residual maker `resid M C`, which
  annihilates C (`resid_mul_self`) and everything M annihilates (`resid_mul_of_mul_zero`).
* `lag_block`: M·D = M·C whenever D − C lies in the span of regressors that M annihilates.
* `pencil_congr`: the characteristic determinant only changes by a nonzero factor under a change
  of basis of ΔZ_t and of Z_{t-1}, so working with (Y_{t-1}, D) instead of (Y_{t-1}, Y_{t-1-k})
  loses nothing.

The characteristic determinant is written without inverses as
`pencil S₀₀ S₀₁ S₁₀ S₁₁ λ = det [[S₀₀, S₀₁], [S₁₀, λ S₁₁]]`, which equals
det S₀₀ · det(λ S₁₁ − S₁₀ S₀₀⁻¹ S₀₁) when S₀₀ is invertible (`pencil_eq`).

`scripts/exact_vector_check.py` confirms the full chain on data to 1e-12 for n = 1, 2, 3.
-/
import Mathlib

open Matrix

namespace LaggedJohansen
namespace VectorExact

/-- Johansen's characteristic determinant in inverse-free form. -/
noncomputable def pencil {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (S00 : Matrix m m ℝ) (S01 : Matrix m n ℝ) (S10 : Matrix n m ℝ) (S11 : Matrix n n ℝ)
    (l : ℝ) : ℝ :=
  (fromBlocks S00 S01 S10 (l • S11)).det

/-- The inverse-free determinant is det S₀₀ times the usual det(λ S₁₁ − S₁₀ S₀₀⁻¹ S₀₁). -/
theorem pencil_eq {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (S00 : Matrix m m ℝ) (S01 : Matrix m n ℝ) (S10 : Matrix n m ℝ) (S11 : Matrix n n ℝ)
    (h : IsUnit S00.det) (l : ℝ) :
    pencil S00 S01 S10 S11 l = S00.det * (l • S11 - S10 * S00⁻¹ * S01).det := by
  haveI := Matrix.invertibleOfIsUnitDet S00 h
  rw [pencil, Matrix.det_fromBlocks₁₁, Matrix.invOf_eq_nonsing_inv]

/-- A change of basis of ΔZ_t (by Q) and of Z_{t-1} (by P) multiplies the characteristic
determinant by det(Q)² det(P)². -/
theorem pencil_congr {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (S00 : Matrix m m ℝ) (S01 : Matrix m n ℝ) (S10 : Matrix n m ℝ) (S11 : Matrix n n ℝ)
    (Q : Matrix m m ℝ) (P : Matrix n n ℝ) (l : ℝ) :
    pencil (Qᵀ * S00 * Q) (Qᵀ * S01 * P) (Pᵀ * S10 * Q) (Pᵀ * S11 * P) l
      = Q.det ^ 2 * P.det ^ 2 * pencil S00 S01 S10 S11 l := by
  unfold pencil
  have h : fromBlocks (Qᵀ * S00 * Q) (Qᵀ * S01 * P) (Pᵀ * S10 * Q) (l • (Pᵀ * S11 * P))
      = fromBlocks Qᵀ 0 0 Pᵀ * fromBlocks S00 S01 S10 (l • S11) * fromBlocks Q 0 0 P := by
    simp [fromBlocks_multiply, Matrix.mul_assoc]
  rw [h, Matrix.det_mul, Matrix.det_mul]
  simp only [Matrix.det_fromBlocks_zero₂₁, Matrix.det_transpose]
  ring

/-- det [[P' + H₁ D H₂, H₁ D], [D H₂, D]] = det P' · det D. -/
theorem block_factor {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (P' : Matrix m m ℝ) (D : Matrix n n ℝ) (H₁ : Matrix m n ℝ) (H₂ : Matrix n m ℝ) :
    (fromBlocks (P' + H₁ * D * H₂) (H₁ * D) (D * H₂) D).det = P'.det * D.det := by
  have h : fromBlocks (P' + H₁ * D * H₂) (H₁ * D) (D * H₂) D
      = fromBlocks 1 H₁ 0 1 * fromBlocks P' 0 0 D * fromBlocks 1 0 H₂ 1 := by
    simp [fromBlocks_multiply, Matrix.mul_assoc]
  rw [h, Matrix.det_mul, Matrix.det_mul]
  simp

variable {a c x : Type*} [Fintype a] [Fintype c] [Fintype x]
  [DecidableEq a] [DecidableEq c] [DecidableEq x]

/-- Regroup the four blocks so that the two copies of the shared block sit together. -/
def regroup (a c x : Type*) : (a ⊕ x) ⊕ (c ⊕ c) ≃ (a ⊕ c) ⊕ (x ⊕ c) where
  toFun := fun
    | Sum.inl (Sum.inl i) => Sum.inl (Sum.inl i)
    | Sum.inl (Sum.inr j) => Sum.inr (Sum.inl j)
    | Sum.inr (Sum.inl k) => Sum.inl (Sum.inr k)
    | Sum.inr (Sum.inr k) => Sum.inr (Sum.inr k)
  invFun := fun
    | Sum.inl (Sum.inl i) => Sum.inl (Sum.inl i)
    | Sum.inl (Sum.inr k) => Sum.inr (Sum.inl k)
    | Sum.inr (Sum.inl j) => Sum.inl (Sum.inr j)
    | Sum.inr (Sum.inr k) => Sum.inr (Sum.inr k)
  left_inv := by rintro ((i | j) | (k | k)) <;> rfl
  right_inv := by rintro ((i | k) | (j | k)) <;> rfl

theorem regroup_blocks (Saa : Matrix a a ℝ) (Sac : Matrix a c ℝ) (Sax : Matrix a x ℝ)
    (Sca : Matrix c a ℝ) (Scc : Matrix c c ℝ) (Scx : Matrix c x ℝ)
    (Sxa : Matrix x a ℝ) (Sxc : Matrix x c ℝ) (Sxx : Matrix x x ℝ) (l : ℝ) :
    (fromBlocks (fromBlocks Saa Sac Sca Scc) (fromBlocks Sax Sac Scx Scc)
        (fromBlocks Sxa Sxc Sca Scc) (l • fromBlocks Sxx Sxc Scx Scc)).submatrix
        (regroup a c x) (regroup a c x)
      = fromBlocks (fromBlocks Saa Sax Sxa (l • Sxx)) (fromBlocks Sac Sac Sxc (l • Sxc))
          (fromBlocks Sca Scx Sca (l • Scx)) (fromBlocks Scc Scc Scc (l • Scc)) := by
  ext ((i | j) | (k | k)) ((i' | j') | (k' | k')) <;> rfl

/-- The shared block contributes (λ − 1)^{dim} · det². -/
theorem det_shared (Scc : Matrix c c ℝ) (hc : IsUnit Scc.det) (l : ℝ) :
    (fromBlocks Scc Scc Scc (l • Scc)).det = (l - 1) ^ Fintype.card c * Scc.det ^ 2 := by
  haveI := Matrix.invertibleOfIsUnitDet Scc hc
  have e : Scc * ⅟Scc * Scc = Scc := by rw [mul_invOf_self, one_mul]
  have h : l • Scc - Scc = (l - 1) • Scc := by rw [sub_smul, one_smul]
  rw [Matrix.det_fromBlocks₁₁, e, h, Matrix.det_smul]
  ring

/-- **Exact vector identity, moment form.** If ΔZ_t = (A, C) and Z_{t-1} = (X, C) share the block
C, the characteristic determinant factors: dim C roots at λ = 1, and the remaining roots are
those of the system (A, X) after partialling C out. -/
theorem det_stacked_shared (Saa : Matrix a a ℝ) (Sac : Matrix a c ℝ) (Sax : Matrix a x ℝ)
    (Sca : Matrix c a ℝ) (Scc : Matrix c c ℝ) (Scx : Matrix c x ℝ)
    (Sxa : Matrix x a ℝ) (Sxc : Matrix x c ℝ) (Sxx : Matrix x x ℝ)
    (hc : IsUnit Scc.det) (l : ℝ) :
    pencil (fromBlocks Saa Sac Sca Scc) (fromBlocks Sax Sac Scx Scc)
        (fromBlocks Sxa Sxc Sca Scc) (fromBlocks Sxx Sxc Scx Scc) l
      = (l - 1) ^ Fintype.card c * Scc.det ^ 2 *
        pencil (Saa - Sac * Scc⁻¹ * Sca) (Sax - Sac * Scc⁻¹ * Scx)
          (Sxa - Sxc * Scc⁻¹ * Sca) (Sxx - Sxc * Scc⁻¹ * Scx) l := by
  unfold pencil
  rw [← Matrix.det_submatrix_equiv_self (regroup a c x), regroup_blocks]
  have hinv : Scc⁻¹ * Scc = 1 := Matrix.nonsing_inv_mul Scc hc
  have hinv' : Scc * Scc⁻¹ = 1 := Matrix.mul_nonsing_inv Scc hc
  have hHD : fromBlocks (Sac * Scc⁻¹) 0 0 (Sxc * Scc⁻¹) * fromBlocks Scc Scc Scc (l • Scc)
      = fromBlocks Sac Sac Sxc (l • Sxc) := by
    simp [fromBlocks_multiply, Matrix.mul_assoc, hinv]
  have hDH : fromBlocks Scc Scc Scc (l • Scc) * fromBlocks (Scc⁻¹ * Sca) 0 0 (Scc⁻¹ * Scx)
      = fromBlocks Sca Scx Sca (l • Scx) := by
    simp [fromBlocks_multiply, ← Matrix.mul_assoc, hinv']
  have hP : fromBlocks (Saa - Sac * Scc⁻¹ * Sca) (Sax - Sac * Scc⁻¹ * Scx)
        (Sxa - Sxc * Scc⁻¹ * Sca) (l • (Sxx - Sxc * Scc⁻¹ * Scx))
      + fromBlocks (Sac * Scc⁻¹) 0 0 (Sxc * Scc⁻¹) * fromBlocks Scc Scc Scc (l • Scc)
          * fromBlocks (Scc⁻¹ * Sca) 0 0 (Scc⁻¹ * Scx)
      = fromBlocks Saa Sax Sxa (l • Sxx) := by
    rw [hHD]
    simp [fromBlocks_multiply, fromBlocks_add, Matrix.mul_assoc, smul_sub]
  rw [← hP, ← hHD, ← hDH, block_factor, det_shared Scc hc]
  ring

/-- For λ ≠ 1 the stacked system and the partialled system have the same roots. -/
theorem stacked_root_iff (Saa : Matrix a a ℝ) (Sac : Matrix a c ℝ) (Sax : Matrix a x ℝ)
    (Sca : Matrix c a ℝ) (Scc : Matrix c c ℝ) (Scx : Matrix c x ℝ)
    (Sxa : Matrix x a ℝ) (Sxc : Matrix x c ℝ) (Sxx : Matrix x x ℝ)
    (hc : IsUnit Scc.det) {l : ℝ} (hl : l ≠ 1) :
    pencil (fromBlocks Saa Sac Sca Scc) (fromBlocks Sax Sac Scx Scc)
        (fromBlocks Sxa Sxc Sca Scc) (fromBlocks Sxx Sxc Scx Scc) l = 0
      ↔ pencil (Saa - Sac * Scc⁻¹ * Sca) (Sax - Sac * Scc⁻¹ * Scx)
          (Sxa - Sxc * Scc⁻¹ * Sca) (Sxx - Sxc * Scc⁻¹ * Scx) l = 0 := by
  rw [det_stacked_shared Saa Sac Sax Sca Scc Scx Sxa Sxc Sxx hc l]
  have h1 : (l - 1) ^ Fintype.card c ≠ 0 := pow_ne_zero _ (sub_ne_zero.2 hl)
  have h2 : Scc.det ^ 2 ≠ 0 := pow_ne_zero _ hc.ne_zero
  simp [h1, h2]

/-! ## Data form -/

variable {t : Type*} [Fintype t] [DecidableEq t]

/-- The residual maker after adding the columns of C to the regressors that M partials out. -/
noncomputable def resid (M : Matrix t t ℝ) (C : Matrix t c ℝ) : Matrix t t ℝ :=
  M - M * C * (Cᵀ * M * C)⁻¹ * Cᵀ * M

theorem resid_mul_self (M : Matrix t t ℝ) (C : Matrix t c ℝ) (hc : IsUnit (Cᵀ * M * C).det) :
    resid M C * C = 0 := by
  have h : resid M C * C = M * C - M * C * ((Cᵀ * M * C)⁻¹ * (Cᵀ * M * C)) := by
    unfold resid
    simp only [Matrix.sub_mul, Matrix.mul_assoc]
  rw [h, Matrix.nonsing_inv_mul _ hc, Matrix.mul_one, sub_self]

theorem resid_mul_of_mul_zero {w : Type*} (M : Matrix t t ℝ) (C : Matrix t c ℝ)
    (W : Matrix t w ℝ) (hW : M * W = 0) : resid M C * W = 0 := by
  unfold resid
  simp [Matrix.sub_mul, Matrix.mul_assoc, hW]

/-- If D − C lies in the span of regressors that M annihilates, then M·D = M·C. With
p = k − 1 this is D = ΔY_{t-k} + (ΔY_{t-1} + ⋯ + ΔY_{t-k+1}). -/
theorem lag_block {w : Type*} [Fintype w] (M : Matrix t t ℝ) (C Dm : Matrix t c ℝ)
    (W : Matrix t w ℝ) (B : Matrix w c ℝ) (hW : M * W = 0) (hDm : Dm = C + W * B) :
    M * Dm = M * C := by
  rw [hDm, Matrix.mul_add, ← Matrix.mul_assoc, hW, Matrix.zero_mul, add_zero]

/-- **Exact vector identity, data form.** M is the residual maker of the stacked regression
(symmetric), A = ΔY_t, C = ΔY_{t-k}, X = Y_{t-1}, D = Y_{t-1} − Y_{t-1-k}, and M·D = M·C. Then the
stacked characteristic determinant is (λ − 1)^{dim C} det(CᵀMC)² times the characteristic
determinant of (A, X) under the residual maker `resid M C`. -/
theorem stacked_data_identity (M : Matrix t t ℝ) (A : Matrix t a ℝ) (C Dm : Matrix t c ℝ)
    (X : Matrix t x ℝ) (hM : Mᵀ = M) (hD : M * Dm = M * C)
    (hc : IsUnit (Cᵀ * M * C).det) (l : ℝ) :
    pencil (fromBlocks (Aᵀ * M * A) (Aᵀ * M * C) (Cᵀ * M * A) (Cᵀ * M * C))
        (fromBlocks (Aᵀ * M * X) (Aᵀ * M * Dm) (Cᵀ * M * X) (Cᵀ * M * Dm))
        (fromBlocks (Xᵀ * M * A) (Xᵀ * M * C) (Dmᵀ * M * A) (Dmᵀ * M * C))
        (fromBlocks (Xᵀ * M * X) (Xᵀ * M * Dm) (Dmᵀ * M * X) (Dmᵀ * M * Dm)) l
      = (l - 1) ^ Fintype.card c * (Cᵀ * M * C).det ^ 2 *
        pencil (Aᵀ * resid M C * A) (Aᵀ * resid M C * X) (Xᵀ * resid M C * A)
          (Xᵀ * resid M C * X) l := by
  have h2 : Dmᵀ * M = Cᵀ * M := by
    have h := congrArg Matrix.transpose hD
    rwa [Matrix.transpose_mul, Matrix.transpose_mul, hM] at h
  have hA : Aᵀ * M * Dm = Aᵀ * M * C := by rw [Matrix.mul_assoc, hD, ← Matrix.mul_assoc]
  have hC : Cᵀ * M * Dm = Cᵀ * M * C := by rw [Matrix.mul_assoc, hD, ← Matrix.mul_assoc]
  have hX : Xᵀ * M * Dm = Xᵀ * M * C := by rw [Matrix.mul_assoc, hD, ← Matrix.mul_assoc]
  rw [hA, h2, hC, hX,
    det_stacked_shared (Aᵀ * M * A) (Aᵀ * M * C) (Aᵀ * M * X) (Cᵀ * M * A) (Cᵀ * M * C)
      (Cᵀ * M * X) (Xᵀ * M * A) (Xᵀ * M * C) (Xᵀ * M * X) hc l]
  simp only [resid, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]

end VectorExact
end LaggedJohansen
