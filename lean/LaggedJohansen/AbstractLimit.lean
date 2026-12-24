/-
Tier 6 (tools): an abstract limit theorem for a sequence of 2×2 Johansen moment systems.

The proof of Tier 5 used the sample moments of the lagged pair only through ten sequences
  a, b, c   (S₀₀),   g₀, g₁ (S₀D),   h₀, h₁ (S₀X),   S_dd, S_xd, S_xx
and a handful of facts about them. `PairLimitData` records those facts, relative to a sequence
of random paths `S` in C([0,1]):
* a, c →p σ²,  b →p 0,  g₀ →p 0,  g₁ →p σ²,  S_dd →p d·σ²  (d > 0);
* h₀/σ² = Nfun(S_T) + o_p(1),   h₁ = O_p(1),   S_xd = O_p(1);
* S_xx/(Tσ²) = Dfun(S_T) + o_p(1).
If moreover S_T converges in distribution to a path Y with Dfun(Y) > 0 a.s., then
`abstract_lr_sub_G`:  −T log(1 − λ₂) = Gfun(S_T) + o_p(1),
where λ₂ is the smaller Johansen eigenvalue of the system (`momOf`).

Nothing here mentions shocks, lags or lagged differences: Tier 5 (p = 0) is one instance, and
`LaggedDiff.lean` (one lagged difference) is another.
-/
import Mathlib
import LaggedJohansen.DickeyFuller

open MeasureTheory Filter ProbabilityTheory Topology Finset
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

open PathFn

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

theorem forall_fin6 {p : Fin 6 → Prop} (h0 : p 0) (h1 : p 1) (h2 : p 2) (h3 : p 3) (h4 : p 4)
    (h5 : p 5) : ∀ i, p i := by
  intro i; fin_cases i <;> assumption

/-- The Johansen moment system built from ten sequences of sample moments. -/
noncomputable def momOf (a b c g0 g1 h0 h1 Sdd Sxd Sxx : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) :
    Reduction.Moments :=
  Reduction.Two.mk (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![h0 n ω, h1 n ω]
    (Sdd n ω) (Sxd n ω) (Sxx n ω)

/-- What the limit theorem needs from the ten moment sequences, relative to random paths `S`. -/
structure PairLimitData (P : Measure Ω) (σ2 d : ℝ) (S : ℕ → Ω → Path)
    (a b c g0 g1 h0 h1 Sdd Sxd Sxx : ℕ → Ω → ℝ) : Prop where
  ha : TendstoInMeasure P (fun n ω => a n ω - σ2) atTop 0
  hb : TendstoInMeasure P (fun n ω => b n ω - 0) atTop 0
  hc : TendstoInMeasure P (fun n ω => c n ω - σ2) atTop 0
  hg0 : TendstoInMeasure P (fun n ω => g0 n ω - 0) atTop 0
  hg1 : TendstoInMeasure P (fun n ω => g1 n ω - σ2) atTop 0
  hdd : TendstoInMeasure P (fun n ω => Sdd n ω - d * σ2) atTop 0
  hh0 : TendstoInMeasure P (fun n ω => h0 n ω / σ2 - Nfun (S n ω)) atTop 0
  hh1 : BddInProb P h1
  hxd : BddInProb P Sxd
  hxx : TendstoInMeasure P (fun (n : ℕ) ω => Sxx n ω / (n * σ2) - Dfun (S n ω)) atTop 0

/-- det S₀₀. -/
def detS (a b c : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ := a n ω * c n ω - b n ω ^ 2

/-- qn(g,g) = c·g₀² − 2b·g₀g₁ + a·g₁². -/
def qnS (a b c g0 g1 : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  c n ω * g0 n ω * g0 n ω - b n ω * (g0 n ω * g1 n ω + g1 n ω * g0 n ω)
    + a n ω * g1 n ω * g1 n ω

/-- S_xx·d/(Tσ²). -/
noncomputable def DenS (σ2 : ℝ) (Sdd Sxd Sxx : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  (Sxx n ω - Sxd n ω ^ 2 / Sdd n ω) / (n * σ2)

/-- (g₀h₁ − g₁h₀)²/(qn(g,g)·σ²). -/
noncomputable def NumA (σ2 : ℝ) (a b c g0 g1 h0 h1 : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  (g0 n ω * h1 n ω - g1 n ω * h0 n ω) ^ 2 * (qnS a b c g0 g1 n ω)⁻¹ / σ2

/-- The event on which the moment system is degenerate. -/
def degenA (a b c g0 g1 Sdd Sxd Sxx : ℕ → Ω → ℝ) (n : ℕ) : Set Ω :=
  (({ω | detS a b c n ω ≤ 0} ∪ {ω | qnS a b c g0 g1 n ω ≤ 0}) ∪ {ω | Sdd n ω ≤ 0})
    ∪ {ω | Sxx n ω - Sxd n ω ^ 2 / Sdd n ω ≤ 0}

def detF6 (v : Fin 6 → ℝ) : ℝ := v 0 * v 2 - v 1 ^ 2

def qnF6 (v : Fin 6 → ℝ) : ℝ :=
  v 2 * v 3 * v 3 - v 1 * (v 3 * v 4 + v 4 * v 3) + v 0 * v 4 * v 4

theorem continuous_detF6 : Continuous detF6 := by unfold detF6; fun_prop

theorem continuous_qnF6 : Continuous qnF6 := by unfold qnF6; fun_prop

theorem detF6_lim (σ2 d : ℝ) : detF6 ![σ2, 0, σ2, 0, σ2, d * σ2] = σ2 ^ 2 := by
  simp only [detF6, Matrix.cons_val]; ring

theorem qnF6_lim (σ2 d : ℝ) : qnF6 ![σ2, 0, σ2, 0, σ2, d * σ2] = σ2 ^ 3 := by
  simp only [qnF6, Matrix.cons_val]; ring

section Abstract

variable {σ2 d : ℝ} {S : ℕ → Ω → Path} {a b c g0 g1 h0 h1 Sdd Sxd Sxx : ℕ → Ω → ℝ}

theorem detF6_data (n : ℕ) (ω : Ω) :
    detF6 ![a n ω, b n ω, c n ω, g0 n ω, g1 n ω, Sdd n ω] = detS a b c n ω := by
  simp only [detF6, detS, Matrix.cons_val]

theorem qnF6_data (n : ℕ) (ω : Ω) :
    qnF6 ![a n ω, b n ω, c n ω, g0 n ω, g1 n ω, Sdd n ω] = qnS a b c g0 g1 n ω := by
  simp only [qnF6, qnS, Matrix.cons_val]

/-- Continuous mapping for the six statistics that converge to constants. -/
theorem six_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx)
    (F : (Fin 6 → ℝ) → ℝ) (hF : ContinuousAt F ![σ2, 0, σ2, 0, σ2, d * σ2]) :
    TendstoInMeasure P (fun n ω => F ![a n ω, b n ω, c n ω, g0 n ω, g1 n ω, Sdd n ω]
      - F ![σ2, 0, σ2, 0, σ2, d * σ2]) atTop 0 := by
  have h := tendstoInMeasure_comp (P := P) ![a, b, c, g0, g1, Sdd] ![σ2, 0, σ2, 0, σ2, d * σ2]
    (forall_fin6 X.ha X.hb X.hc X.hg0 X.hg1 X.hdd) F hF
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  have e : (fun i => (![a, b, c, g0, g1, Sdd] : Fin 6 → ℕ → Ω → ℝ) i n ω)
      = ![a n ω, b n ω, c n ω, g0 n ω, g1 n ω, Sdd n ω] := by
    funext i; fin_cases i <;> rfl
  rw [e]

theorem det_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) :
    TendstoInMeasure P (fun n ω => detS a b c n ω - σ2 ^ 2) atTop 0 := by
  have h := six_tendsto X detF6 continuous_detF6.continuousAt
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [detF6_data, detF6_lim]

theorem qn_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) :
    TendstoInMeasure P (fun n ω => qnS a b c g0 g1 n ω - σ2 ^ 3) atTop 0 := by
  have h := six_tendsto X qnF6 continuous_qnF6.continuousAt
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [qnF6_data, qnF6_lim]

theorem qn_inv_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx)
    (hs : 0 < σ2) :
    TendstoInMeasure P (fun n ω => (qnS a b c g0 g1 n ω)⁻¹ - (σ2 ^ 3)⁻¹) atTop 0 := by
  have hne : qnF6 ![σ2, 0, σ2, 0, σ2, d * σ2] ≠ 0 := by
    rw [qnF6_lim]; exact (pow_pos hs 3).ne'
  have hc : ContinuousAt (fun v : Fin 6 → ℝ => (qnF6 v)⁻¹) ![σ2, 0, σ2, 0, σ2, d * σ2] :=
    ContinuousAt.inv₀ continuous_qnF6.continuousAt hne
  have h := six_tendsto X _ hc
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [qnF6_data, qnF6_lim]

/-- The first-step canonical correlation μ = g'S₀₀⁻¹g/S_dd →p 1/d. -/
theorem mu_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) :
    TendstoInMeasure P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu) atTop
      (fun _ => 1 / d) := by
  rw [tendstoInMeasure_const_iff]
  have hne1 : detF6 ![σ2, 0, σ2, 0, σ2, d * σ2] ≠ 0 := by
    rw [detF6_lim]; exact (pow_pos hs 2).ne'
  have hne2 : (![σ2, 0, σ2, 0, σ2, d * σ2] : Fin 6 → ℝ) 5 ≠ 0 := by
    simp only [Matrix.cons_val]; exact (mul_pos hd hs).ne'
  have hc : ContinuousAt (fun v : Fin 6 → ℝ => qnF6 v / detF6 v / v 5)
      ![σ2, 0, σ2, 0, σ2, d * σ2] :=
    ContinuousAt.div (ContinuousAt.div continuous_qnF6.continuousAt
      continuous_detF6.continuousAt hne1) (continuous_apply 5).continuousAt hne2
  have h := six_tendsto X _ hc
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  have e1 : (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu
      = qnS a b c g0 g1 n ω / detS a b c n ω / Sdd n ω := by
    show Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      / Sdd n ω = _
    rw [Reduction.Two.Q_eq_qn]
    rfl
  rw [e1, qnF6_data, detF6_data, qnF6_lim, detF6_lim]
  simp only [Matrix.cons_val]
  have hσ : σ2 ≠ 0 := hs.ne'
  have hd' : d ≠ 0 := hd.ne'
  congr 1
  field_simp

theorem Sdd_inv_bddA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) : BddInProb P (fun n ω => (Sdd n ω)⁻¹) :=
  bddInProb_inv (mul_pos hd hs) X.hdd

theorem det_inv_bddA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2) :
    BddInProb P (fun n ω => (detS a b c n ω)⁻¹) :=
  bddInProb_inv (pow_pos hs 2) (det_tendsto X)

theorem ozA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) :
    TendstoInMeasure P (fun (n : ℕ) ω => Sxd n ω ^ 2 / Sdd n ω / (n * σ2)) atTop 0 := by
  have hb : BddInProb P (fun n ω => σ2⁻¹ * (Sxd n ω * Sxd n ω * (Sdd n ω)⁻¹)) :=
    bddInProb_const_mul _ (bddInProb_mul (bddInProb_mul X.hxd X.hxd) (Sdd_inv_bddA X hs hd))
  refine tendstoInMeasure_congr (fun n ω => ?_) (tendsto_div_n_of_bdd hb)
  simp only [div_eq_mul_inv, mul_inv]
  ring

/-- S_xx·d/(Tσ²) = Dfun(S_T) + o_p(1). -/
theorem den_subA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) :
    TendstoInMeasure P (fun n ω => DenS σ2 Sdd Sxd Sxx n ω - Dfun (S n ω)) atTop 0 := by
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_add X.hxx (tendstoInMeasure_const_mul (-1) (ozA X hs hd)))
  unfold DenS
  ring

section WithLimit

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

theorem bdd_of_contA (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    {g : Path → ℝ} (hg : Continuous g) : BddInProb P (fun n ω => g (S n ω)) := by
  have h : TendstoInDistribution (fun n => g ∘ S n) atTop (g ∘ Y) (fun _ => P) Q :=
    hD.continuous_comp (g := g) hg
  exact bddInProb_of_tendstoInDistribution h

theorem antiConc_DfunA (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) : AntiConcSeq P (fun n ω => Dfun (S n ω)) := by
  have h : TendstoInDistribution (fun n => Dfun ∘ S n) atTop (Dfun ∘ Y) (fun _ => P) Q :=
    hD.continuous_comp (g := Dfun) continuous_Dfun
  exact antiConc_of_tendstoInDistribution h hpos

theorem G_distA (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInDistribution (fun n => Gfun ∘ S n) atTop (Gfun ∘ Y) (fun _ => P) Q :=
  tendstoInDistribution_continuousOn_comp isOpen_Dpos continuousOn_Gfun measurable_Gfun
    (by filter_upwards [hpos] with ω h; exact h) hD

theorem T_distA (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInDistribution (fun n => Tfun ∘ S n) atTop (Tfun ∘ Y) (fun _ => P) Q :=
  tendstoInDistribution_continuousOn_comp isOpen_Dpos continuousOn_Tfun measurable_Tfun
    (by filter_upwards [hpos] with ω h; exact h) hD

theorem antiConc_denA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) : AntiConcSeq P (DenS σ2 Sdd Sxd Sxx) :=
  antiConc_of_approx (antiConc_DfunA hD hpos) (den_subA X hs hd)

theorem num_subA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hD : TendstoInDistribution S atTop Y (fun _ => P) Q) :
    TendstoInMeasure P
      (fun n ω => NumA σ2 a b c g0 g1 h0 h1 n ω - Nfun (S n ω) ^ 2) atTop 0 := by
  have hP := tendstoInMeasure_comp_perturb (P := P)
    ![fun n ω => Nfun (S n ω), h1, fun _ _ => 0, fun _ _ => σ2, fun _ _ => (σ2 ^ 3)⁻¹]
    ![fun n ω => h0 n ω / σ2, h1, g0, g1, fun n ω => (qnS a b c g0 g1 n ω)⁻¹]
    (forall_fin5 (bdd_of_contA (g := Nfun) hD continuous_Nfun) X.hh1 (bddInProb_const 0)
      (bddInProb_const σ2) (bddInProb_const _))
    (forall_fin5 X.hh0 (by simpa using tendstoInMeasure_zero_fun (P := P)) X.hg0 X.hg1
      (qn_inv_tendsto X hs))
    (F5 σ2) (continuous_F5 σ2)
  refine tendstoInMeasure_congr (fun n ω => ?_) hP
  have hσ : σ2 ≠ 0 := hs.ne'
  simp only [F5, NumA, Matrix.cons_val]
  generalize (qnS a b c g0 g1 n ω)⁻¹ = ι
  field_simp
  ring

theorem ratioA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => NumA σ2 a b c g0 g1 h0 h1 n ω / DenS σ2 Sdd Sxd Sxx n ω
      - Gfun (S n ω)) atTop 0 :=
  ratio_approx (num_subA X hs hD) (den_subA X hs hd)
    (bdd_of_contA (g := fun f : Path => Nfun f ^ 2) hD (continuous_Nfun.pow 2))
    (antiConc_DfunA hD hpos)

theorem degenA_tendsto (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    Tendsto (fun n => P (degenA a b c g0 g1 Sdd Sxd Sxx n)) atTop (𝓝 0) := by
  have h1 := measure_nonpos_tendsto (m := σ2 ^ 2) (by positivity) (det_tendsto X)
  have h2 := measure_nonpos_tendsto (m := σ2 ^ 3) (by positivity) (qn_tendsto X)
  have h3 := measure_nonpos_tendsto (m := d * σ2) (by positivity) X.hdd
  have h4 : Tendsto (fun n => P {ω | Sxx n ω - Sxd n ω ^ 2 / Sdd n ω ≤ 0}) atTop (𝓝 0) := by
    have h := measure_nonpos_tendsto_of_antiConc (antiConc_denA X hs hd hD hpos)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le)
      fun n => measure_mono fun ω hω => ?_
    simp only [Set.mem_ofPred_eq, DenS] at hω ⊢
    exact div_nonpos_of_nonpos_of_nonneg hω (by positivity)
  exact tendsto_measure_union (tendsto_measure_union (tendsto_measure_union h1 h2) h3) h4

end WithLimit

theorem regular_of_not_degenA {n : ℕ} {ω : Ω}
    (h : ω ∉ degenA a b c g0 g1 Sdd Sxd Sxx n) :
    (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Regular
      ∧ 0 < (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Ngg := by
  simp only [degenA, Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h
  obtain ⟨⟨⟨hdet, hq⟩, hdd⟩, hx⟩ := h
  have hdet' : 0 < a n ω * c n ω - b n ω ^ 2 := hdet
  have hq' : 0 < Reduction.Two.qn (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω]
      ![g0 n ω, g1 n ω] := hq
  refine ⟨Reduction.Two.mk_regular _ _ _ hdet' _ _ hdd hx, ?_⟩
  show 0 < Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
  rw [Reduction.Two.Q_eq_qn]
  exact div_pos hq' hdet'

/-- Off the degenerate event, T·κ is the explicit ratio NumA/DenS. -/
theorem n_kappa_eqA (hs : 0 < σ2) {n : ℕ} (hn : n ≠ 0) {ω : Ω}
    (h : ω ∉ degenA a b c g0 g1 Sdd Sxd Sxx n) :
    (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa
      = NumA σ2 a b c g0 g1 h0 h1 n ω / DenS σ2 Sdd Sxd Sxx n ω := by
  have h' := h
  simp only [degenA, Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h'
  obtain ⟨⟨⟨hdet, hq⟩, -⟩, -⟩ := h'
  have hdet' : a n ω * c n ω - b n ω ^ 2 ≠ 0 := ne_of_gt hdet
  have hq' : Reduction.Two.qn (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      = qnS a b c g0 g1 n ω := rfl
  have hQ : Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      = qnS a b c g0 g1 n ω / (a n ω * c n ω - b n ω ^ 2) := by
    rw [Reduction.Two.Q_eq_qn, hq']
  have hg : Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      ≠ 0 := by
    rw [hQ]; exact div_ne_zero hq.ne' hdet'
  have hk2 : (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa
      = ((h0 n ω - (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).beta * g0 n ω) * g1 n ω
          - (h1 n ω - (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).beta * g1 n ω) * g0 n ω) ^ 2
        / ((a n ω * c n ω - b n ω ^ 2)
          * Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
          * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Sxxd) :=
    Reduction.Two.kappa_two _ _ _ hdet' ![g0 n ω, g1 n ω] ![h0 n ω, h1 n ω] _ _ _ hg
  have e1' : ((h0 n ω - (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).beta * g0 n ω) * g1 n ω
          - (h1 n ω - (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).beta * g1 n ω) * g0 n ω) ^ 2
      = (g0 n ω * h1 n ω - g1 n ω * h0 n ω) ^ 2 := by ring
  have e2' : (a n ω * c n ω - b n ω ^ 2)
      * Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      = qnS a b c g0 g1 n ω := by
    rw [hQ, mul_div_cancel₀ _ hdet']
  rw [hk2, e1', e2']
  exact kappa_ratio_algebra (Nat.cast_ne_zero.2 hn) hs.ne' hq.ne'

section WithLimit

variable {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q]
  {Y : Ω' → Path}

/-- T·κ_T = Gfun(S_T) + o_p(1). -/
theorem nkappa_sub_GA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa - Gfun (S n ω)) atTop 0 := by
  have h1 : TendstoInMeasure P (fun (n : ℕ) ω =>
      (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa
        - NumA σ2 a b c g0 g1 h0 h1 n ω / DenS σ2 Sdd Sxd Sxx n ω) atTop 0 := by
    refine tendstoInMeasure_zero_of_eq_off' (degenA_tendsto X hs hd hD hpos) ?_
    filter_upwards [eventually_ne_atTop 0] with n hn ω hω
    rw [n_kappa_eqA hs hn hω, sub_self]
  refine tendstoInMeasure_congr (fun n ω => ?_)
    (tendstoInMeasure_add h1 (ratioA X hs hd hD hpos))
  ring

theorem nkappa_bddA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    BddInProb P (fun (n : ℕ) ω =>
      (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa) := by
  have hGb : BddInProb P (fun n ω => Gfun (S n ω)) :=
    bddInProb_of_tendstoInDistribution (G_distA hD hpos)
  have h0' : BddInProb P (fun (n : ℕ) ω =>
      (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa - Gfun (S n ω)) :=
    bddInProb_of_tendsto (m := 0) (by simpa using nkappa_sub_GA X hs hd hD hpos)
  exact bddInProb_congr (fun n ω => by ring) (bddInProb_add h0' hGb)

/-- s'S₀₀⁻¹s = O_p(1). -/
theorem Qss_bddA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q) :
    BddInProb P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Qss) := by
  have hσ : σ2 ≠ 0 := hs.ne'
  have ba : BddInProb P a := bddInProb_of_tendsto X.ha
  have bb : BddInProb P b := bddInProb_of_tendsto X.hb
  have bc : BddInProb P c := bddInProb_of_tendsto X.hc
  have bg0 : BddInProb P g0 := bddInProb_of_tendsto X.hg0
  have bg1 : BddInProb P g1 := bddInProb_of_tendsto X.hg1
  have bh0 : BddInProb P h0 := by
    have h1 : BddInProb P (fun n ω => h0 n ω / σ2 - Nfun (S n ω)) :=
      bddInProb_of_tendsto (m := 0) (by simpa using X.hh0)
    have h2 := bddInProb_const_mul σ2
      (bddInProb_add h1 (bdd_of_contA (g := Nfun) hD continuous_Nfun))
    exact bddInProb_congr (fun n ω => by field_simp; ring) h2
  have bdi := det_inv_bddA X hs
  have hβ : BddInProb P (fun n ω => Sxd n ω * (Sdd n ω)⁻¹) :=
    bddInProb_mul X.hxd (Sdd_inv_bddA X hs hd)
  have hNgg : BddInProb P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Ngg) :=
    bddInProb_congr (fun n ω => by
      show _ = Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![g0 n ω, g1 n ω]
      simp only [Reduction.Two.Q, detS, Matrix.cons_val, div_eq_mul_inv])
      (bdd_Q ba bb bc bg0 bg1 bg0 bg1 bdi)
  have hNgh : BddInProb P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Ngh) :=
    bddInProb_congr (fun n ω => by
      show _ = Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![g0 n ω, g1 n ω] ![h0 n ω, h1 n ω]
      simp only [Reduction.Two.Q, detS, Matrix.cons_val, div_eq_mul_inv])
      (bdd_Q ba bb bc bg0 bg1 bh0 X.hh1 bdi)
  have hNhh : BddInProb P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Nhh) :=
    bddInProb_congr (fun n ω => by
      show _ = Reduction.Two.Q (a n ω) (b n ω) (c n ω) ![h0 n ω, h1 n ω] ![h0 n ω, h1 n ω]
      simp only [Reduction.Two.Q, detS, Matrix.cons_val, div_eq_mul_inv])
      (bdd_Q ba bb bc bh0 X.hh1 bh0 X.hh1 bdi)
  refine bddInProb_congr (fun n ω => ?_)
    (bddInProb_add (bddInProb_add hNhh (bddInProb_const_mul (-2) (bddInProb_mul hβ hNgh)))
      (bddInProb_mul (bddInProb_mul hβ hβ) hNgg))
  show _ = (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Nhh
    - 2 * (Sxd n ω / Sdd n ω) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Ngh
    + (Sxd n ω / Sdd n ω) ^ 2 * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Ngg
  rw [div_eq_mul_inv]
  ring

/-- η_T →p 0. -/
theorem eta_tendstoA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun n ω => (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).eta) atTop 0 := by
  have hσ : σ2 ≠ 0 := hs.ne'
  have h := tendstoInMeasure_mul_bdd
    (tendsto_div_n_of_bdd (bddInProb_const_mul σ2⁻¹ (Qss_bddA X hs hd hD)))
    (bddInProb_inv_of_antiConc (antiConc_denA X hs hd hD hpos))
  refine tendstoInMeasure_congr' ?_ h
  filter_upwards [eventually_ne_atTop 0] with n hn ω
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  show _ = (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).Qss
    / (Sxx n ω - Sxd n ω ^ 2 / Sdd n ω)
  unfold DenS
  rw [inv_div]
  generalize Sxx n ω - Sxd n ω ^ 2 / Sdd n ω = s
  rcases eq_or_ne s 0 with hs0 | hs0
  · simp [hs0]
  · field_simp

/-- LR_T − T·κ_T →p 0. -/
theorem lr_sub_nkappaA (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx) (hs : 0 < σ2)
    (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      lrLagged (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx) (fun n => (n : ℝ)) n ω
        - (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa) atTop 0 := by
  have hmpos : (0 : ℝ) < 1 / d := by positivity
  have hmu := mu_tendsto X hs hd
  have heta := eta_tendstoA X hs hd hD hpos
  have hkb := nkappa_bddA X hs hd hD hpos
  have hdeg := degenA_tendsto X hs hd hD hpos
  set bad : ℕ → Set Ω := fun n =>
    ({ω | (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu < 1 / d - 1 / d / 2}
      ∪ {ω | 1 / 2 < (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).eta})
      ∪ degenA a b c g0 g1 Sdd Sxd Sxx n with hbaddef
  have hbad : Tendsto (fun n => P (bad n)) atTop (𝓝 0) :=
    tendsto_measure_union (tendsto_measure_union
      (measure_lt_sub_tendsto (half_pos hmpos) hmu)
      (measure_gt_tendsto (by norm_num) heta)) hdeg
  refine tendstoInMeasure_zero_of_bound (C := 2 + 2 / (1 / d)) (by positivity) hkb heta
    tendstoInMeasure_zero_fun hbad ?_
  intro n ω hω
  simp only [hbaddef, Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hω
  obtain ⟨⟨hmu1, heta1⟩, hnd⟩ := hω
  obtain ⟨hR, hg⟩ := regular_of_not_degenA (h0 := h0) (h1 := h1) hnd
  have hmpos' : 0 < (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu := by linarith
  have hkap := Reduction.Moments.kappa_nonneg hR hg
  have heta0 : 0 ≤ (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).eta :=
    hkap.trans (Reduction.Moments.kappa_le_eta hR hg)
  have hT : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hTk : 0 ≤ (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa :=
    mul_nonneg hT hkap
  have hb := Reduction.Moments.abs_lr_sub_le hR hg hT heta1
    (Real.sqrt ((n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa))
  rw [Real.sq_sqrt hTk, sub_self, abs_zero, add_zero] at hb
  have hinv : 1 / (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu ≤ 2 / (1 / d) := by
    rw [div_le_div_iff₀ hmpos' hmpos]; linarith
  simp only [lrLagged]
  rw [abs_of_nonneg hTk, abs_of_nonneg heta0, abs_zero, add_zero]
  calc |-(n : ℝ) * Real.log (1 - (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).lam2)
        - (n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa|
      ≤ (2 + 1 / (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).mu)
          * ((n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa)
          * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).eta := hb
    _ ≤ (2 + 2 / (1 / d)) * ((n : ℝ) * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).kappa)
          * (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx n ω).eta := by gcongr

/-- **Abstract limit theorem.** Under `PairLimitData`, if the paths S_T converge in
distribution to Y with Dfun(Y) > 0 a.s., then the Johansen r ≤ 1 statistic of the moment system
is the path functional Gfun(S_T) up to o_p(1). -/
theorem abstract_lr_sub_G (X : PairLimitData P σ2 d S a b c g0 g1 h0 h1 Sdd Sxd Sxx)
    (hs : 0 < σ2) (hd : 0 < d) (hD : TendstoInDistribution S atTop Y (fun _ => P) Q)
    (hpos : ∀ᵐ ω ∂Q, 0 < Dfun (Y ω)) :
    TendstoInMeasure P (fun (n : ℕ) ω =>
      lrLagged (momOf a b c g0 g1 h0 h1 Sdd Sxd Sxx) (fun n => (n : ℝ)) n ω
        - Gfun (S n ω)) atTop 0 :=
  tendstoInMeasure_congr (fun n ω => by ring)
    (tendstoInMeasure_add (lr_sub_nkappaA X hs hd hD hpos) (nkappa_sub_GA X hs hd hD hpos))

end WithLimit

end Abstract

end Shocks
end LaggedJohansen
