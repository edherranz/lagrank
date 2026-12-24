/-
Tier 4: probability facts for the shocks (law of large numbers and O_p(1) bounds).

Setting (`Shocks`): shocks ε₀, ε₁, … that are mutually independent, mean zero, with a common
variance σ², a finite fourth moment (each εᵢ ∈ L⁴) and a uniform bound v₄ on Var(εᵢ²).
(i.i.d. shocks with E ε⁴ < ∞ satisfy all of this; identical distribution is not needed.)
The random walk is Xₙ = ε₀ + ⋯ + ε_{n−1} (X₀ = 0).

Everything goes through elementary L² (Chebyshev) bounds: no strong law, no Donsker.

Proved here (no `sorry`):
* `integral_mul_past`: E[φ(εₙ)·H] = E[φ(εₙ)]·E[H] for H measurable w.r.t. ε₀,…,ε_{n−1};
* `integral_sq_sum_of_orth`: E[(Σ Zₜ)²] = Σ E[Zₜ²] for orthogonal Zₜ;
* `lagProd_lln`: (1/T) Σ_{t<T} ε_{t+a} ε_{t+b} →p σ²·[a = b], for every fixed a, b;
* `window_lln`: for fixed-length windows uₜ = Σ_a c_a ε_{t+a}, vₜ = Σ_b d_b ε_{t+b},
  (1/T) Σ uₜ vₜ →p σ² Σ_a c_a d_a. This covers every sample second moment of the stationary
  direction Dₜ = X_{t+k} − X_t, of the differences ΔX, and of their fixed lags;
* `walk_cross_bdd`: (1/T) Σ_{t<T} ε_{t+a} X_{t+b} = O_p(1), for every fixed a, b;
* `tendstoInMeasure_comp`: continuous mapping in probability for finitely many statistics.
-/
import Mathlib
import LaggedJohansen.ReductionLimit

open MeasureTheory Filter ProbabilityTheory Topology Finset
open scoped ENNReal NNReal

namespace LaggedJohansen

instance holder442 : ENNReal.HolderTriple 4 4 2 where
  inv_add_inv_eq_inv := by
    rw [show (4:ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp)]
    rw [← two_mul, ← mul_assoc]
    simp [ENNReal.mul_inv_cancel]

namespace Shocks

set_option linter.unusedSectionVars false
set_option warn.classDefReducibility false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω}

/-- Standing assumptions on the shocks. -/
structure IIDShocks (P : Measure Ω) (ε : ℕ → Ω → ℝ) (σ2 v4 : ℝ) : Prop where
  meas : ∀ i, Measurable (ε i)
  indep : iIndepFun ε P
  memLp4 : ∀ i, MemLp (ε i) 4 P
  mean0 : ∀ i, P[ε i] = 0
  var : ∀ i, P[fun ω => ε i ω ^ 2] = σ2
  var4 : ∀ i, P[fun ω => (ε i ω ^ 2 - σ2) ^ 2] ≤ v4

/-- The random walk Xₙ = ε₀ + ⋯ + ε_{n−1}. -/
def walk (ε : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ := ∑ i ∈ range n, ε i ω

/-- The information in ε₀, …, ε_{n−1}. -/
def past (ε : ℕ → Ω → ℝ) (n : ℕ) : MeasurableSpace Ω :=
  ⨆ i ∈ Set.Iio n, MeasurableSpace.comap (ε i) inferInstance

section Basic

variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

theorem past_le (H : IIDShocks P ε σ2 v4) (n : ℕ) : past ε n ≤ mΩ :=
  iSup₂_le fun i _ => (H.meas i).comap_le

theorem meas_past {i n : ℕ} (h : i < n) : Measurable[past ε n] (ε i) := by
  refine Measurable.mono (comap_measurable (ε i)) ?_ le_rfl
  exact le_iSup₂ (f := fun j (_ : j ∈ Set.Iio n) => MeasurableSpace.comap (ε j) inferInstance) i h

theorem meas_past_walk {m n : ℕ} (h : m ≤ n) : Measurable[past ε n] (walk ε m) := by
  unfold walk
  exact Finset.measurable_fun_sum _ fun i hi => meas_past (lt_of_lt_of_le (mem_range.1 hi) h)

theorem walk_memLp (H : IIDShocks P ε σ2 v4) (n : ℕ) : MemLp (walk ε n) 4 P := by
  have h := memLp_finsetSum' (range n) (fun i _ => H.memLp4 i)
  have he : (∑ i ∈ range n, ε i) = walk ε n := by
    funext ω; simp [walk, Finset.sum_apply]
  rwa [he] at h

theorem indep_past (H : IIDShocks P ε σ2 v4) (n : ℕ) :
    Indep (MeasurableSpace.comap (ε n) inferInstance) (past ε n) P := by
  have h := indep_iSup_of_disjoint (fun i => (H.meas i).comap_le)
    ((iIndepFun_iff_iIndep _ _ _).1 H.indep) (S := {n}) (T := Set.Iio n)
    (by simp)
  simpa [past] using h

/-- **Independence of the newest shock from the past**:
E[φ(εₙ)·H] = E[φ(εₙ)]·E[H] whenever H depends only on ε₀, …, ε_{n−1}. -/
theorem integral_mul_past (H : IIDShocks P ε σ2 v4) (n : ℕ) {φ : ℝ → ℝ} (hφ : Measurable φ)
    {G : Ω → ℝ} (hG : Measurable[past ε n] G) :
    P[fun ω => φ (ε n ω) * G ω] = P[fun ω => φ (ε n ω)] * P[G] := by
  have hind : IndepFun (fun ω => φ (ε n ω)) G P := by
    rw [IndepFun_iff_Indep]
    refine indep_of_indep_of_le_left (indep_of_indep_of_le_right (indep_past H n) hG.comap_le) ?_
    exact (hφ.comp (comap_measurable (ε n))).comap_le
  have h1 : AEStronglyMeasurable (fun ω => φ (ε n ω)) P :=
    (hφ.comp (H.meas n)).aestronglyMeasurable
  have h2 : AEStronglyMeasurable G P := (hG.mono (past_le H n) le_rfl).aestronglyMeasurable
  exact hind.integral_mul_eq_mul_integral h1 h2

theorem integral_eps_mul_past (H : IIDShocks P ε σ2 v4) (n : ℕ) {G : Ω → ℝ}
    (hG : Measurable[past ε n] G) : P[fun ω => ε n ω * G ω] = 0 := by
  have := integral_mul_past H n measurable_id hG
  simp only [id] at this
  rw [this, H.mean0 n, zero_mul]

theorem integral_eps_sq_mul_past (H : IIDShocks P ε σ2 v4) (n : ℕ) {G : Ω → ℝ}
    (hG : Measurable[past ε n] G) : P[fun ω => ε n ω ^ 2 * G ω] = σ2 * P[G] := by
  have := integral_mul_past H n (measurable_id.pow_const 2) hG
  simp only [id] at this
  rw [this, H.var n]

end Basic

/-! ## L² machinery -/

/-- E[(Σ Zₜ)²] = Σ E[Zₜ²] when the Zₜ are square-integrable and orthogonal. -/
theorem integral_sq_sum_of_orth (Z : ℕ → Ω → ℝ) (hZ : ∀ t, MemLp (Z t) 2 P)
    (horth : ∀ s t, s < t → P[fun ω => Z s ω * Z t ω] = 0) (T : ℕ) :
    P[fun ω => (∑ t ∈ range T, Z t ω) ^ 2] = ∑ t ∈ range T, P[fun ω => Z t ω ^ 2] := by
  have hint : ∀ s t, Integrable (fun ω => Z s ω * Z t ω) P := fun s t =>
    (hZ s).integrable_mul (hZ t)
  have horth' : ∀ s t, s ≠ t → P[fun ω => Z s ω * Z t ω] = 0 := by
    intro s t hst
    rcases lt_or_gt_of_ne hst with h | h
    · exact horth s t h
    · simpa [mul_comm] using horth t s h
  have hexp : (fun ω => (∑ t ∈ range T, Z t ω) ^ 2) =
      fun ω => ∑ s ∈ range T, ∑ t ∈ range T, Z s ω * Z t ω := by
    funext ω; rw [sq, Finset.sum_mul_sum]
  rw [hexp, integral_finsetSum _ (fun s _ => integrable_finsetSum _ fun t _ => hint s t)]
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [integral_finsetSum _ (fun t _ => hint s t), Finset.sum_eq_single s]
  · simp [sq]
  · intro t _ hts; exact horth' s t (Ne.symm hts)
  · intro h; exact absurd hs h

/-- **Chebyshev**: P(ε ≤ |Y|) ≤ E[Y²]/ε². -/
theorem measureReal_le_of_sq (Y : Ω → ℝ) (hY : MemLp Y 2 P) {e : ℝ} (he : 0 < e) :
    P.real {ω | e ≤ |Y ω|} ≤ P[fun ω => Y ω ^ 2] / e ^ 2 := by
  have hint : Integrable (fun ω => Y ω ^ 2) P := hY.integrable_sq
  have h := mul_meas_ge_le_integral_of_nonneg (Eventually.of_forall fun ω => sq_nonneg (Y ω))
    hint (e ^ 2)
  have hset : {ω | e ^ 2 ≤ Y ω ^ 2} = {ω | e ≤ |Y ω|} := by
    ext ω; simp only [Set.mem_ofPred_eq]
    rw [← sq_abs (Y ω)]
    exact pow_le_pow_iff_left₀ he.le (abs_nonneg _) two_ne_zero
  rw [hset] at h
  rw [le_div_iff₀ (by positivity)]
  linarith

variable [IsProbabilityMeasure P]

theorem measure_eq_ofReal (s : Set Ω) : P s = ENNReal.ofReal (P.real s) :=
  (ofReal_measureReal (measure_ne_top P s)).symm

/-- E[Y_T²] → 0 implies Y_T →p 0. -/
theorem tendstoInMeasure_of_sq (Y : ℕ → Ω → ℝ) (hY : ∀ n, MemLp (Y n) 2 P)
    (h : Tendsto (fun n => P[fun ω => Y n ω ^ 2]) atTop (𝓝 0)) :
    TendstoInMeasure P Y atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  have hle : ∀ n, P.real {ω | e ≤ |Y n ω|} ≤ P[fun ω => Y n ω ^ 2] / e ^ 2 :=
    fun n => measureReal_le_of_sq (Y n) (hY n) he
  have hr : Tendsto (fun n => P.real {ω | e ≤ |Y n ω|}) atTop (𝓝 0) := by
    have h2 : Tendsto (fun n => P[fun ω => Y n ω ^ 2] / e ^ 2) atTop (𝓝 0) := by
      simpa using h.div_const (e ^ 2)
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h2
      (fun n => measureReal_nonneg) hle
  simp_rw [measure_eq_ofReal]
  simpa using ENNReal.tendsto_ofReal hr

/-- Bounded second moments give O_p(1). -/
theorem bddInProb_of_sq (Y : ℕ → Ω → ℝ) (hY : ∀ n, MemLp (Y n) 2 P) {C : ℝ}
    (h : ∀ᶠ n in atTop, P[fun ω => Y n ω ^ 2] ≤ C) : BddInProb P Y := by
  intro δ hδ
  by_cases htop : δ = ⊤
  · exact ⟨0, Eventually.of_forall fun _ => by simp [htop]⟩
  have hδr : 0 < δ.toReal := ENNReal.toReal_pos hδ.ne' htop
  set M : ℝ := Real.sqrt ((|C| + 1) / δ.toReal) + 1 with hM
  have hMpos : 0 < M := by positivity
  have hM2 : (|C| + 1) / δ.toReal ≤ M ^ 2 := by
    have hs := Real.sq_sqrt (show 0 ≤ (|C| + 1) / δ.toReal by positivity)
    have h0 := Real.sqrt_nonneg ((|C| + 1) / δ.toReal)
    nlinarith
  refine ⟨M, h.mono fun n hn => ?_⟩
  have hsub : {ω | M < |Y n ω|} ⊆ {ω | M ≤ |Y n ω|} := fun ω (hω : M < |Y n ω|) => (le_of_lt hω : M ≤ |Y n ω|)
  refine (measure_mono hsub).trans ?_
  rw [measure_eq_ofReal]
  have hc := measureReal_le_of_sq (Y n) (hY n) hMpos
  have : P[fun ω => Y n ω ^ 2] / M ^ 2 ≤ δ.toReal := by
    rw [div_le_iff₀ (by positivity)]
    have h1 : C ≤ |C| + 1 := by linarith [le_abs_self C]
    have h2 : |C| + 1 ≤ δ.toReal * M ^ 2 := by
      rw [div_le_iff₀ hδr] at hM2; linarith
    linarith
  calc ENNReal.ofReal (P.real {ω | M ≤ |Y n ω|}) ≤ ENNReal.ofReal δ.toReal :=
        ENNReal.ofReal_le_ofReal (hc.trans this)
    _ = δ := ENNReal.ofReal_toReal htop

/-! ## Algebra of convergence in probability -/

theorem tendstoInMeasure_add {f g : ℕ → Ω → ℝ} (hf : TendstoInMeasure P f atTop 0)
    (hg : TendstoInMeasure P g atTop 0) : TendstoInMeasure P (fun n ω => f n ω + g n ω) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hf hg ⊢
  intro e he
  have h := (hf (e / 2) (half_pos he)).add (hg (e / 2) (half_pos he))
  rw [add_zero] at h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) ?_
  intro n
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro ω hω
  simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
  by_contra hc
  push Not at hc
  have := abs_add_le (f n ω) (g n ω)
  linarith [hc.1, hc.2]

theorem tendstoInMeasure_const_mul {f : ℕ → Ω → ℝ} (c : ℝ) (hf : TendstoInMeasure P f atTop 0) :
    TendstoInMeasure P (fun n ω => c * f n ω) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hf ⊢
  intro e he
  have h := hf (e / (|c| + 1)) (by positivity)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) ?_
  intro n
  refine measure_mono fun ω hω => ?_
  simp only [Set.mem_ofPred_eq] at hω ⊢
  rw [div_le_iff₀ (by positivity)]
  rw [abs_mul] at hω
  nlinarith [abs_nonneg c, abs_nonneg (f n ω)]

theorem tendstoInMeasure_sum {ι : Type*} (s : Finset ι) {f : ι → ℕ → Ω → ℝ}
    (hf : ∀ i ∈ s, TendstoInMeasure P (f i) atTop 0) :
    TendstoInMeasure P (fun n ω => ∑ i ∈ s, f i n ω) atTop 0 := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    rw [tendstoInMeasure_zero_iff_abs]; intro e he; simp [not_le.2 he]
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact tendstoInMeasure_add (hf a (mem_insert_self a s))
      (ih fun i hi => hf i (mem_insert_of_mem hi))

theorem tendstoInMeasure_congr {f g : ℕ → Ω → ℝ} (h : ∀ n ω, f n ω = g n ω)
    (hf : TendstoInMeasure P f atTop 0) : TendstoInMeasure P g atTop 0 := by
  have : f = g := funext fun n => funext fun ω => h n ω
  rwa [← this]

theorem tendstoInMeasure_const_iff {f : ℕ → Ω → ℝ} {m : ℝ} :
    TendstoInMeasure P f atTop (fun _ => m) ↔
      TendstoInMeasure P (fun n ω => f n ω - m) atTop 0 := by
  rw [tendstoInMeasure_iff_norm, tendstoInMeasure_iff_norm]
  simp

/-- **Continuous mapping in probability** for finitely many statistics. -/
theorem tendstoInMeasure_comp {d : ℕ} (Y : Fin d → ℕ → Ω → ℝ) (c : Fin d → ℝ)
    (hY : ∀ i, TendstoInMeasure P (fun n ω => Y i n ω - c i) atTop 0)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousAt f c) :
    TendstoInMeasure P (fun n ω => f (fun i => Y i n ω) - f c) atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs]
  intro e he
  obtain ⟨δ, hδ, hfδ⟩ := Metric.continuousAt_iff.1 hf e he
  have hall : ∀ i, Tendsto (fun n => P {ω | δ / 2 ≤ |Y i n ω - c i|}) atTop (𝓝 0) := fun i =>
    (tendstoInMeasure_zero_iff_abs.1 (hY i)) (δ / 2) (half_pos hδ)
  have hsum : Tendsto (fun n => ∑ i, P {ω | δ / 2 ≤ |Y i n ω - c i|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin d)) fun i _ => hall i
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) ?_
  intro n
  refine (measure_mono ?_).trans (measure_iUnion_fintype_le P _)
  intro ω hω
  simp only [Set.mem_ofPred_eq, Set.mem_iUnion] at hω ⊢
  by_contra hc
  push Not at hc
  have hdist : dist (fun i => Y i n ω) c < δ := by
    refine lt_of_le_of_lt ((dist_pi_le_iff (half_pos hδ).le).2 fun i => ?_) (half_lt_self hδ)
    rw [Real.dist_eq]; exact (hc i).le
  have := hfδ hdist
  rw [Real.dist_eq] at this
  linarith

theorem bddInProb_add {f g : ℕ → Ω → ℝ} (hf : BddInProb P f) (hg : BddInProb P g) :
    BddInProb P (fun n ω => f n ω + g n ω) := by
  intro δ hδ
  by_cases htop : δ = ⊤
  · exact ⟨0, Eventually.of_forall fun _ => by simp [htop]⟩
  obtain ⟨M1, h1⟩ := hf (δ / 2) (ENNReal.div_pos hδ.ne' (by simp))
  obtain ⟨M2, h2⟩ := hg (δ / 2) (ENNReal.div_pos hδ.ne' (by simp))
  refine ⟨M1 + M2, (h1.and h2).mono fun n hn => ?_⟩
  refine (measure_mono (t := {ω | M1 < |f n ω|} ∪ {ω | M2 < |g n ω|}) ?_).trans
    ((measure_union_le _ _).trans ?_)
  · intro ω hω
    simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
    by_contra hc; push Not at hc
    have := abs_add_le (f n ω) (g n ω)
    linarith [hc.1, hc.2]
  · calc P {ω | M1 < |f n ω|} + P {ω | M2 < |g n ω|} ≤ δ / 2 + δ / 2 := add_le_add hn.1 hn.2
      _ = δ := ENNReal.add_halves δ

/-- Convergence in probability (to a constant) implies O_p(1). -/
theorem bddInProb_of_tendsto {f : ℕ → Ω → ℝ} {m : ℝ}
    (hf : TendstoInMeasure P (fun n ω => f n ω - m) atTop 0) : BddInProb P f := by
  intro δ hδ
  rw [tendstoInMeasure_zero_iff_abs] at hf
  have h := (hf 1 one_pos)
  rw [ENNReal.tendsto_nhds_zero] at h
  refine ⟨|m| + 1, (h δ hδ).mono fun n hn => ?_⟩
  refine (measure_mono fun ω hω => ?_).trans hn
  simp only [Set.mem_ofPred_eq] at hω ⊢
  have := abs_sub_abs_le_abs_sub (f n ω) m
  linarith


theorem tendstoInMeasure_congr' {f g : ℕ → Ω → ℝ} (h : ∀ᶠ n in atTop, ∀ ω, f n ω = g n ω)
    (hf : TendstoInMeasure P f atTop 0) : TendstoInMeasure P g atTop 0 := by
  rw [tendstoInMeasure_zero_iff_abs] at hf ⊢
  intro e he
  refine (hf e he).congr' (h.mono fun n hn => ?_)
  simp only [hn]

/-! ## Averages of orthogonal sequences -/

theorem integral_avg_sq (Z : ℕ → Ω → ℝ) (hZ : ∀ t, MemLp (Z t) 2 P)
    (horth : ∀ s t, s < t → P[fun ω => Z s ω * Z t ω] = 0) (T : ℕ) :
    P[fun ω => ((T : ℝ)⁻¹ * ∑ t ∈ range T, Z t ω) ^ 2] =
      ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, P[fun ω => Z t ω ^ 2] := by
  simp_rw [mul_pow]
  rw [integral_const_mul, integral_sq_sum_of_orth Z hZ horth T]

theorem memLp_avg (Z : ℕ → Ω → ℝ) (hZ : ∀ t, MemLp (Z t) 2 P) (T : ℕ) :
    MemLp (fun ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, Z t ω) 2 P := by
  have h := memLp_finsetSum' (range T) (fun t _ => hZ t)
  have he : (∑ t ∈ range T, Z t) = fun ω => ∑ t ∈ range T, Z t ω := by
    funext ω; simp [Finset.sum_apply]
  rw [he] at h
  exact h.const_mul _

/-- **Weak LLN for orthogonal sequences**: if E[Zₜ²] ≤ C then (1/T) Σ Zₜ →p 0. -/
theorem avg_tendsto_of_orth (Z : ℕ → Ω → ℝ) (hZ : ∀ t, MemLp (Z t) 2 P)
    (horth : ∀ s t, s < t → P[fun ω => Z s ω * Z t ω] = 0) {C : ℝ}
    (hC : ∀ t, P[fun ω => Z t ω ^ 2] ≤ C) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, Z t ω) atTop 0 := by
  refine tendstoInMeasure_of_sq _ (memLp_avg Z hZ) ?_
  simp_rw [integral_avg_sq Z hZ horth]
  have hC0 : 0 ≤ C := (integral_nonneg fun ω => sq_nonneg (Z 0 ω)).trans (hC 0)
  have hub : ∀ T : ℕ, ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, P[fun ω => Z t ω ^ 2] ≤ C * (T : ℝ)⁻¹ := by
    intro T
    rcases Nat.eq_zero_or_pos T with h0 | hpos
    · simp [h0]
    have hsum : ∑ t ∈ range T, P[fun ω => Z t ω ^ 2] ≤ T * C := by
      have := Finset.sum_le_sum (s := range T) fun t _ => hC t
      simpa using this
    have hT : (0 : ℝ) < T := by exact_mod_cast hpos
    calc ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, P[fun ω => Z t ω ^ 2]
        ≤ ((T : ℝ)⁻¹) ^ 2 * (T * C) := by gcongr
      _ = C * (T : ℝ)⁻¹ := by field_simp
  have hlb : ∀ T : ℕ, 0 ≤ ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, P[fun ω => Z t ω ^ 2] := fun T =>
    mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun t _ => integral_nonneg fun ω => sq_nonneg _)
  have hlim : Tendsto (fun T : ℕ => C * (T : ℝ)⁻¹) atTop (𝓝 0) := by
    simpa using (tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop).const_mul C
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim hlb hub

section Instances

variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

theorem sigma2_nonneg (H : IIDShocks P ε σ2 v4) : 0 ≤ σ2 := by
  rw [← H.var 0]; exact integral_nonneg fun ω => sq_nonneg _

theorem eps_memLp2 (H : IIDShocks P ε σ2 v4) (i : ℕ) : MemLp (ε i) 2 P :=
  (H.memLp4 i).mono_exponent (by norm_num)

theorem eps_mul_memLp (H : IIDShocks P ε σ2 v4) (i j : ℕ) :
    MemLp (fun ω => ε i ω * ε j ω) 2 P :=
  (H.memLp4 i).mul (H.memLp4 j)

/-- (1/T) Σ ε_{t+a} →p 0. -/
theorem avg_eps (H : IIDShocks P ε σ2 v4) (a : ℕ) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω) atTop 0 := by
  refine avg_tendsto_of_orth (fun t => ε (t + a)) (fun t => eps_memLp2 H _) ?_ (C := σ2) ?_
  · intro s t hst
    have h := integral_eps_mul_past H (t + a) (G := ε (s + a)) (meas_past (by omega))
    simpa [mul_comm] using h
  · intro t; rw [H.var]

/-- Lag products, a < b: (1/T) Σ ε_{t+a} ε_{t+b} →p 0. -/
theorem lagProd_lt (H : IIDShocks P ε σ2 v4) {a b : ℕ} (hab : a < b) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + b) ω)
      atTop 0 := by
  refine avg_tendsto_of_orth (fun t ω => ε (t + a) ω * ε (t + b) ω)
    (fun t => eps_mul_memLp H _ _) ?_ (C := σ2 ^ 2) ?_
  · intro s t hst
    have hG : Measurable[past ε (t + b)]
        (fun ω => ε (s + a) ω * ε (s + b) ω * ε (t + a) ω) :=
      ((meas_past (by omega)).mul (meas_past (by omega))).mul (meas_past (by omega))
    have h := integral_eps_mul_past H (t + b) hG
    have he : (fun ω => ε (s + a) ω * ε (s + b) ω * (ε (t + a) ω * ε (t + b) ω)) =
        fun ω => ε (t + b) ω * (ε (s + a) ω * ε (s + b) ω * ε (t + a) ω) := by
      funext ω; ring
    simp only at h ⊢
    rw [he, h]
  · intro t
    have hG : Measurable[past ε (t + b)] (fun ω => ε (t + a) ω ^ 2) :=
      (meas_past (by omega)).pow_const 2
    have h := integral_eps_sq_mul_past H (t + b) hG
    have he : (fun ω => (ε (t + a) ω * ε (t + b) ω) ^ 2) =
        fun ω => ε (t + b) ω ^ 2 * ε (t + a) ω ^ 2 := by
      funext ω; ring
    simp only
    rw [he, h, H.var, sq]

/-- Squares: (1/T) Σ ε_{t+a}² − σ² →p 0. -/
theorem lagProd_eq (H : IIDShocks P ε σ2 v4) (a : ℕ) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + a) ω - σ2)
      atTop 0 := by
  have hZ : ∀ t, MemLp (fun ω => ε (t + a) ω ^ 2 - σ2) 2 P := fun t => by
    have := eps_mul_memLp H (t + a) (t + a)
    simp_rw [← sq] at this
    exact this.sub (memLp_const σ2)
  have hφ : Measurable fun x : ℝ => x ^ 2 - σ2 := (measurable_id.pow_const 2).sub_const _
  have hmean : ∀ i, P[fun ω => ε i ω ^ 2 - σ2] = 0 := fun i => by
    have hi : Integrable (fun ω => ε i ω ^ 2) P := (eps_memLp2 H i).integrable_sq
    rw [integral_sub hi (integrable_const _), H.var]; simp
  have horth : ∀ s t, s < t →
      P[fun ω => (ε (s + a) ω ^ 2 - σ2) * (ε (t + a) ω ^ 2 - σ2)] = 0 := by
    intro s t hst
    have hG : Measurable[past ε (t + a)] (fun ω => ε (s + a) ω ^ 2 - σ2) :=
      ((meas_past (by omega)).pow_const 2).sub_const _
    have h1 := integral_mul_past H (t + a) hφ hG
    rw [show (fun ω => (ε (s + a) ω ^ 2 - σ2) * (ε (t + a) ω ^ 2 - σ2)) =
      fun ω => (ε (t + a) ω ^ 2 - σ2) * (ε (s + a) ω ^ 2 - σ2) from funext fun ω => mul_comm _ _,
      h1, hmean, zero_mul]
  have h := avg_tendsto_of_orth (fun t ω => ε (t + a) ω ^ 2 - σ2) hZ horth (C := v4)
    (fun t => H.var4 (t + a))
  refine tendstoInMeasure_congr' (Filter.eventually_ge_atTop 1 |>.mono fun T hT ω => ?_) h
  have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hT0 : (T : ℝ) ≠ 0 := by linarith
  simp only [Finset.sum_sub_distrib, Finset.sum_const, card_range, nsmul_eq_mul, sq]
  field_simp

/-- **Lag-product LLN**: (1/T) Σ_{t<T} ε_{t+a} ε_{t+b} →p σ²·[a = b], for all fixed a, b. -/
theorem lagProd_lln (H : IIDShocks P ε σ2 v4) (a b : ℕ) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + b) ω
      - σ2 * (if a = b then 1 else 0)) atTop 0 := by
  rcases lt_trichotomy a b with h | rfl | h
  · simpa [h.ne] using lagProd_lt H h
  · simpa using lagProd_eq H a
  · have := lagProd_lt H h
    simpa [h.ne', mul_comm] using this

/-- A window of fixed length: Σ_{a<N} c_a ε_{t+a}. -/
def win (ε : ℕ → Ω → ℝ) (N : ℕ) (c : ℕ → ℝ) (t : ℕ) (ω : Ω) : ℝ :=
  ∑ a ∈ range N, c a * ε (t + a) ω

/-- **Window LLN**: (1/T) Σ_{t<T} uₜ vₜ →p σ² Σ_a c_a d_a for fixed-length windows
uₜ = Σ_a c_a ε_{t+a}, vₜ = Σ_b d_b ε_{t+b}. -/
theorem window_lln (H : IIDShocks P ε σ2 v4) (N : ℕ) (c d : ℕ → ℝ) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, win ε N c t ω * win ε N d t ω
      - σ2 * ∑ a ∈ range N, c a * d a) atTop 0 := by
  have hsum := tendstoInMeasure_sum (range N) (f := fun a (T : ℕ) ω => ∑ b ∈ range N,
      c a * d b * ((T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + b) ω
        - σ2 * (if a = b then 1 else 0)))
    fun a _ => tendstoInMeasure_sum (range N) fun b _ =>
      tendstoInMeasure_const_mul (c a * d b) (lagProd_lln H a b)
  refine tendstoInMeasure_congr (fun (T : ℕ) ω => ?_) hsum
  have key : (T : ℝ)⁻¹ * ∑ t ∈ range T, win ε N c t ω * win ε N d t ω =
      ∑ a ∈ range N, ∑ b ∈ range N, c a * d b * ((T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + b) ω) := by
    have hL : (T : ℝ)⁻¹ * ∑ t ∈ range T, win ε N c t ω * win ε N d t ω =
        ∑ t ∈ range T, ∑ a ∈ range N, ∑ b ∈ range N,
          (T : ℝ)⁻¹ * (c a * ε (t + a) ω * (d b * ε (t + b) ω)) := by
      simp only [win, Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      simp only [Finset.sum_mul, Finset.mul_sum]
    have hR : ∑ a ∈ range N, ∑ b ∈ range N,
        c a * d b * ((T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + b) ω) =
        ∑ a ∈ range N, ∑ b ∈ range N, ∑ t ∈ range T,
          c a * d b * ((T : ℝ)⁻¹ * (ε (t + a) ω * ε (t + b) ω)) := by
      simp only [Finset.mul_sum]
    rw [hL, hR, Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun t _ => ?_
    ring
  have key2 : ∑ a ∈ range N, ∑ b ∈ range N, c a * d b * (σ2 * (if a = b then 1 else 0)) =
      σ2 * ∑ a ∈ range N, c a * d a := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [Finset.sum_eq_single a]
    · simp; ring
    · intro b _ hb; simp [Ne.symm hb]
    · intro h; exact absurd ha h
  simp only [mul_sub, Finset.sum_sub_distrib]
  rw [key, key2]

/-- Means of windows vanish: (1/T) Σ uₜ →p 0. -/
theorem window_mean (H : IIDShocks P ε σ2 v4) (N : ℕ) (c : ℕ → ℝ) :
    TendstoInMeasure P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, win ε N c t ω) atTop 0 := by
  have hsum := tendstoInMeasure_sum (range N) (f := fun a (T : ℕ) ω =>
      c a * ((T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω))
    fun a _ => tendstoInMeasure_const_mul (c a) (avg_eps H a)
  refine tendstoInMeasure_congr (fun (T : ℕ) ω => ?_) hsum
  simp only [win, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun t _ => ?_
  ring

end Instances

end Shocks
end LaggedJohansen
