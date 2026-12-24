/-
Tier 4 (continued): the lagged pair built from actual shocks.

Model: unrestricted constant, no lagged differences (p = 0), lag k ≥ 1, shocks as in
`Shocks.IIDShocks`. Observation t = 0, …, T−1 of the VECM for Zₜ = (Xₜ, X_{t−k}) is indexed so
that every index is ≥ 0:
* differences  R₀ₜ = (ε_{t+k}, εₜ)              (ΔX_{n+1} = εₙ),
* lagged levels  (X_{t+k}, Xₜ), rotated to  Dₜ = X_{t+k} − Xₜ (stationary) and X_{t+k} (trend).
All moments are demeaned (the unrestricted-constant case, i.e. the τ_μ / 8.18 case).

Proved here (no `sorry`):
* `walk_sq_integral`: E[Xₙ²] = n σ²;
* `walk_cross_bdd`: (1/T) Σ ε_{t+a} X_{t+b} = O_p(1) for all fixed a, b;
* `h_bdd`: the demeaned cross-moments h = S₀,X are O_p(1) (both components);
* `mu_lim_p0`: **μ_T →p 1/k**, i.e. the hypothesis `mu_lim` of `LaggedPairAsymptotics`, with
  m = 1/(k − p) for p = 0, as the write-up predicted;
* `lagged_pair_p0_limit`: the main theorem with `mu_lim` removed from the assumptions.
-/
import Mathlib
import LaggedJohansen.Shocks

open MeasureTheory Filter ProbabilityTheory Topology Finset
open scoped ENNReal NNReal

namespace LaggedJohansen
namespace Shocks

set_option linter.unusedSectionVars false

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable {ε : ℕ → Ω → ℝ} {σ2 v4 : ℝ}

/-! ## The random walk -/

theorem walk_sq_integral (H : IIDShocks P ε σ2 v4) (n : ℕ) :
    P[fun ω => walk ε n ω ^ 2] = n * σ2 := by
  have h := integral_sq_sum_of_orth ε (fun t => eps_memLp2 H t) (fun s t hst => by
    have := integral_eps_mul_past H t (G := ε s) (meas_past hst)
    simpa [mul_comm] using this) n
  simp only [walk]
  rw [h]
  simp [H.var]

theorem bddInProb_sum {ι : Type*} (s : Finset ι) {f : ι → ℕ → Ω → ℝ}
    (hf : ∀ i ∈ s, BddInProb P (f i)) : BddInProb P (fun n ω => ∑ i ∈ s, f i n ω) := by
  classical
  induction s using Finset.induction_on with
  | empty => intro δ hδ; exact ⟨0, Eventually.of_forall fun _ => by simp⟩
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact bddInProb_add (hf a (mem_insert_self a s)) (ih fun i hi => hf i (mem_insert_of_mem hi))

theorem bddInProb_congr {f g : ℕ → Ω → ℝ} (h : ∀ n ω, f n ω = g n ω) (hf : BddInProb P f) :
    BddInProb P g := by
  have : f = g := funext fun n => funext fun ω => h n ω
  rwa [← this]

/-- Case b ≤ a: (1/T) Σ ε_{t+a} X_{t+b} has bounded second moment. -/
theorem walk_cross_bdd_le (H : IIDShocks P ε σ2 v4) {a b : ℕ} (hba : b ≤ a) :
    BddInProb P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * walk ε (t + b) ω) := by
  set Z : ℕ → Ω → ℝ := fun t ω => ε (t + a) ω * walk ε (t + b) ω with hZdef
  have hZ : ∀ t, MemLp (Z t) 2 P := fun t => (H.memLp4 _).mul (walk_memLp H _)
  have horth : ∀ s t, s < t → P[fun ω => Z s ω * Z t ω] = 0 := by
    intro s t hst
    have hG : Measurable[past ε (t + a)]
        (fun ω => ε (s + a) ω * walk ε (s + b) ω * walk ε (t + b) ω) :=
      ((meas_past (by omega)).mul (meas_past_walk (by omega))).mul (meas_past_walk (by omega))
    have h := integral_eps_mul_past H (t + a) hG
    have he : (fun ω => Z s ω * Z t ω) =
        fun ω => ε (t + a) ω * (ε (s + a) ω * walk ε (s + b) ω * walk ε (t + b) ω) := by
      funext ω; simp only [hZdef]; ring
    rw [he, h]
  have hdiag : ∀ t, P[fun ω => Z t ω ^ 2] = σ2 * ((t + b : ℕ) * σ2) := by
    intro t
    have hG : Measurable[past ε (t + a)] (fun ω => walk ε (t + b) ω ^ 2) :=
      (meas_past_walk (by omega)).pow_const 2
    have h := integral_eps_sq_mul_past H (t + a) hG
    have he : (fun ω => Z t ω ^ 2) = fun ω => ε (t + a) ω ^ 2 * walk ε (t + b) ω ^ 2 := by
      funext ω; simp only [hZdef]; ring
    rw [he, h, walk_sq_integral H]
  have hs0 := sigma2_nonneg H
  refine bddInProb_of_sq _ (memLp_avg Z hZ) (C := σ2 ^ 2 * (1 + b)) ?_
  refine (Filter.eventually_ge_atTop 1).mono fun T hT => ?_
  rw [integral_avg_sq Z hZ horth]
  simp_rw [hdiag]
  have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hterm : ∀ t ∈ range T, σ2 * (((t + b : ℕ) : ℝ) * σ2) ≤ σ2 ^ 2 * ((T : ℝ) * (1 + b)) := by
    intro t ht
    have htT : (t : ℝ) ≤ T := by exact_mod_cast (mem_range.1 ht).le
    have : ((t + b : ℕ) : ℝ) ≤ (T : ℝ) * (1 + b) := by
      push_cast; nlinarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
    calc σ2 * (((t + b : ℕ) : ℝ) * σ2) = σ2 ^ 2 * ((t + b : ℕ) : ℝ) := by ring
      _ ≤ σ2 ^ 2 * ((T : ℝ) * (1 + b)) := by gcongr
  have hsum := Finset.sum_le_sum hterm
  simp only [Finset.sum_const, card_range, nsmul_eq_mul] at hsum
  have hT0 : (0 : ℝ) < T := by linarith
  calc ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, σ2 * (((t + b : ℕ) : ℝ) * σ2)
      ≤ ((T : ℝ)⁻¹) ^ 2 * (T * (σ2 ^ 2 * (T * (1 + b)))) := by gcongr
    _ = σ2 ^ 2 * (1 + b) := by field_simp

/-- **(1/T) Σ_{t<T} ε_{t+a} X_{t+b} = O_p(1)** for every fixed a, b. -/
theorem walk_cross_bdd (H : IIDShocks P ε σ2 v4) (a b : ℕ) :
    BddInProb P (fun (T : ℕ) ω => (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * walk ε (t + b) ω) := by
  rcases le_or_gt b a with hba | hab
  · exact walk_cross_bdd_le H hba
  obtain ⟨j, rfl⟩ : ∃ j, b = a + j := ⟨b - a, by omega⟩
  have h1 := walk_cross_bdd_le H (le_refl a)
  have h2 : ∀ i ∈ range j, BddInProb P (fun (T : ℕ) ω =>
      (T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω * ε (t + (a + i)) ω) := fun i _ =>
    bddInProb_of_tendsto (m := σ2 * (if a = a + i then 1 else 0)) (lagProd_lln H a (a + i))
  have hb := bddInProb_add h1 (bddInProb_sum (range j) h2)
  refine bddInProb_congr (fun T ω => ?_) hb
  have hw : ∀ t, walk ε (t + (a + j)) ω = walk ε (t + a) ω + ∑ i ∈ range j, ε (t + (a + i)) ω := by
    intro t
    simp only [walk]
    rw [show t + (a + j) = (t + a) + j by omega, Finset.sum_range_add]
    simp [add_assoc]
  simp only [hw, mul_add, Finset.mul_sum, Finset.sum_add_distrib]
  rw [Finset.sum_comm]

/-! ## Products of O_p sequences with compensating scales -/

theorem bddInProb_mul {f g : ℕ → Ω → ℝ} (hf : BddInProb P f) (hg : BddInProb P g) :
    BddInProb P (fun n ω => f n ω * g n ω) := by
  intro δ hδ
  by_cases htop : δ = ⊤
  · exact ⟨0, Eventually.of_forall fun _ => by simp [htop]⟩
  obtain ⟨M1, h1⟩ := hf (δ / 2) (ENNReal.div_pos hδ.ne' (by simp))
  obtain ⟨M2, h2⟩ := hg (δ / 2) (ENNReal.div_pos hδ.ne' (by simp))
  set A := max M1 0
  set B := max M2 0
  refine ⟨A * B, (h1.and h2).mono fun n hn => ?_⟩
  refine (measure_mono (t := {ω | M1 < |f n ω|} ∪ {ω | M2 < |g n ω|}) ?_).trans
    ((measure_union_le _ _).trans ?_)
  · intro ω hω
    simp only [Set.mem_ofPred_eq, Set.mem_union] at hω ⊢
    by_contra hc; push Not at hc
    have ha : |f n ω| ≤ A := hc.1.trans (le_max_left _ _)
    have hb : |g n ω| ≤ B := hc.2.trans (le_max_left _ _)
    rw [abs_mul] at hω
    have : |f n ω| * |g n ω| ≤ A * B :=
      mul_le_mul ha hb (abs_nonneg _) (le_max_right _ _)
    linarith
  · calc P {ω | M1 < |f n ω|} + P {ω | M2 < |g n ω|} ≤ δ / 2 + δ / 2 := add_le_add hn.1 hn.2
      _ = δ := ENNReal.add_halves δ

/-- √T · (1/T) Σ ε_{t+a} = O_p(1). -/
theorem sqrt_avg_eps_bdd (H : IIDShocks P ε σ2 v4) (a : ℕ) :
    BddInProb P (fun (T : ℕ) ω => Real.sqrt T * ((T : ℝ)⁻¹ * ∑ t ∈ range T, ε (t + a) ω)) := by
  have hZ : ∀ t, MemLp (ε (t + a)) 2 P := fun t => eps_memLp2 H _
  have horth : ∀ s t, s < t → P[fun ω => ε (s + a) ω * ε (t + a) ω] = 0 := by
    intro s t hst
    have := integral_eps_mul_past H (t + a) (G := ε (s + a)) (meas_past (by omega))
    simpa [mul_comm] using this
  refine bddInProb_of_sq _ (fun T => (memLp_avg (fun t => ε (t + a)) hZ T).const_mul _)
    (C := σ2) (Eventually.of_forall fun T => ?_)
  simp_rw [mul_pow]
  rw [integral_const_mul]
  have h := integral_avg_sq (fun t => ε (t + a)) hZ horth T
  simp only at h
  simp_rw [← mul_pow]
  rw [h]
  simp only [H.var, Finset.sum_const, card_range, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos T with h0 | hpos
  · simp [h0, sigma2_nonneg H]
  have hT : (0 : ℝ) < T := by exact_mod_cast hpos
  rw [Real.sq_sqrt hT.le]
  field_simp
  rfl

/-- (1/√T) · (1/T) Σ X_{t+b} = O_p(1). -/
theorem scaled_avg_walk_bdd (H : IIDShocks P ε σ2 v4) (b : ℕ) :
    BddInProb P (fun (T : ℕ) ω => (Real.sqrt T)⁻¹ * ((T : ℝ)⁻¹ * ∑ t ∈ range T, walk ε (t + b) ω)) := by
  have hs0 := sigma2_nonneg H
  have hmem : ∀ T : ℕ, MemLp (fun ω => (Real.sqrt T)⁻¹ * ((T : ℝ)⁻¹ *
      ∑ t ∈ range T, walk ε (t + b) ω)) 2 P := fun T => by
    have h := memLp_finsetSum' (range T) (fun t _ => (walk_memLp H (t + b)).mono_exponent
      (p := 2) (by norm_num))
    have he : (∑ t ∈ range T, walk ε (t + b)) = fun ω => ∑ t ∈ range T, walk ε (t + b) ω := by
      funext ω; simp [Finset.sum_apply]
    rw [he] at h
    exact (h.const_mul _).const_mul _
  refine bddInProb_of_sq _ hmem (C := σ2 * (1 + b)) ?_
  refine (Filter.eventually_ge_atTop 1).mono fun T hT => ?_
  have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hT0 : (0 : ℝ) < T := by linarith
  -- Cauchy–Schwarz: (Σ Xₜ)² ≤ T Σ Xₜ²
  have hint : ∀ t, Integrable (fun ω => walk ε (t + b) ω ^ 2) P := fun t =>
    ((walk_memLp H (t + b)).mono_exponent (p := 2) (by norm_num)).integrable_sq
  have hCS : ∀ ω, (∑ t ∈ range T, walk ε (t + b) ω) ^ 2 ≤
      T * ∑ t ∈ range T, walk ε (t + b) ω ^ 2 := fun ω => by
    simpa using sq_sum_le_card_mul_sum_sq (s := range T) (f := fun t => walk ε (t + b) ω)
  have hpt : ∀ ω, ((Real.sqrt T)⁻¹ * ((T : ℝ)⁻¹ * ∑ t ∈ range T, walk ε (t + b) ω)) ^ 2 ≤
      ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, walk ε (t + b) ω ^ 2 := fun ω => by
    rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hT0.le]
    have := hCS ω
    calc (T : ℝ)⁻¹ * (((T : ℝ)⁻¹) ^ 2 * (∑ t ∈ range T, walk ε (t + b) ω) ^ 2)
        ≤ (T : ℝ)⁻¹ * (((T : ℝ)⁻¹) ^ 2 * (T * ∑ t ∈ range T, walk ε (t + b) ω ^ 2)) := by
          gcongr
      _ = ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, walk ε (t + b) ω ^ 2 := by field_simp
  have hI : P[fun ω => ((Real.sqrt T)⁻¹ * ((T : ℝ)⁻¹ * ∑ t ∈ range T, walk ε (t + b) ω)) ^ 2] ≤
      P[fun ω => ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, walk ε (t + b) ω ^ 2] :=
    integral_mono ((hmem T).integrable_sq)
      ((integrable_finsetSum _ fun t _ => hint t).const_mul _) hpt
  refine hI.trans ?_
  rw [integral_const_mul, integral_finsetSum _ fun t _ => hint t]
  simp_rw [walk_sq_integral H]
  have hterm : ∀ t ∈ range T, ((t + b : ℕ) : ℝ) * σ2 ≤ σ2 * ((T : ℝ) * (1 + b)) := by
    intro t ht
    have htT : (t : ℝ) ≤ T := by exact_mod_cast (mem_range.1 ht).le
    have : ((t + b : ℕ) : ℝ) ≤ (T : ℝ) * (1 + b) := by
      push_cast; nlinarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
    nlinarith
  have hsum := Finset.sum_le_sum hterm
  simp only [Finset.sum_const, card_range, nsmul_eq_mul] at hsum
  calc ((T : ℝ)⁻¹) ^ 2 * ∑ t ∈ range T, ((t + b : ℕ) : ℝ) * σ2
      ≤ ((T : ℝ)⁻¹) ^ 2 * (T * (σ2 * (T * (1 + b)))) := by gcongr
    _ = σ2 * (1 + b) := by field_simp

/-! ## The lagged pair with p = 0 and an unrestricted constant -/

/-- Sample average (1/T) Σ_{t<T} fₜ. -/
noncomputable def avg (f : ℕ → Ω → ℝ) (T : ℕ) (ω : Ω) : ℝ := (T : ℝ)⁻¹ * ∑ t ∈ range T, f t ω

/-- Demeaned sample cross-moment (1/T) Σ (fₜ − f̄)(gₜ − ḡ) = mean(fg) − f̄ ḡ. -/
noncomputable def dm (f g : ℕ → Ω → ℝ) (T : ℕ) (ω : Ω) : ℝ :=
  avg (fun t ω => f t ω * g t ω) T ω - avg f T ω * avg g T ω

/-- The pieces of observation t: R₀ₜ = (e1, e2), and the rotated lagged levels (D, Xl). -/
def e1 (ε : ℕ → Ω → ℝ) (k : ℕ) (t : ℕ) (ω : Ω) : ℝ := ε (t + k) ω
def e2 (ε : ℕ → Ω → ℝ) (t : ℕ) (ω : Ω) : ℝ := ε t ω
def Dl (ε : ℕ → Ω → ℝ) (k : ℕ) (t : ℕ) (ω : Ω) : ℝ := walk ε (t + k) ω - walk ε t ω
def Xl (ε : ℕ → Ω → ℝ) (k : ℕ) (t : ℕ) (ω : Ω) : ℝ := walk ε (t + k) ω

/-- The Johansen moments of the lagged pair (p = 0, unrestricted constant), sample size T. -/
noncomputable def momP0 (ε : ℕ → Ω → ℝ) (k T : ℕ) (ω : Ω) : Reduction.Moments :=
  Reduction.Two.mk (dm (e1 ε k) (e1 ε k) T ω) (dm (e1 ε k) (e2 ε) T ω) (dm (e2 ε) (e2 ε) T ω)
    ![dm (e1 ε k) (Dl ε k) T ω, dm (e2 ε) (Dl ε k) T ω]
    ![dm (e1 ε k) (Xl ε k) T ω, dm (e2 ε) (Xl ε k) T ω]
    (dm (Dl ε k) (Dl ε k) T ω) (dm (Xl ε k) (Dl ε k) T ω) (dm (Xl ε k) (Xl ε k) T ω)

/-- Window coefficients over a = 0, …, k. -/
def cE1 (k : ℕ) (a : ℕ) : ℝ := if a = k then 1 else 0
def cE2 (a : ℕ) : ℝ := if a = 0 then 1 else 0
def cD (k : ℕ) (a : ℕ) : ℝ := if a < k then 1 else 0

theorem win_e1 (k : ℕ) : win ε (k + 1) (cE1 k) = e1 ε k := by
  funext t ω; simp [win, cE1, e1, Finset.sum_range_succ]

theorem win_e2 (k : ℕ) : win ε (k + 1) cE2 = e2 ε := by
  funext t ω; simp [win, cE2, e2]

theorem win_D (k : ℕ) : win ε (k + 1) (cD k) = Dl ε k := by
  funext t ω
  simp only [win, cD, Dl, walk, Finset.sum_range_succ, lt_irrefl, if_false, zero_mul, add_zero]
  rw [Finset.sum_range_add]
  have : ∀ a ∈ range k, (if a < k then (1 : ℝ) else 0) * ε (t + a) ω = ε (t + a) ω := by
    intro a ha; simp [mem_range.1 ha]
  rw [Finset.sum_congr rfl this]
  ring

theorem pop_e1e1 (k : ℕ) : ∑ a ∈ range (k + 1), cE1 k a * cE1 k a = 1 := by
  simp [cE1, Finset.sum_range_succ]

theorem pop_e1e2 {k : ℕ} (hk : 1 ≤ k) : ∑ a ∈ range (k + 1), cE1 k a * cE2 a = 0 := by
  refine Finset.sum_eq_zero fun a _ => ?_
  simp only [cE1, cE2]
  split_ifs with h1 h2 <;> (try simp) <;> omega

theorem pop_e2e2 (k : ℕ) : ∑ a ∈ range (k + 1), cE2 a * cE2 a = 1 := by
  simp [cE2]

theorem pop_e1D (k : ℕ) : ∑ a ∈ range (k + 1), cE1 k a * cD k a = 0 := by
  refine Finset.sum_eq_zero fun a _ => ?_
  simp only [cE1, cD]
  split_ifs with h1 h2 <;> (try simp) <;> omega

theorem pop_e2D {k : ℕ} (hk : 1 ≤ k) : ∑ a ∈ range (k + 1), cE2 a * cD k a = 1 := by
  rw [Finset.sum_eq_single 0]
  · simp [cE2, cD, show 0 < k by omega]
  · intro b _ hb; simp [cE2, hb]
  · intro h; exact absurd (mem_range.2 (by omega)) h

theorem pop_DD (k : ℕ) : ∑ a ∈ range (k + 1), cD k a * cD k a = k := by
  rw [Finset.sum_range_succ]
  have : ∀ a ∈ range k, cD k a * cD k a = 1 := by intro a ha; simp [cD, mem_range.1 ha]
  rw [Finset.sum_congr rfl this]
  simp [cD]

/-- The nine sample statistics that μ depends on. -/
noncomputable def muStats (ε : ℕ → Ω → ℝ) (k : ℕ) : Fin 9 → ℕ → Ω → ℝ :=
  ![avg (fun t ω => e1 ε k t ω * e1 ε k t ω), avg (fun t ω => e1 ε k t ω * e2 ε t ω),
    avg (fun t ω => e2 ε t ω * e2 ε t ω), avg (fun t ω => e1 ε k t ω * Dl ε k t ω),
    avg (fun t ω => e2 ε t ω * Dl ε k t ω), avg (fun t ω => Dl ε k t ω * Dl ε k t ω),
    avg (e1 ε k), avg (e2 ε), avg (Dl ε k)]

/-- Their probability limits. -/
noncomputable def muLimits (σ2 : ℝ) (k : ℕ) : Fin 9 → ℝ :=
  ![σ2, 0, σ2, 0, σ2, k * σ2, 0, 0, 0]

/-- μ as an explicit function of the nine statistics. -/
noncomputable def muFun (v : Fin 9 → ℝ) : ℝ :=
  Reduction.Two.Q (v 0 - v 6 * v 6) (v 1 - v 6 * v 7) (v 2 - v 7 * v 7)
    ![v 3 - v 6 * v 8, v 4 - v 7 * v 8] ![v 3 - v 6 * v 8, v 4 - v 7 * v 8] / (v 5 - v 8 * v 8)

theorem mu_eq_muFun (k T : ℕ) (ω : Ω) :
    (momP0 ε k T ω).mu = muFun (fun i => muStats ε k i T ω) := by
  simp [Reduction.Moments.mu, momP0, Reduction.Two.mk, muFun, muStats, dm]

theorem muFun_limit {k : ℕ} (hk : 1 ≤ k) {σ2 : ℝ} (hs : 0 < σ2) :
    muFun (muLimits σ2 k) = 1 / k := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  simp [muFun, muLimits, Reduction.Two.Q]
  field_simp

theorem muFun_continuousAt {k : ℕ} (hk : 1 ≤ k) {σ2 : ℝ} (hs : 0 < σ2) :
    ContinuousAt muFun (muLimits σ2 k) := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hform : muFun = fun v : Fin 9 → ℝ =>
      ((v 2 - v 7 * v 7) * (v 3 - v 6 * v 8) * (v 3 - v 6 * v 8)
        - (v 1 - v 6 * v 7) * ((v 3 - v 6 * v 8) * (v 4 - v 7 * v 8)
            + (v 4 - v 7 * v 8) * (v 3 - v 6 * v 8))
        + (v 0 - v 6 * v 6) * (v 4 - v 7 * v 8) * (v 4 - v 7 * v 8))
      / ((v 0 - v 6 * v 6) * (v 2 - v 7 * v 7) - (v 1 - v 6 * v 7) ^ 2)
      / (v 5 - v 8 * v 8) := by
    funext v; simp [muFun, Reduction.Two.Q]
  rw [hform]
  have hN : Continuous fun v : Fin 9 → ℝ =>
      (v 2 - v 7 * v 7) * (v 3 - v 6 * v 8) * (v 3 - v 6 * v 8)
        - (v 1 - v 6 * v 7) * ((v 3 - v 6 * v 8) * (v 4 - v 7 * v 8)
            + (v 4 - v 7 * v 8) * (v 3 - v 6 * v 8))
        + (v 0 - v 6 * v 6) * (v 4 - v 7 * v 8) * (v 4 - v 7 * v 8) := by fun_prop
  have hD1 : Continuous fun v : Fin 9 → ℝ =>
      (v 0 - v 6 * v 6) * (v 2 - v 7 * v 7) - (v 1 - v 6 * v 7) ^ 2 := by fun_prop
  have hD2 : Continuous fun v : Fin 9 → ℝ => v 5 - v 8 * v 8 := by fun_prop
  have h1 : (fun v : Fin 9 → ℝ => (v 0 - v 6 * v 6) * (v 2 - v 7 * v 7) - (v 1 - v 6 * v 7) ^ 2)
      (muLimits σ2 k) ≠ 0 := by
    simp only [muLimits]; simp; exact hs.ne'
  have h2 : (fun v : Fin 9 → ℝ => v 5 - v 8 * v 8) (muLimits σ2 k) ≠ 0 := by
    simp only [muLimits]; simp; exact ⟨by omega, hs.ne'⟩
  exact (hN.continuousAt.div hD1.continuousAt h1).div hD2.continuousAt h2

theorem muStats_tendsto (H : IIDShocks P ε σ2 v4) {k : ℕ} (hk : 1 ≤ k) (i : Fin 9) :
    TendstoInMeasure P (fun n ω => muStats ε k i n ω - muLimits σ2 k i) atTop 0 := by
  have W := fun c d => window_lln H (k + 1) c d
  have Mn := fun c => window_mean H (k + 1) c
  fin_cases i <;> simp only [muStats, muLimits, avg, Fin.zero_eta, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Fin.reduceFinMk, sub_zero]
  · have h := W (cE1 k) (cE1 k); rw [pop_e1e1, win_e1] at h; simpa using h
  · have h := W (cE1 k) cE2; rw [pop_e1e2 hk, win_e1, win_e2] at h; simpa using h
  · have h := W cE2 cE2; rw [pop_e2e2, win_e2] at h; simpa using h
  · have h := W (cE1 k) (cD k); rw [pop_e1D, win_e1, win_D] at h; simpa using h
  · have h := W cE2 (cD k); rw [pop_e2D hk, win_e2, win_D] at h; simpa using h
  · have h := W (cD k) (cD k); rw [pop_DD, win_D] at h; simpa [mul_comm] using h
  · have h := Mn (cE1 k); rw [win_e1] at h; exact h
  · have h := Mn cE2; rw [win_e2] at h; exact h
  · have h := Mn (cD k); rw [win_D] at h; exact h

/-- **μ_T →p 1/k** for the lagged pair (p = 0, unrestricted constant). This discharges the
hypothesis `mu_lim` of `LaggedPairAsymptotics`, with m = 1/(k − p), p = 0. -/
theorem mu_lim_p0 (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k) :
    TendstoInMeasure P (fun n ω => (momP0 ε k n ω).mu) atTop (fun _ => 1 / (k : ℝ)) := by
  rw [tendstoInMeasure_const_iff]
  have h := tendstoInMeasure_comp (muStats ε k) (muLimits σ2 k) (muStats_tendsto H hk)
    muFun (muFun_continuousAt hk hs)
  rw [muFun_limit hk hs] at h
  refine tendstoInMeasure_congr (fun n ω => ?_) h
  rw [mu_eq_muFun]

/-- **The trend-direction cross-moments h = S₀,X are O_p(1)** (both components, demeaned).
These are the numerators of η and κ; they stay bounded although X_{t+k} itself grows like √T. -/
theorem h_bdd (H : IIDShocks P ε σ2 v4) (k : ℕ) :
    BddInProb P (fun n ω => dm (e1 ε k) (Xl ε k) n ω) ∧
      BddInProb P (fun n ω => dm (e2 ε) (Xl ε k) n ω) := by
  have hprod : ∀ a, BddInProb P (fun (n : ℕ) ω => avg (fun t ω => ε (t + a) ω) n ω *
      avg (Xl ε k) n ω) := by
    intro a
    have hm := bddInProb_mul (sqrt_avg_eps_bdd H a) (scaled_avg_walk_bdd H k)
    refine bddInProb_congr (fun n ω => ?_) hm
    rcases Nat.eq_zero_or_pos n with h0 | hpos
    · simp [h0, avg]
    have hsq : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hpos)).ne'
    simp only [avg, Xl]
    field_simp
  have hneg : ∀ {f : ℕ → Ω → ℝ}, BddInProb P f → BddInProb P (fun n ω => -f n ω) := by
    intro f hf δ hδ
    obtain ⟨M, hM⟩ := hf δ hδ
    exact ⟨M, hM.mono fun n hn => by simpa using hn⟩
  constructor
  · have := bddInProb_add (walk_cross_bdd H k k) (hneg (hprod k))
    refine bddInProb_congr (fun n ω => ?_) this
    simp [dm, avg, e1, Xl, sub_eq_add_neg]
  · have := bddInProb_add (walk_cross_bdd H 0 k) (hneg (hprod 0))
    refine bddInProb_congr (fun n ω => ?_) this
    simp [dm, avg, e2, Xl, sub_eq_add_neg]

/-- What is still assumed for the lagged pair once `mu_lim` is proved. -/
structure LaggedPairRest (P : Measure Ω) (mom : ℕ → Ω → Reduction.Moments)
    (T : ℕ → ℝ) (tauT : ℕ → Ω → ℝ) : Prop where
  regular : ∀ n ω, (mom n ω).Regular
  T_nonneg : ∀ n, 0 ≤ T n
  eta_lim : TendstoInMeasure P (fun n ω => (mom n ω).eta) atTop 0
  kappa_bdd : BddInProb P (fun n ω => T n * (mom n ω).kappa)
  kappa_df : TendstoInMeasure P (fun n ω => T n * (mom n ω).kappa - tauT n ω ^ 2) atTop 0

/-- **Main theorem, with μ_T →p 1/k now proved from the shocks** (p = 0, unrestricted constant).
The remaining assumptions are `LaggedPairRest` (regularity, η_T →p 0, T κ_T = O_p(1), and
T κ_T − τ_T² →p 0) and the Donsker hypothesis. -/
theorem lagged_pair_p0_limit {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'}
    [IsProbabilityMeasure Q] (H : IIDShocks P ε σ2 v4) (hs : 0 < σ2) {k : ℕ} (hk : 1 ≤ k)
    {tauT : ℕ → Ω → ℝ} {W : ℝ≥0 → Ω' → ℝ}
    (R : LaggedPairRest P (momP0 ε k) (fun n => (n : ℝ)) tauT) (hD : DonskerDF P Q tauT W)
    (hLR : ∀ n, AEMeasurable (lrLagged (momP0 ε k) (fun n => (n : ℝ)) n) P) :
    TendstoInDistribution (lrLagged (momP0 ε k) (fun n => (n : ℝ))) atTop (johansenLimit W)
        (fun _ => P) Q ∧
      (∀ ω, johansenLimit W ω = tauLimit W ω ^ 2) ∧
      (∀ᵐ ω ∂Q, 0 < Bfun W ω) := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  exact lagged_pair_r_le_one_limit
    ⟨R.regular, R.T_nonneg, by positivity, mu_lim_p0 H hs hk, R.eta_lim, R.kappa_bdd,
      R.kappa_df⟩ hD hLR

end Shocks
end LaggedJohansen
