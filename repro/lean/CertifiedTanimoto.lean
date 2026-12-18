/-!
# CertifiedTanimoto.lean — Pure-Core Lean 4 Formalization of Certified Exact Tanimoto Search

Self-contained Lean 4 core module (zero imports beyond `Init`, zero `sorry`,
zero `native_decide`, zero custom axioms) proving exactness of the shipped
certified Tanimoto similarity search engine (`tani.c` / `tani_x86.c`):

1. **Section 1 — Binary Fingerprints & Hamming Identity (`hamming_identity`, `and_le_min`, `max_le_union`)**:
   Exact popcount, intersection, union, and `|A ⊕ B| + 2|A ∩ B| = |A| + |B|` over `Fin n → Bool`.
2. **Section 2 — Exact Rational Tanimoto Order (`Score.ge_trans`, `Score.gt_of_gt_ge`, `Score.gt_of_ge_gt`)**:
   Normalization `0/0 ↦ 0/1` and exact cross-multiplication order matching `tani.c` (`norm`, `t_gt`, `better`).
3. **Section 3 — Swamidass–Baldi (2007) Popcount Bin Certificate (`swamidass_baldi_bound`, `swamidass_baldi_prune_sound`)**:
   `T(A, B) ≤ min(|A|, |B|) / max(|A|, |B|)` and strict best-first bin termination soundness.
4. **Section 4 — Exact Integer `imin_for` and `dmax` Threshold Certificate (`iminFor_iff`, `dmax_iff_of_pos`, `dmax_prune_sound`)**:
   Exact equivalence of `tani.c`'s `imin_for(ti, tu, S) = ⌈ti * S / (ti + tu)⌉` and
   `dmax = S - 2 * imin_for`, including conservative handling of the empty-empty case `S = 0`.
5. **Section 5 — Arbitrary-Partition Contiguous XOR-Fold Lower Bound, Multi-Plane Cascade & SIMD `u8` Safety**:
   - `foldPlane_xor`: XOR linearity for ANY partition `slot : Fin n → Fin F` (`mod`, `bal128`, `bal256`, `bal512`, `peel64`);
   - `xor_fold_hamming_lb`: `D_lo(A, B; slot) := popcount(F_slot(A) ⊕ F_slot(B)) ≤ |A ⊕ B|`;
   - `plane_prune_sound`, `cascade2_exact`, `threshold_cascade_exact`: zero false negatives and exact threshold-set recovery for any multi-plane cascade;
   - `u8_wrap_conservative`: `d % 256 ≤ min(dmax, 255)` whenever `d ≤ dmax`, proving NEON `tree16` 8-bit horizontal sums never drop a true survivor even on 256-bit (`w1 = 4`) planes.
6. **Section 6 — Progressive Top-K Threshold Update & Parallel OpenMP Disjoint-Merge Soundness**:
   - `safeThreshold_strict_prune`: any `k`-witnessed threshold `tau` strictly prunes only non-top-K items while preserving all exact ties at `tau` under deterministic `(T desc, id asc)` tie-breaking;
   - `gthr_raise_preserves_safe`: monotonic shared atomic `max(tau_local, tau_global)` preserves safety;
   - `parallel_slice_preserves_topk` & `parallel_merge_preserves_global_topk`: every global top-K element survives in its owning thread's local top-K slice and in the merged exact top-K over disjoint thread slices (`0 .. team - 1`).
-/

namespace CertifiedTanimoto

/-! ## Section 0: Elementary `Nat` Helpers -/

def natMin (a b : Nat) : Nat := if a ≤ b then a else b
def natMax (a b : Nat) : Nat := if a ≤ b then b else a

theorem natMin_le_left (a b : Nat) : natMin a b ≤ a := by
  unfold natMin; split <;> omega

theorem natMin_le_right (a b : Nat) : natMin a b ≤ b := by
  unfold natMin; split <;> omega

theorem le_natMin {c a b : Nat} (ha : c ≤ a) (hb : c ≤ b) : c ≤ natMin a b := by
  unfold natMin; split <;> omega

theorem left_le_natMax (a b : Nat) : a ≤ natMax a b := by
  unfold natMax; split <;> omega

theorem right_le_natMax (a b : Nat) : b ≤ natMax a b := by
  unfold natMax; split <;> omega

theorem natMax_le {a b c : Nat} (ha : a ≤ c) (hb : b ≤ c) : natMax a b ≤ c := by
  unfold natMax; split <;> omega

theorem nat_le_of_mul_le_mul_right {a b k : Nat} (hk : 0 < k) (h : a * k ≤ b * k) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hgt : b < a := by omega
    have hmul : b * k < a * k := Nat.mul_lt_mul_of_pos_right hgt hk
    omega

theorem nat_lt_of_mul_lt_mul_right {a b k : Nat} (_hk : 0 < k) (h : a * k < b * k) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hge : b ≤ a := by omega
    have hmul : b * k ≤ a * k := Nat.mul_le_mul_right k hge
    omega

/-- Finite sum of `Nat` over `Fin n`. -/
def finSumNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSumNat (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSumNat_congr {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i = g i) :
    finSumNat f = finSumNat g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumNat]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem finSumNat_le {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i ≤ g i) :
    finSumNat f ≤ finSumNat g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSumNat]
    exact Nat.add_le_add (ih (fun i => h i.castSucc)) (h ⟨n, Nat.lt_succ_self n⟩)

theorem finSumNat_add {n : Nat} (f g : Fin n → Nat) :
    finSumNat (fun i => f i + g i) = finSumNat f + finSumNat g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumNat]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSumNat_zero {n : Nat} : finSumNat (fun _ : Fin n => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumNat]
    rw [ih]

theorem finSumNat_indicator {F : Nat} (target : Fin F) :
    finSumNat (fun j : Fin F => if target = j then 1 else 0) = 1 := by
  induction F with
  | zero => exact Fin.elim0 target
  | succ F ih =>
    simp only [finSumNat]
    by_cases hlast : target.val = F
    · have hteq : target = ⟨F, Nat.lt_succ_self F⟩ := Fin.ext hlast
      have hpre : ∀ i : Fin F, (if target = i.castSucc then (1 : Nat) else 0) = 0 := by
        intro i
        have hne : target ≠ i.castSucc := by
          intro heq
          have hval : target.val = i.val := congrArg Fin.val heq
          have hilt : i.val < F := i.isLt
          omega
        simp only [hne, ite_false]
      rw [finSumNat_congr hpre, finSumNat_zero]; simp only [hteq, ite_true]
    · have hlt : target.val < F := by
        have ht : target.val < F + 1 := target.isLt
        omega
      let t' : Fin F := ⟨target.val, hlt⟩
      have hpre : ∀ i : Fin F,
          (if target = i.castSucc then (1 : Nat) else 0) = (if t' = i then 1 else 0) := by
        intro i
        by_cases hv : target.val = i.val
        · have h1 : target = i.castSucc := Fin.ext hv
          have h2 : t' = i := Fin.ext hv
          simp only [h1, h2, ite_true]
        · have h1 : target ≠ i.castSucc := fun heq => hv (congrArg Fin.val heq)
          have h2 : t' ≠ i := fun heq => hv (congrArg Fin.val heq)
          simp only [h1, h2, ite_false]
      have hneLast : target ≠ ⟨F, Nat.lt_succ_self F⟩ :=
        fun heq => hlast (congrArg Fin.val heq)
      rw [finSumNat_congr hpre, ih t']; simp only [hneLast, ite_false]

/-! ## Section 1: Binary Fingerprints (`Fin n → Bool`) & Exact Hamming Identity -/

/-- Popcount of a binary fingerprint `x : Fin n → Bool`. -/
def finCount {n : Nat} (x : Fin n → Bool) : Nat :=
  finSumNat (fun i => if x i then 1 else 0)

/-- Bitwise XOR of two binary fingerprints. -/
def finXor {n : Nat} (a b : Fin n → Bool) : Fin n → Bool :=
  fun i => xor (a i) (b i)

/-- Bitwise AND of two binary fingerprints. -/
def finAnd {n : Nat} (a b : Fin n → Bool) : Fin n → Bool :=
  fun i => a i && b i

/-- Union popcount `|A ∪ B| = |A| + |B| - |A ∩ B|`. -/
def unionCnt {n : Nat} (a b : Fin n → Bool) : Nat :=
  finCount a + finCount b - finCount (finAnd a b)

theorem finCount_congr {n : Nat} {a b : Fin n → Bool} (h : ∀ i, a i = b i) :
    finCount a = finCount b := by
  unfold finCount
  exact finSumNat_congr (fun i => by rw [h i])

theorem bit_hamming_step (x y : Bool) :
    (if xor x y then 1 else 0) + 2 * (if (x && y) then 1 else 0) =
    (if x then 1 else 0) + (if y then 1 else 0) := by
  cases x <;> cases y <;> rfl

/-- Fundamental binary identity: `|A ⊕ B| + 2 * |A ∩ B| = |A| + |B|`. -/
theorem hamming_identity {n : Nat} (a b : Fin n → Bool) :
    finCount (finXor a b) + 2 * finCount (finAnd a b) = finCount a + finCount b := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have hprev := ih (fun i => a i.castSucc) (fun i => b i.castSucc)
    have hbit := bit_hamming_step (a ⟨n, Nat.lt_succ_self n⟩) (b ⟨n, Nat.lt_succ_self n⟩)
    unfold finCount finXor finAnd at hprev ⊢
    dsimp only [finSumNat] at hprev ⊢
    omega

theorem bit_and_le_left (x y : Bool) :
    (if (x && y) then 1 else 0) ≤ (if x then 1 else 0) := by
  cases x <;> cases y <;> decide

theorem bit_and_le_right (x y : Bool) :
    (if (x && y) then 1 else 0) ≤ (if y then 1 else 0) := by
  cases x <;> cases y <;> decide

theorem and_le_left {n : Nat} (a b : Fin n → Bool) :
    finCount (finAnd a b) ≤ finCount a := by
  unfold finCount
  exact finSumNat_le (fun i => bit_and_le_left (a i) (b i))

theorem and_le_right {n : Nat} (a b : Fin n → Bool) :
    finCount (finAnd a b) ≤ finCount b := by
  unfold finCount
  exact finSumNat_le (fun i => bit_and_le_right (a i) (b i))

theorem and_le_min {n : Nat} (a b : Fin n → Bool) :
    finCount (finAnd a b) ≤ natMin (finCount a) (finCount b) :=
  le_natMin (and_le_left a b) (and_le_right a b)

theorem max_le_union {n : Nat} (a b : Fin n → Bool) :
    natMax (finCount a) (finCount b) ≤ unionCnt a b := by
  unfold unionCnt
  have h1 := and_le_left a b
  have h2 := and_le_right a b
  apply natMax_le <;> omega

theorem and_le_union {n : Nat} (a b : Fin n → Bool) :
    finCount (finAnd a b) ≤ unionCnt a b := by
  unfold unionCnt
  have h1 := and_le_left a b
  have h2 := and_le_right a b
  omega

theorem union_eq_zero_iff {n : Nat} (a b : Fin n → Bool) :
    unionCnt a b = 0 ↔ finCount a + finCount b = 0 := by
  unfold unionCnt
  have h1 := and_le_left a b
  have h2 := and_le_right a b
  constructor <;> intro h <;> omega

/-! ## Section 2: Exact Rational Tanimoto Ordering (`tani.c` `norm`, `t_gt`, `better`) -/

/-- Exact rational score `I / U` with `0/0` normalized to `0/1`, matching `tani.c`. -/
structure Score where
  I : Nat
  U : Nat
  deriving DecidableEq

def Score.normI (s : Score) : Nat := if s.U = 0 then 0 else s.I
def Score.normU (s : Score) : Nat := if s.U = 0 then 1 else s.U

theorem Score.normU_pos (s : Score) : 0 < s.normU := by
  unfold Score.normU; split <;> omega

def Score.ge (a b : Score) : Prop := b.normI * a.normU ≤ a.normI * b.normU
def Score.gt (a b : Score) : Prop := b.normI * a.normU < a.normI * b.normU
def Score.lt (a b : Score) : Prop := Score.gt b a
def Score.eqv (a b : Score) : Prop := a.normI * b.normU = b.normI * a.normU

def scoreGeBool (a b : Score) : Bool := decide (b.normI * a.normU ≤ a.normI * b.normU)
def scoreGtBool (a b : Score) : Bool := decide (b.normI * a.normU < a.normI * b.normU)

theorem scoreGeBool_eq_true (a b : Score) : scoreGeBool a b = true ↔ Score.ge a b := by
  unfold scoreGeBool Score.ge
  exact decide_eq_true_iff

theorem scoreGtBool_eq_true (a b : Score) : scoreGtBool a b = true ↔ Score.gt a b := by
  unfold scoreGtBool Score.gt
  exact decide_eq_true_iff

theorem Score.ge_refl (a : Score) : Score.ge a a := Nat.le_refl _

theorem Score.ge_trans {a b c : Score} (hab : Score.ge a b) (hbc : Score.ge b c) :
    Score.ge a c := by
  unfold Score.ge at *
  have hbU : 0 < b.normU := b.normU_pos
  have h1 : b.normI * a.normU * c.normU ≤ a.normI * b.normU * c.normU :=
    Nat.mul_le_mul_right c.normU hab
  have h2 : c.normI * b.normU * a.normU ≤ b.normI * c.normU * a.normU :=
    Nat.mul_le_mul_right a.normU hbc
  have hmid : b.normI * c.normU * a.normU = b.normI * a.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU a.normU, ← Nat.mul_assoc]
  have hleft : c.normI * a.normU * b.normU = c.normI * b.normU * a.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm a.normU b.normU, ← Nat.mul_assoc]
  have hright : a.normI * c.normU * b.normU = a.normI * b.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU b.normU, ← Nat.mul_assoc]
  have hcomb : c.normI * a.normU * b.normU ≤ a.normI * c.normU * b.normU := by
    rw [hleft, hright]
    exact Nat.le_trans h2 (hmid ▸ h1)
  exact nat_le_of_mul_le_mul_right hbU hcomb

theorem Score.gt_of_ge_gt {a b c : Score} (hab : Score.ge a b) (hbc : Score.gt b c) :
    Score.gt a c := by
  unfold Score.ge Score.gt at *
  have haU : 0 < a.normU := a.normU_pos
  have hbU : 0 < b.normU := b.normU_pos
  have h1 : b.normI * a.normU * c.normU ≤ a.normI * b.normU * c.normU :=
    Nat.mul_le_mul_right c.normU hab
  have h2 : c.normI * b.normU * a.normU < b.normI * c.normU * a.normU :=
    Nat.mul_lt_mul_of_pos_right hbc haU
  have hmid : b.normI * c.normU * a.normU = b.normI * a.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU a.normU, ← Nat.mul_assoc]
  have hleft : c.normI * a.normU * b.normU = c.normI * b.normU * a.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm a.normU b.normU, ← Nat.mul_assoc]
  have hright : a.normI * c.normU * b.normU = a.normI * b.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU b.normU, ← Nat.mul_assoc]
  have hcomb : c.normI * a.normU * b.normU < a.normI * c.normU * b.normU := by
    rw [hleft, hright]
    exact Nat.lt_of_lt_of_le h2 (hmid ▸ h1)
  exact nat_lt_of_mul_lt_mul_right hbU hcomb

theorem Score.gt_of_gt_ge {a b c : Score} (hab : Score.gt a b) (hbc : Score.ge b c) :
    Score.gt a c := by
  unfold Score.ge Score.gt at *
  have hbU : 0 < b.normU := b.normU_pos
  have hcU : 0 < c.normU := c.normU_pos
  have h1 : b.normI * a.normU * c.normU < a.normI * b.normU * c.normU :=
    Nat.mul_lt_mul_of_pos_right hab hcU
  have h2 : c.normI * b.normU * a.normU ≤ b.normI * c.normU * a.normU :=
    Nat.mul_le_mul_right a.normU hbc
  have hmid : b.normI * c.normU * a.normU = b.normI * a.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU a.normU, ← Nat.mul_assoc]
  have hleft : c.normI * a.normU * b.normU = c.normI * b.normU * a.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm a.normU b.normU, ← Nat.mul_assoc]
  have hright : a.normI * c.normU * b.normU = a.normI * b.normU * c.normU := by
    rw [Nat.mul_assoc, Nat.mul_comm c.normU b.normU, ← Nat.mul_assoc]
  have hcomb : c.normI * a.normU * b.normU < a.normI * c.normU * b.normU := by
    rw [hleft, hright]
    exact Nat.lt_of_le_of_lt h2 (hmid ▸ h1)
  exact nat_lt_of_mul_lt_mul_right hbU hcomb

def tanimotoScore {n : Nat} (a b : Fin n → Bool) : Score :=
  ⟨finCount (finAnd a b), unionCnt a b⟩

/-! ## Section 3: Swamidass–Baldi (2007) Popcount Bin Upper Bound -/

/-- Popcount bin upper bound `min(|A|,|B|) / max(|A|,|B|)`. -/
def binBound (a b : Nat) : Score := ⟨natMin a b, natMax a b⟩

/-- **Theorem 1 (Swamidass–Baldi 2007):** For all binary fingerprints `A, B`,
    `T(A, B) ≤ min(|A|, |B|) / max(|A|, |B|)`. -/
theorem swamidass_baldi_bound {n : Nat} (a b : Fin n → Bool) :
    Score.ge (binBound (finCount a) (finCount b)) (tanimotoScore a b) := by
  unfold Score.ge binBound tanimotoScore Score.normI Score.normU
  dsimp only
  by_cases hu : unionCnt a b = 0
  · simp only [hu, ite_true, Nat.zero_mul]
    exact Nat.zero_le _
  · have hmax_pos : natMax (finCount a) (finCount b) ≠ 0 := by
      intro hm0
      have ha0 : finCount a = 0 := by
        have := left_le_natMax (finCount a) (finCount b); omega
      have hb0 : finCount b = 0 := by
        have := right_le_natMax (finCount a) (finCount b); omega
      have hsum : finCount a + finCount b = 0 := by omega
      exact hu ((union_eq_zero_iff a b).mpr hsum)
    simp only [hu, hmax_pos, ite_false]
    exact Nat.mul_le_mul (and_le_min a b) (max_le_union a b)

/-- **Corollary 1a (Best-First Bin Termination):** If the bin upper bound is strictly
    below threshold `tau`, then every fingerprint in that bin is strictly below `tau`. -/
theorem swamidass_baldi_prune_sound {n : Nat} (a b : Fin n → Bool) (tau : Score)
    (hlt : Score.lt (binBound (finCount a) (finCount b)) tau) :
    Score.lt (tanimotoScore a b) tau :=
  Score.gt_of_gt_ge hlt (swamidass_baldi_bound a b)

/-! ## Section 4: Exact Integer `imin_for` and `dmax` Threshold Certificate -/

/-- Exact integer ceiling `⌈ti * S / (ti + tu)⌉`, matching `imin_for` in `tani.c`. -/
def iminFor (ti tu S : Nat) : Nat :=
  if ti = 0 then 0 else (ti * S + (ti + tu) - 1) / (ti + tu)

theorem ceil_div_iff {I N d : Nat} (hd : 0 < d) :
    N ≤ I * d ↔ (N + d - 1) / d ≤ I := by
  have hdm : d * ((N + d - 1) / d) + (N + d - 1) % d = N + d - 1 :=
    Nat.div_add_mod (N + d - 1) d
  have hmod : (N + d - 1) % d < d := Nat.mod_lt (N + d - 1) hd
  constructor
  · intro hle
    by_cases hq : (N + d - 1) / d ≤ I
    · exact hq
    · have hlt : I + 1 ≤ (N + d - 1) / d := by omega
      have hmul : d * (I + 1) ≤ d * ((N + d - 1) / d) := Nat.mul_le_mul_left d hlt
      have hcomm : d * (I + 1) = I * d + d := by
        rw [Nat.mul_add, Nat.mul_comm d I, Nat.mul_one]
      omega
  · intro hq
    have hmul : d * ((N + d - 1) / d) ≤ d * I := Nat.mul_le_mul_left d hq
    have hcomm : d * I = I * d := Nat.mul_comm d I
    omega

/-- **Theorem 2 (`imin_for` Exactness):** For `tu > 0` and `I ≤ S`,
    `I / (S - I) ≥ ti / tu` (cross-multiplied) iff `I ≥ iminFor ti tu S`. -/
theorem iminFor_iff {ti tu S I : Nat} (htu : 0 < tu) (hIS : I ≤ S) :
    ti * (S - I) ≤ I * tu ↔ iminFor ti tu S ≤ I := by
  unfold iminFor
  by_cases hti : ti = 0
  · subst hti; simp
  · simp only [hti, ite_false]
    have hden : 0 < ti + tu := by omega
    have hmul_sub : ti * (S - I) + ti * I = ti * S := by
      rw [← Nat.mul_add, Nat.sub_add_cancel hIS]
    have hmul_add : I * (ti + tu) = ti * I + I * tu := by
      rw [Nat.mul_add, Nat.mul_comm I ti]
    constructor
    · intro hle
      have hN : ti * S ≤ I * (ti + tu) := by omega
      exact (ceil_div_iff hden).mp hN
    · intro hq
      have hN : ti * S ≤ I * (ti + tu) := (ceil_div_iff hden).mpr hq
      omega

/-- **Theorem 3 (`dmax` Exact Equivalence for Non-Empty Pairs):**
    When `S = |A| + |B| > 0` and `tu > 0`, `T(A, B) ≥ ti / tu` iff
    `2 * iminFor ti tu S ≤ S` and `|A ⊕ B| ≤ S - 2 * iminFor ti tu S`. -/
theorem dmax_iff_of_pos {n : Nat} (a b : Fin n → Bool) {ti tu : Nat}
    (htu : 0 < tu) (hpos : 0 < finCount a + finCount b) :
    Score.ge (tanimotoScore a b) ⟨ti, tu⟩ ↔
      (2 * iminFor ti tu (finCount a + finCount b) ≤ finCount a + finCount b ∧
       finCount (finXor a b) ≤ finCount a + finCount b - 2 * iminFor ti tu (finCount a + finCount b)) := by
  have hu_ne : unionCnt a b ≠ 0 := by
    intro hz; have := (union_eq_zero_iff a b).mp hz; omega
  have htu_ne : tu ≠ 0 := by omega
  have hham := hamming_identity a b
  have hIS : finCount (finAnd a b) ≤ finCount a + finCount b := by
    have := and_le_left a b; omega
  have hge_iff : Score.ge (tanimotoScore a b) ⟨ti, tu⟩ ↔
      ti * (finCount a + finCount b - finCount (finAnd a b)) ≤ finCount (finAnd a b) * tu := by
    unfold Score.ge tanimotoScore Score.normI Score.normU
    dsimp only
    simp only [htu_ne, hu_ne, ite_false]
    unfold unionCnt
    exact Iff.rfl
  rw [hge_iff, iminFor_iff htu hIS]
  constructor
  · intro himin
    constructor <;> omega
  · intro ⟨_, hd⟩
    omega

/-- **Theorem 3b (Unconditional `dmax` Soundness, Including Empty-Empty `S = 0`):**
    For ALL fingerprints `a, b` (even `|A| = |B| = 0`), any true match `T(A, B) ≥ ti / tu`
    satisfies `2 * iminFor ti tu S ≤ S` and `|A ⊕ B| ≤ S - 2 * iminFor ti tu S`. -/
theorem dmax_prune_sound {n : Nat} (a b : Fin n → Bool) {ti tu : Nat} (htu : 0 < tu)
    (hge : Score.ge (tanimotoScore a b) ⟨ti, tu⟩) :
    2 * iminFor ti tu (finCount a + finCount b) ≤ finCount a + finCount b ∧
    finCount (finXor a b) ≤ finCount a + finCount b - 2 * iminFor ti tu (finCount a + finCount b) := by
  by_cases hpos : 0 < finCount a + finCount b
  · exact (dmax_iff_of_pos a b htu hpos).mp hge
  · have hS0 : finCount a + finCount b = 0 := by omega
    have hham := hamming_identity a b
    have hD0 : finCount (finXor a b) = 0 := by omega
    have hu0 : unionCnt a b = 0 := (union_eq_zero_iff a b).mpr hS0
    have hti0 : ti = 0 := by
      unfold Score.ge tanimotoScore Score.normI Score.normU at hge
      dsimp only at hge
      have htu_ne : tu ≠ 0 := by omega
      simp only [htu_ne, hu0, ite_false, ite_true] at hge
      omega
    subst hti0
    simp [iminFor, hS0, hD0]

/-! ## Section 5: Arbitrary-Partition Contiguous XOR-Fold Bound, Cascade & SIMD `u8` Safety -/

/-- XOR parity of bits of `x` assigned to slot `j` by partition `s : Fin m → Fin F`. -/
def foldSlotAux {F : Nat} : {m : Nat} → (Fin m → Bool) → (Fin m → Fin F) → Fin F → Bool
  | 0, _, _, _ => false
  | m + 1, x, s, j =>
      xor (foldSlotAux (fun i : Fin m => x i.castSucc) (fun i : Fin m => s i.castSucc) j)
          (if s ⟨m, Nat.lt_succ_self m⟩ = j then x ⟨m, Nat.lt_succ_self m⟩ else false)

/-- Contiguous XOR-folded plane `F_s(x) : Fin F → Bool` for ANY partition `s : Fin n → Fin F`.
    Covers `mod512`, `bal128`, `bal256`, `bal512`, and `peel64` uniformly. -/
def foldPlane {n F : Nat} (s : Fin n → Fin F) (x : Fin n → Bool) : Fin F → Bool :=
  fun j => foldSlotAux x s j

/-- Number of set bits of `x` mapped to slot `j` by partition `s`. -/
def fiberCount {F : Nat} : {m : Nat} → (Fin m → Bool) → (Fin m → Fin F) → Fin F → Nat
  | 0, _, _, _ => 0
  | m + 1, x, s, j =>
      fiberCount (fun i : Fin m => x i.castSucc) (fun i : Fin m => s i.castSucc) j +
      (if s ⟨m, Nat.lt_succ_self m⟩ = j then (if x ⟨m, Nat.lt_succ_self m⟩ then 1 else 0) else 0)

theorem xor_step_eq (pa pb x y : Bool) :
    xor (xor pa pb) (xor x y) = xor (xor pa x) (xor pb y) := by
  cases pa <;> cases pb <;> cases x <;> cases y <;> rfl

theorem xor_step_ne (pa pb : Bool) :
    xor (xor pa pb) false = xor (xor pa false) (xor pb false) := by
  cases pa <;> cases pb <;> rfl

/-- Linearity of arbitrary-partition XOR folding: `F_s(A ⊕ B) = F_s(A) ⊕ F_s(B)`. -/
theorem foldPlane_xor {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool) (j : Fin F) :
    foldPlane s (finXor a b) j = xor (foldPlane s a j) (foldPlane s b j) := by
  unfold foldPlane
  induction n with
  | zero => rfl
  | succ n ih =>
    have hprev := ih (fun i => s i.castSucc) (fun i => a i.castSucc) (fun i => b i.castSucc)
    dsimp only [foldSlotAux]
    have hfn : (fun i : Fin n => finXor a b i.castSucc) = finXor (fun i => a i.castSucc) (fun i => b i.castSucc) := rfl
    rw [hfn, hprev]
    by_cases heq : s ⟨n, Nat.lt_succ_self n⟩ = j
    · simp only [heq, ite_true]
      exact xor_step_eq _ _ _ _
    · simp only [heq, ite_false]
      exact xor_step_ne _ _

theorem fold_step_eq_le (p x : Bool) (c : Nat) (hp : (if p then 1 else 0) ≤ c) :
    (if xor p x then 1 else 0) ≤ c + (if x then 1 else 0) := by
  cases p <;> cases x <;> simp at hp ⊢ <;> omega

theorem fold_step_ne_le (p : Bool) (c : Nat) (hp : (if p then 1 else 0) ≤ c) :
    (if xor p false then 1 else 0) ≤ c + 0 := by
  cases p <;> simp at hp ⊢ <;> omega

/-- If the XOR parity in slot `j` is `1`, at least one bit in slot `j` is `1`. -/
theorem foldSlot_le_fiberCount {n F : Nat} (x : Fin n → Bool) (s : Fin n → Fin F) (j : Fin F) :
    (if foldSlotAux x s j then 1 else 0) ≤ fiberCount x s j := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    have hprev := ih (fun i => x i.castSucc) (fun i => s i.castSucc)
    by_cases heq : s ⟨n, Nat.lt_succ_self n⟩ = j
    · simp only [foldSlotAux, fiberCount, heq, ite_true]
      exact fold_step_eq_le _ _ _ hprev
    · simp only [foldSlotAux, fiberCount, heq, ite_false]
      exact fold_step_ne_le _ _ hprev

/-- Summing fiber counts over all slots `j : Fin F` equals total popcount `|x|`. -/
theorem sum_fiberCount_eq_finCount {n F : Nat} (x : Fin n → Bool) (s : Fin n → Fin F) :
    finSumNat (fun j : Fin F => fiberCount x s j) = finCount x := by
  induction n with
  | zero =>
    unfold finCount
    simp only [fiberCount, finSumNat]
    exact finSumNat_zero
  | succ n ih =>
    simp only [fiberCount]
    rw [finSumNat_add]
    rw [ih (fun i => x i.castSucc) (fun i => s i.castSucc)]
    unfold finCount
    simp only [finSumNat]
    by_cases hx : x ⟨n, Nat.lt_succ_self n⟩ = true
    · have hi : ∀ j : Fin F,
          (if s ⟨n, Nat.lt_succ_self n⟩ = j then (if x ⟨n, Nat.lt_succ_self n⟩ then (1 : Nat) else 0) else 0) =
          (if s ⟨n, Nat.lt_succ_self n⟩ = j then 1 else 0) := by
        intro j; simp [hx]
      rw [finSumNat_congr hi, finSumNat_indicator (s ⟨n, Nat.lt_succ_self n⟩)]
      simp [hx]
    · have hxf : x ⟨n, Nat.lt_succ_self n⟩ = false := by
        cases h : x ⟨n, Nat.lt_succ_self n⟩ with
        | false => rfl
        | true => exact absurd h hx
      have hz : ∀ j : Fin F,
          (if s ⟨n, Nat.lt_succ_self n⟩ = j then (if x ⟨n, Nat.lt_succ_self n⟩ then (1 : Nat) else 0) else 0) = 0 := by
        intro j; simp [hxf]
      rw [finSumNat_congr hz, finSumNat_zero]
      simp [hxf]

/-- **Theorem 4 (Arbitrary-Partition XOR-Fold Hamming Lower Bound):**
    For EVERY dimension `n`, plane width `F`, partition `s : Fin n → Fin F`, and
    fingerprints `a, b`, `popcount(F_s(a) ⊕ F_s(b)) ≤ |a ⊕ b|`. -/
theorem xor_fold_hamming_lb {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool) :
    finCount (finXor (foldPlane s a) (foldPlane s b)) ≤ finCount (finXor a b) := by
  have heq : finCount (finXor (foldPlane s a) (foldPlane s b)) =
      finCount (foldPlane s (finXor a b)) :=
    finCount_congr (fun j => (foldPlane_xor s a b j).symm)
  rw [heq]
  have hle : finCount (foldPlane s (finXor a b)) ≤
      finSumNat (fun j : Fin F => fiberCount (finXor a b) s j) := by
    unfold finCount foldPlane
    exact finSumNat_le (fun j => foldSlot_le_fiberCount (finXor a b) s j)
  exact Nat.le_trans hle (Nat.le_of_eq (sum_fiberCount_eq_finCount (finXor a b) s))

/-- Stage pass predicate for a single XOR-folded plane `s : Fin n → Fin F`. -/
def planePass {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool) (ti tu : Nat) : Bool :=
  let S := finCount a + finCount b
  let im := iminFor ti tu S
  decide (2 * im ≤ S ∧ finCount (finXor (foldPlane s a) (foldPlane s b)) ≤ S - 2 * im)

/-- **Corollary 4a (Single-Plane Pruning Soundness):**
    Every true match `T(A, B) ≥ ti / tu` passes `planePass` for any partition `s`. -/
theorem plane_prune_sound {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool)
    {ti tu : Nat} (htu : 0 < tu) (hge : Score.ge (tanimotoScore a b) ⟨ti, tu⟩) :
    planePass s a b ti tu = true := by
  unfold planePass
  rw [decide_eq_true_iff]
  have ⟨h1, h2⟩ := dmax_prune_sound a b htu hge
  exact ⟨h1, Nat.le_trans (xor_fold_hamming_lb s a b) h2⟩

/-- Two-stage multi-plane cascade pass predicate (`p1` e.g. 16B `bal128` or 32B `bal256`,
    then `p2` e.g. 64B `bal512`), followed by exact Tanimoto check. -/
def cascade2Accept {n F1 F2 : Nat} (s1 : Fin n → Fin F1) (s2 : Fin n → Fin F2)
    (a b : Fin n → Bool) (ti tu : Nat) : Bool :=
  planePass s1 a b ti tu && planePass s2 a b ti tu && scoreGeBool (tanimotoScore a b) ⟨ti, tu⟩

/-- **Theorem 5 (Two-Stage Multi-Plane Cascade Exactness):**
    For ANY two partitions `s1, s2` and `tu > 0`, `cascade2Accept` agrees identically
    with the exact Tanimoto threshold predicate on every fingerprint pair. -/
theorem cascade2_exact {n F1 F2 : Nat} (s1 : Fin n → Fin F1) (s2 : Fin n → Fin F2)
    (a b : Fin n → Bool) {ti tu : Nat} (htu : 0 < tu) :
    cascade2Accept s1 s2 a b ti tu = scoreGeBool (tanimotoScore a b) ⟨ti, tu⟩ := by
  unfold cascade2Accept
  cases hex : scoreGeBool (tanimotoScore a b) ⟨ti, tu⟩ with
  | false => simp
  | true =>
    have hge : Score.ge (tanimotoScore a b) ⟨ti, tu⟩ := (scoreGeBool_eq_true _ _).mp hex
    have hp1 := plane_prune_sound s1 a b htu hge
    have hp2 := plane_prune_sound s2 a b htu hge
    simp [hp1, hp2]

/-- **Corollary 5a (Exact Threshold-Search Set Recovery):**
    Filtering any finite database through the two-stage cascade produces the exact
    same hit list as brute-force exact Tanimoto threshold search. -/
theorem threshold_cascade_exact {n F1 F2 : Nat} (s1 : Fin n → Fin F1) (s2 : Fin n → Fin F2)
    (q : Fin n → Bool) {ti tu : Nat} (htu : 0 < tu)
    (db : List (Nat × (Fin n → Bool))) :
    db.filter (fun p => cascade2Accept s1 s2 q p.2 ti tu) =
    db.filter (fun p => scoreGeBool (tanimotoScore q p.2) ⟨ti, tu⟩) := by
  induction db with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.filter]
    rw [cascade2_exact s1 s2 q hd.2 htu, ih]

/-- **Theorem 6 (SIMD `uint8` Horizontal Reduction Wraparound Conservativeness):**
    In `tani.c`'s NEON `tree16` (`vcleq_u8(t, min(dmax, 255))`), 8-bit modular wraparound
    (`d % 256`) only lowers `d` and therefore NEVER rejects a true survivor (`d ≤ dmax`),
    even for 32-byte (256-bit) stage-1 planes where `d = 256` wraps to `0`. -/
theorem u8_wrap_conservative (d dmax : Nat) (hle : d ≤ dmax) :
    d % 256 ≤ natMin dmax 255 := by
  have h1 : d % 256 ≤ d := Nat.mod_le d 256
  have h2 : d % 256 < 256 := Nat.mod_lt d (by decide)
  exact le_natMin (Nat.le_trans h1 hle) (Nat.le_of_lt_succ h2)

/-! ## Section 6: Progressive Top-K Threshold Update & Parallel OpenMP Merge Soundness -/

/-- Exact search hit with deterministic tie-breaking key `id`. -/
structure Hit where
  id : Nat
  sc : Score
  deriving DecidableEq

/-- Exact total order matching `better()` in `tani.c`: higher `T` first, ties by ascending `id`. -/
def Hit.better (a b : Hit) : Prop :=
  Score.gt a.sc b.sc ∨ (Score.eqv a.sc b.sc ∧ a.id < b.id)

def hitBetterBool (a b : Hit) : Bool :=
  decide (b.sc.normI * a.sc.normU < a.sc.normI * b.sc.normU ∨
          (a.sc.normI * b.sc.normU = b.sc.normI * a.sc.normU ∧ a.id < b.id))

theorem hitBetterBool_eq_true (a b : Hit) : hitBetterBool a b = true ↔ Hit.better a b := by
  unfold hitBetterBool Hit.better Score.gt Score.eqv
  exact decide_eq_true_iff

/-- Number of items in `db` strictly better than `x` under `(T desc, id asc)`. -/
def strictlyBetterCount (db : List Hit) (x : Hit) : Nat :=
  (db.filter (fun y => hitBetterBool y x)).length

/-- Exact top-K membership specification: `x ∈ db` with fewer than `k` strictly better items. -/
def InExactTopK (db : List Hit) (k : Nat) (x : Hit) : Prop :=
  x ∈ db ∧ strictlyBetterCount db x < k

/-- A pruning threshold `tau` is `k`-safe (witnessed) on `db` if at least `k` rows in `db`
    achieve score `≥ tau`. This holds whenever any thread holds a full size-`k` top-K heap
    whose root has score `tau`. -/
def SafeThreshold (db : List Hit) (k : Nat) (tau : Score) : Prop :=
  k ≤ (db.filter (fun y => scoreGeBool y.sc tau)).length

theorem filter_length_le_of_imp {α : Type} (l : List α) (p q : α → Bool)
    (h : ∀ x, p x = true → q x = true) :
    (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons a tl ih =>
    cases hp : p a <;> cases hq : q a
    · simp [List.filter, hp, hq]; exact ih
    · simp [List.filter, hp, hq]; omega
    · exfalso; have := h a hp; rw [hq] at this; exact Bool.noConfusion this
    · simp [List.filter, hp, hq]; omega

theorem filter_length_append {α : Type} (l1 l2 : List α) (p : α → Bool) :
    ((l1 ++ l2).filter p).length = (l1.filter p).length + (l2.filter p).length := by
  induction l1 with
  | nil => simp
  | cons a tl ih =>
    simp only [List.cons_append, List.filter]
    cases p a
    · dsimp only; exact ih
    · dsimp only [List.length]; rw [ih]; omega

/-- **Theorem 7 (Progressive Top-K Strict Pruning Soundness, Tie-Preserving):**
    If `tau` is a `k`-safe threshold on `db`, then NO element strictly below `tau`
    (`x.sc < tau`) can belong to the exact top-K of `db` (while all ties `x.sc = tau`
    are preserved because pruning is strict). -/
theorem safeThreshold_strict_prune (db : List Hit) (k : Nat) (tau : Score) (x : Hit)
    (hsafe : SafeThreshold db k tau) (hlt : Score.lt x.sc tau) :
    ¬ InExactTopK db k x := by
  intro ⟨_, hrank⟩
  have himp : ∀ y : Hit, scoreGeBool y.sc tau = true → hitBetterBool y x = true := by
    intro y hy
    have hyge : Score.ge y.sc tau := (scoreGeBool_eq_true _ _).mp hy
    have hygt : Score.gt y.sc x.sc := Score.gt_of_ge_gt hyge hlt
    exact (hitBetterBool_eq_true y x).mpr (Or.inl hygt)
  have hle : (db.filter (fun y => scoreGeBool y.sc tau)).length ≤ strictlyBetterCount db x :=
    filter_length_le_of_imp db _ _ himp
  unfold SafeThreshold at hsafe
  omega

/-- Monotonic threshold raise matching `gthr_raise` / `thr_sync` in `tani.c`. -/
def maxScore (a b : Score) : Score :=
  if scoreGtBool a b then a else b

/-- **Theorem 8 (Shared Atomic `gthr_raise` / `thr_sync` Safety Invariance):**
    Taking the maximum of two `k`-safe thresholds (e.g., local k-th heap root and
    shared atomic global threshold) preserves `SafeThreshold`. -/
theorem gthr_raise_preserves_safe (db : List Hit) (k : Nat) (t1 t2 : Score)
    (h1 : SafeThreshold db k t1) (h2 : SafeThreshold db k t2) :
    SafeThreshold db k (maxScore t1 t2) := by
  unfold maxScore
  split
  · exact h1
  · exact h2

/-- A subset/sublist of `db` (modeled as a filtered or retained witness list) witnessing `k`
    entries with score `≥ tau` establishes `SafeThreshold db k tau`. -/
theorem filter_filter_length_le {α : Type} (l : List α) (p q : α → Bool) :
    ((l.filter p).filter q).length ≤ (l.filter q).length := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons a tl ih =>
    dsimp only [List.filter]
    cases p a
    · dsimp only
      cases q a
      · dsimp only; exact ih
      · dsimp only [List.length]; exact Nat.le_succ_of_le ih
    · dsimp only [List.filter]
      cases q a
      · dsimp only; exact ih
      · dsimp only [List.length]; exact Nat.succ_le_succ ih

theorem sublist_heap_witnesses_safe (db : List Hit) (k : Nat) (tau : Score)
    (keep : Hit → Bool)
    (hheap : k ≤ ((db.filter keep).filter (fun y => scoreGeBool y.sc tau)).length) :
    SafeThreshold db k tau :=
  Nat.le_trans hheap (filter_filter_length_le db keep (fun y => scoreGeBool y.sc tau))

/-- **Theorem 9 (Parallel Thread-Slice Exact Top-K Preservation):**
    When `db = pre ++ slice ++ post` is partitioned across OpenMP threads `0 .. team - 1`,
    every global top-K item `x` lying in `slice` is ALSO in the local exact top-K of `slice`
    (so no thread-local size-`k` heap can ever evict a global top-K item). -/
theorem parallel_slice_preserves_topk (pre slice post : List Hit) (k : Nat) (x : Hit)
    (hin : x ∈ slice) (htop : InExactTopK (pre ++ slice ++ post) k x) :
    InExactTopK slice k x := by
  refine ⟨hin, ?_⟩
  have hrank : strictlyBetterCount (pre ++ slice ++ post) x < k := htop.2
  unfold strictlyBetterCount at hrank ⊢
  rw [filter_length_append, filter_length_append] at hrank
  omega

/-- Concatenation of disjoint OpenMP thread slices `0 .. team - 1`. -/
def concatSlices : List (List Hit) → List Hit
  | [] => []
  | s :: rest => s ++ concatSlices rest

/-- **Theorem 10 (Parallel Disjoint-Partition OpenMP Merge Exactness):**
    Let `slices : List (List Hit)` be the disjoint thread slices (`0 .. team - 1`) with
    `db = concatSlices slices`. Every global exact top-K item of `db` belongs to the
    local exact top-K of its owning slice `s ∈ slices`, so merging the `team` thread-local
    heaps (`tk_search` / `tk_search2` with the fixed `for i < team` merge) preserves the
    exact global top-K. -/
theorem parallel_merge_preserves_global_topk :
    ∀ (slices : List (List Hit)) (k : Nat) (x : Hit),
      InExactTopK (concatSlices slices) k x →
      ∃ s ∈ slices, InExactTopK s k x := by
  intro slices
  induction slices with
  | nil =>
    intro k x ⟨hmem, _⟩
    simp [concatSlices] at hmem
  | cons s rest ih =>
    intro k x htop
    have hmem : x ∈ s ++ concatSlices rest := htop.1
    rw [List.mem_append] at hmem
    cases hmem with
    | inl hs =>
      refine ⟨s, List.Mem.head rest, ?_⟩
      have h1 : InExactTopK ([] ++ s ++ concatSlices rest) k x := by
        simpa [concatSlices] using htop
      exact parallel_slice_preserves_topk [] s (concatSlices rest) k x hs h1
    | inr hrest =>
      have htop_rest : InExactTopK (concatSlices rest) k x := by
        refine ⟨hrest, ?_⟩
        have hrank : strictlyBetterCount (s ++ concatSlices rest) x < k := htop.2
        unfold strictlyBetterCount at hrank ⊢
        rw [filter_length_append] at hrank
        omega
      have ⟨s', hs'mem, hs'top⟩ := ih k x htop_rest
      exact ⟨s', List.Mem.tail s hs'mem, hs'top⟩

/-- **Theorem 11 (End-to-End Progressive Multi-Plane Cascade Top-K Soundness):**
    If a thread scans its slice using any two-plane cascade `(s1, s2)` against a
    `k`-safe threshold `tau = ⟨ti, tu⟩` (`tu > 0`), every global exact top-K item `x`
    passes BOTH XOR-fold planes and is NEVER pruned by Stage 1 or Stage 2. -/
theorem end_to_end_cascade_topk_sound {n F1 F2 : Nat}
    (s1 : Fin n → Fin F1) (s2 : Fin n → Fin F2)
    (q : Fin n → Bool) (db : List Hit) (k : Nat)
    {ti tu : Nat} (htu : 0 < tu)
    (hsafe : SafeThreshold db k ⟨ti, tu⟩)
    (x : Hit) (fp : Fin n → Bool) (hsc : x.sc = tanimotoScore q fp)
    (htop : InExactTopK db k x) :
    planePass s1 q fp ti tu = true ∧ planePass s2 q fp ti tu = true := by
  have hge : Score.ge (tanimotoScore q fp) ⟨ti, tu⟩ := by
    by_cases h : Score.ge (tanimotoScore q fp) ⟨ti, tu⟩
    · exact h
    · exfalso
      have hlt : Score.lt x.sc ⟨ti, tu⟩ := by
        rw [hsc]
        unfold Score.lt Score.gt
        unfold Score.ge at h
        omega
      exact safeThreshold_strict_prune db k ⟨ti, tu⟩ x hsafe hlt htop
  exact ⟨plane_prune_sound s1 q fp htu hge, plane_prune_sound s2 q fp htu hge⟩

end CertifiedTanimoto

#print axioms CertifiedTanimoto.hamming_identity
#print axioms CertifiedTanimoto.swamidass_baldi_bound
#print axioms CertifiedTanimoto.swamidass_baldi_prune_sound
#print axioms CertifiedTanimoto.iminFor_iff
#print axioms CertifiedTanimoto.dmax_iff_of_pos
#print axioms CertifiedTanimoto.dmax_prune_sound
#print axioms CertifiedTanimoto.foldPlane_xor
#print axioms CertifiedTanimoto.xor_fold_hamming_lb
#print axioms CertifiedTanimoto.plane_prune_sound
#print axioms CertifiedTanimoto.cascade2_exact
#print axioms CertifiedTanimoto.threshold_cascade_exact
#print axioms CertifiedTanimoto.u8_wrap_conservative
#print axioms CertifiedTanimoto.safeThreshold_strict_prune
#print axioms CertifiedTanimoto.gthr_raise_preserves_safe
#print axioms CertifiedTanimoto.sublist_heap_witnesses_safe
#print axioms CertifiedTanimoto.parallel_slice_preserves_topk
#print axioms CertifiedTanimoto.parallel_merge_preserves_global_topk
#print axioms CertifiedTanimoto.end_to_end_cascade_topk_sound
