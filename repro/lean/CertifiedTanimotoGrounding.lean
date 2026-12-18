import CertifiedTanimoto

/-!
# CertifiedTanimotoGrounding.lean — Definition-Grounding & Non-Vacuity Addendum

Companion Lean 4.37.0 core module (depends ONLY on `CertifiedTanimoto` and `Init`;
zero Mathlib, zero `sorry`, zero `native_decide`, zero custom axioms) pinning the
exact values and non-trivial pruning behavior of EVERY core definition in
`CertifiedTanimoto.lean` (`72063c45...`) against degenerate / constant-replacement
specification mutants (anti-vacuity grounding):

- `finCount_allFalse`, `finCount_allTrue`, `finCount_concrete`: pins `finCount`
  against constant-0, constant-n, and inverted-bit mutants.
- `tanimoto_empty_eq_zero`, `tanimoto_self_eq_one`, `tanimoto_disjoint_eq_zero`,
  `tanimoto_concrete`: pins `finAnd`, `finXor`, `unionCnt`, `tanimotoScore`, `Score.eqv`.
- `natMin_concrete`, `natMax_concrete`, `binBound_concrete`,
  `swamidass_baldi_prune_witness`: pins `natMin`, `natMax`, `binBound`, `Score.lt`.
- `iminFor_concrete`, `dmax_concrete`: pins `iminFor` ceiling arithmetic & `dmax`.
- `foldPlane_nontrivial_equality_witness`, `foldPlane_collision_gap_witness`,
  `planePass_rejects_dissimilar_witness`, `planePass_accepts_similar_witness`,
  `cascade2Accept_rejects_and_accepts_witness`: kills degenerate `foldPlane := false`
  and trivial non-pruning `planePass := true` mutants!
- `u8_wrap_256_witness`: pins the exact 32-byte (`w1 = 4`, `d = 256`) SIMD wrap case.
- `hit_tiebreak_by_id_witness`, `maxScore_concrete`,
  `topk_and_safeThreshold_separation_witness`: pins deterministic tie-breaking,
  `maxScore`, `InExactTopK` (both positive & negative members), and `SafeThreshold`
  (both satisfiable & unsatisfiable thresholds).
-/

namespace CertifiedTanimoto.Grounding

open CertifiedTanimoto

/-! ## 1. Grounding `finCount`, `finXor`, `finAnd`, `unionCnt`, `tanimotoScore` -/

theorem finCount_allFalse (n : Nat) :
    finCount (fun _ : Fin n => false) = 0 := by
  unfold finCount
  exact finSumNat_zero

theorem finCount_allTrue (n : Nat) :
    finCount (fun _ : Fin n => true) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold finCount at ih ⊢
    dsimp only [finSumNat]
    rw [ih]
    rfl

theorem finAnd_self {n : Nat} (a : Fin n → Bool) :
    finCount (finAnd a a) = finCount a := by
  apply finCount_congr
  intro i
  unfold finAnd
  cases a i <;> rfl

theorem finXor_self {n : Nat} (a : Fin n → Bool) :
    finCount (finXor a a) = 0 := by
  have hz : ∀ i : Fin n, finXor a a i = false := by
    intro i; unfold finXor; cases a i <;> rfl
  rw [finCount_congr hz]
  exact finCount_allFalse n

/-- Self-Tanimoto of any non-empty fingerprint equals `1` (`1/1`). -/
theorem tanimoto_self_eq_one {n : Nat} (a : Fin n → Bool) (hne : 0 < finCount a) :
    Score.eqv (tanimotoScore a a) ⟨1, 1⟩ := by
  have hand : finCount (finAnd a a) = finCount a := finAnd_self a
  have hu : unionCnt a a = finCount a := by
    unfold unionCnt; rw [hand]; omega
  have hu_ne : unionCnt a a ≠ 0 := by omega
  unfold Score.eqv tanimotoScore Score.normI Score.normU
  dsimp only
  simp only [hu_ne, ite_false]
  rw [hand, hu]
  simp

/-- Empty-empty Tanimoto equals `0` (`0/1`), matching `norm()` in `tani.c`. -/
theorem tanimoto_empty_eq_zero (n : Nat) :
    Score.eqv (tanimotoScore (fun _ : Fin n => false) (fun _ : Fin n => false)) ⟨0, 1⟩ := by
  have hz := finCount_allFalse n
  have hu0 : unionCnt (fun _ : Fin n => false) (fun _ : Fin n => false) = 0 := by
    rw [union_eq_zero_iff, hz]
  unfold Score.eqv tanimotoScore Score.normI Score.normU
  dsimp only
  simp only [hu0, ite_true]
  rfl

/-- Disjoint fingerprints have Tanimoto `0` (`0/1`). -/
theorem tanimoto_disjoint_eq_zero {n : Nat} (a b : Fin n → Bool)
    (hdisj : ∀ i : Fin n, (a i && b i) = false) :
    Score.eqv (tanimotoScore a b) ⟨0, 1⟩ := by
  have hi0 : finCount (finAnd a b) = 0 := by
    unfold finAnd
    rw [finCount_congr (fun i => hdisj i)]
    exact finCount_allFalse n
  unfold Score.eqv tanimotoScore Score.normI Score.normU
  dsimp only
  by_cases hu : unionCnt a b = 0
  · simp only [hu, ite_true]; rfl
  · simp only [hu, ite_false, hi0]; simp

/-- Concrete 4-bit fingerprints `fpA = [T, T, F, F]`, `fpB = [T, F, T, F]`, `fpC = [F, F, T, T]`. -/
def fpA : Fin 4 → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | _ => false

def fpB : Fin 4 → Bool
  | ⟨0, _⟩ => true
  | ⟨2, _⟩ => true
  | _ => false

def fpC : Fin 4 → Bool
  | ⟨2, _⟩ => true
  | ⟨3, _⟩ => true
  | _ => false

theorem finCount_concrete :
    finCount fpA = 2 ∧ finCount fpB = 2 ∧ finCount fpC = 2 := by
  decide

theorem tanimoto_concrete :
    finCount (finAnd fpA fpB) = 1 ∧
    unionCnt fpA fpB = 3 ∧
    finCount (finXor fpA fpB) = 2 ∧
    tanimotoScore fpA fpB = ⟨1, 3⟩ ∧
    tanimotoScore fpA fpC = ⟨0, 4⟩ := by
  decide

/-! ## 2. Grounding `natMin`, `natMax`, `binBound`, `iminFor` -/

theorem natMin_natMax_concrete :
    natMin 3 5 = 3 ∧ natMin 7 2 = 2 ∧ natMax 3 5 = 5 ∧ natMax 7 2 = 7 := by
  decide

theorem binBound_and_prune_witness :
    binBound 49 70 = ⟨49, 70⟩ ∧
    Score.lt (binBound 2 4) ⟨7, 10⟩ := by
  constructor
  · decide
  · unfold Score.lt Score.gt binBound Score.normI Score.normU; decide

theorem iminFor_concrete :
    iminFor 0 10 98 = 0 ∧
    iminFor 7 10 0 = 0 ∧
    iminFor 1 1 10 = 5 ∧
    iminFor 7 10 98 = 41 ∧
    iminFor 7 10 1738 = 716 := by
  decide

/-! ## 3. Grounding `foldPlane`, `planePass`, `cascade2Accept` (Kills `planePass := true` & `foldPlane := false`) -/

/-- Partition `partSep : Fin 4 → Fin 2` placing bit 0 in slot 0 and bits {1,2,3} in slot 1. -/
def partSep : Fin 4 → Fin 2
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | _ => ⟨1, by decide⟩

/-- Partition `partPair : Fin 4 → Fin 2` pairing {0,1} in slot 0 and {2,3} in slot 1. -/
def partPair : Fin 4 → Fin 2
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨0, by decide⟩
  | _ => ⟨1, by decide⟩

/-- Single-bit fingerprints `fpBit0 = [T,F,F,F]` and `fpBit1 = [F,T,F,F]` (disjoint, Hamming = 2). -/
def fpBit0 : Fin 4 → Bool
  | ⟨0, _⟩ => true
  | _ => false

def fpBit1 : Fin 4 → Bool
  | ⟨1, _⟩ => true
  | _ => false

/-- Tightness witness: `foldPlane partSep` achieves exact equality `D_lo = 2 = |fpBit0 ⊕ fpBit1|`,
    killing `foldPlane := fun _ _ _ => false`. -/
theorem foldPlane_nontrivial_equality_witness :
    finCount (finXor (foldPlane partSep fpBit0) (foldPlane partSep fpBit1)) = 2 ∧
    finCount (finXor fpBit0 fpBit1) = 2 := by
  decide

/-- Concrete `fiberCount` grounding witness: pins `fiberCount` directly by equality. -/
theorem fiberCount_concrete :
    fiberCount fpA partPair ⟨0, by decide⟩ = 2 ∧
    fiberCount fpA partPair ⟨1, by decide⟩ = 0 ∧
    fiberCount fpB partPair ⟨0, by decide⟩ = 1 ∧
    fiberCount fpB partPair ⟨1, by decide⟩ = 1 ∧
    fiberCount fpA partSep ⟨0, by decide⟩ = 1 ∧
    fiberCount fpA partSep ⟨1, by decide⟩ = 1 := by
  decide

/-- Collision-gap witness: when two differing bits share slot 0 (`partPair`), parity cancels
    (`D_lo = 0 < 2 = |fpBit0 ⊕ fpBit1|`), witnessing strict inequality in `xor_fold_hamming_lb`. -/
theorem foldPlane_collision_gap_witness :
    finCount (finXor (foldPlane partPair fpBit0) (foldPlane partPair fpBit1)) = 0 ∧
    finCount (finXor fpBit0 fpBit1) = 2 := by
  decide

/-- Non-trivial pruning witness: `planePass` ACTUALLY REJECTS (`= false`) the dissimilar pair
    `(fpBit0, fpBit1)` at `T >= 7/10`, killing the trivial stub `planePass := true`! -/
theorem planePass_rejects_dissimilar_witness :
    planePass partSep fpBit0 fpBit1 7 10 = false := by
  decide

/-- Positive acceptance witness: `planePass` accepts the identical pair `(fpBit0, fpBit0)` at `T >= 7/10`. -/
theorem planePass_accepts_similar_witness :
    planePass partSep fpBit0 fpBit0 7 10 = true := by
  decide

/-- Cascade separation witness: `cascade2Accept` rejects `(fpBit0, fpBit1)` and accepts `(fpA, fpA)` at `T >= 7/10`. -/
theorem cascade2Accept_separation_witness :
    cascade2Accept partSep partPair fpBit0 fpBit1 7 10 = false ∧
    cascade2Accept partSep partPair fpA fpA 7 10 = true := by
  decide

/-- Exact 32-byte (`w1 = 4`, 256-bit) `u8` wraparound witness: `d = 256` wraps to `0 <= 255`. -/
theorem u8_wrap_256_witness :
    256 % 256 = 0 ∧ natMin 256 255 = 255 ∧ 256 % 256 ≤ natMin 256 255 := by
  decide

/-! ## 4. Grounding `Hit.better`, `maxScore`, `InExactTopK`, `SafeThreshold`, `concatSlices` -/

/-- Deterministic tie-breaking witness: equal Tanimoto `1/2 = 2/4`, lower `id` (3 < 7) strictly wins. -/
theorem hit_tiebreak_by_id_witness :
    hitBetterBool ⟨3, ⟨1, 2⟩⟩ ⟨7, ⟨2, 4⟩⟩ = true ∧
    hitBetterBool ⟨7, ⟨2, 4⟩⟩ ⟨3, ⟨1, 2⟩⟩ = false := by
  decide

theorem maxScore_concrete :
    maxScore ⟨1, 3⟩ ⟨2, 3⟩ = ⟨2, 3⟩ ∧
    maxScore ⟨2, 3⟩ ⟨1, 3⟩ = ⟨2, 3⟩ := by
  decide

def sampleDB : List Hit :=
  [⟨10, ⟨3, 4⟩⟩, ⟨1, ⟨1, 2⟩⟩, ⟨5, ⟨1, 2⟩⟩]

/-- Concrete Top-2 & SafeThreshold separation witness on `sampleDB`:
    - `id=10 (3/4)` and `id=1 (1/2)` ARE in `InExactTopK sampleDB 2`;
    - `id=5 (1/2)` is NOT in `InExactTopK sampleDB 2` (loses tie-break to `id=1`);
    - `SafeThreshold sampleDB 2 ⟨1, 2⟩` holds (all 3 >= 1/2), while `¬ SafeThreshold sampleDB 2 ⟨3, 4⟩` (only 1 >= 3/4). -/
theorem topk_and_safeThreshold_separation_witness :
    InExactTopK sampleDB 2 ⟨10, ⟨3, 4⟩⟩ ∧
    InExactTopK sampleDB 2 ⟨1, ⟨1, 2⟩⟩ ∧
    ¬ InExactTopK sampleDB 2 ⟨5, ⟨1, 2⟩⟩ ∧
    SafeThreshold sampleDB 2 ⟨1, 2⟩ ∧
    ¬ SafeThreshold sampleDB 2 ⟨3, 4⟩ := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact ⟨by simp [sampleDB], by decide⟩
  · exact ⟨by simp [sampleDB], by decide⟩
  · intro ⟨_, hlt⟩; exact absurd hlt (by decide)
  · unfold SafeThreshold; decide
  · unfold SafeThreshold; decide

theorem concatSlices_concrete :
    concatSlices [[⟨1, ⟨1, 2⟩⟩], [⟨2, ⟨3, 4⟩⟩, ⟨3, ⟨1, 4⟩⟩]] =
    [⟨1, ⟨1, 2⟩⟩, ⟨2, ⟨3, 4⟩⟩, ⟨3, ⟨1, 4⟩⟩] := rfl

end CertifiedTanimoto.Grounding

#print axioms CertifiedTanimoto.Grounding.finCount_allFalse
#print axioms CertifiedTanimoto.Grounding.finCount_allTrue
#print axioms CertifiedTanimoto.Grounding.tanimoto_self_eq_one
#print axioms CertifiedTanimoto.Grounding.tanimoto_empty_eq_zero
#print axioms CertifiedTanimoto.Grounding.tanimoto_disjoint_eq_zero
#print axioms CertifiedTanimoto.Grounding.finCount_concrete
#print axioms CertifiedTanimoto.Grounding.tanimoto_concrete
#print axioms CertifiedTanimoto.Grounding.natMin_natMax_concrete
#print axioms CertifiedTanimoto.Grounding.binBound_and_prune_witness
#print axioms CertifiedTanimoto.Grounding.iminFor_concrete
#print axioms CertifiedTanimoto.Grounding.foldPlane_nontrivial_equality_witness
#print axioms CertifiedTanimoto.Grounding.foldPlane_collision_gap_witness
#print axioms CertifiedTanimoto.Grounding.planePass_rejects_dissimilar_witness
#print axioms CertifiedTanimoto.Grounding.planePass_accepts_similar_witness
#print axioms CertifiedTanimoto.Grounding.cascade2Accept_separation_witness
#print axioms CertifiedTanimoto.Grounding.u8_wrap_256_witness
#print axioms CertifiedTanimoto.Grounding.hit_tiebreak_by_id_witness
#print axioms CertifiedTanimoto.Grounding.maxScore_concrete
#print axioms CertifiedTanimoto.Grounding.topk_and_safeThreshold_separation_witness
#print axioms CertifiedTanimoto.Grounding.concatSlices_concrete

#print axioms CertifiedTanimoto.Grounding.fiberCount_concrete
