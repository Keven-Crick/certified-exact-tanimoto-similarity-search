import CertifiedTanimoto

/-!
# CertifiedTanimotoPlaneContract.lean — All-Width & All-Size Contract Addendum

Companion pure-core Lean 4.37.0 module (depends ONLY on `CertifiedTanimoto` and `Init`;
zero `sorry`, zero `native_decide`, zero custom axioms) closing width-narrowing and
size-narrowing specification gaps where concrete grounding witnesses fixed a single
dimension (such as `n = 4`, `F = 2`, or `db.length = 3`):

1. **Bit-vector & Tanimoto all-width contracts (`∀ n`):**
   - `finCount_eq_finSumNat`, `finXor_apply`, `finAnd_apply`,
     `unionCnt_add_and`, `tanimotoScore_eq`, `binBound_eq`.
2. **Partition, plane & cascade all-width contracts (`∀ n, F, F1, F2`):**
   - `fiberCount_eq`, `planePass_iff_budget`, `cascade2Accept_iff`,
     `planePass_width8_rejects`, `planePass_rejects_every_width`,
     `planePass_rejects_2048_128`, `planePass_rejects_2048_256`.
3. **Top-K, progressive threshold & parallel slice all-size contracts (`∀ db, slices, k`):**
   - `strictlyBetterCount_eq`, `inExactTopK_iff`, `safeThreshold_iff`,
     `concatSlices_eq_flatten`, `maxScore_ge_both`.
-/

namespace CertifiedTanimoto.PlaneContract

open CertifiedTanimoto

/-! ## Section 1: All-Width Bit-Vector, Tanimoto & Bin-Bound Contracts -/

theorem finCount_eq_finSumNat {n : Nat} (x : Fin n → Bool) :
    finCount x = finSumNat (fun i => if x i then 1 else 0) :=
  rfl

theorem finXor_apply {n : Nat} (a b : Fin n → Bool) (i : Fin n) :
    finXor a b i = xor (a i) (b i) :=
  rfl

theorem finAnd_apply {n : Nat} (a b : Fin n → Bool) (i : Fin n) :
    finAnd a b i = (a i && b i) :=
  rfl

/-- Non-truncated all-width union identity (closes the `I = 0, S > 0, n ≠ 4` gap). -/
theorem unionCnt_add_and {n : Nat} (a b : Fin n → Bool) :
    unionCnt a b + finCount (finAnd a b) = finCount a + finCount b := by
  unfold unionCnt
  have hle : finCount (finAnd a b) ≤ finCount a + finCount b := by
    have := and_le_left a b; omega
  exact Nat.sub_add_cancel hle

theorem tanimotoScore_eq {n : Nat} (a b : Fin n → Bool) :
    tanimotoScore a b = ⟨finCount (finAnd a b), unionCnt a b⟩ :=
  rfl

/-- All-size `binBound` equality contract (kills `binBound := ⟨1, 1⟩` outside witness sizes). -/
theorem binBound_eq (a b : Nat) :
    binBound a b = ⟨natMin a b, natMax a b⟩ :=
  rfl

/-! ## Section 2: All-Width Partition, Plane-Pass & Cascade Contracts -/

/-- All-width per-slot `fiberCount` characterization (kills per-slot redistribution mutants). -/
theorem fiberCount_eq {F : Nat} :
    ∀ {m : Nat} (x : Fin m → Bool) (s : Fin m → Fin F) (j : Fin F),
      fiberCount x s j = finSumNat (fun i : Fin m => if s i = j then (if x i then 1 else 0) else 0)
  | 0, _, _, _ => rfl
  | m + 1, x, s, j => by
    dsimp only [fiberCount, finSumNat]
    rw [fiberCount_eq (fun i => x i.castSucc) (fun i => s i.castSucc) j]

/-- Non-truncated integer budget predicate equivalent to `planePass` at every width `(n, F)`. -/
def budgetOK {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool) (ti tu : Nat) : Prop :=
  2 * iminFor ti tu (finCount a + finCount b) +
    finCount (finXor (foldPlane s a) (foldPlane s b)) ≤ finCount a + finCount b

/-- All-width `planePass` contract (kills width-narrowing stubs `if n = 4 then ... else true`). -/
theorem planePass_iff_budget {n F : Nat} (s : Fin n → Fin F) (a b : Fin n → Bool)
    (ti tu : Nat) :
    planePass s a b ti tu = true ↔ budgetOK s a b ti tu := by
  unfold budgetOK planePass
  dsimp only
  rw [decide_eq_true_iff]
  omega

/-- All-width `cascade2Accept` contract pinning the two-stage conjunction at every `(n, F1, F2)`. -/
theorem cascade2Accept_iff {n F1 F2 : Nat} (s1 : Fin n → Fin F1) (s2 : Fin n → Fin F2)
    (a b : Fin n → Bool) (ti tu : Nat) :
    cascade2Accept s1 s2 a b ti tu = true ↔
      planePass s1 a b ti tu = true ∧
      planePass s2 a b ti tu = true ∧
      Score.ge (tanimotoScore a b) ⟨ti, tu⟩ := by
  unfold cascade2Accept
  rw [Bool.and_eq_true, Bool.and_eq_true, scoreGeBool_eq_true]
  exact ⟨fun ⟨⟨h1, h2⟩, h3⟩ => ⟨h1, h2, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨⟨h1, h2⟩, h3⟩⟩

/-- Concrete width-8 (`Fin 8 → Fin 2`) partition and single-bit disjoint fingerprints. -/
def slot8 : Fin 8 → Fin 2 := fun i => ⟨i.val % 2, Nat.mod_lt _ (by decide)⟩
def bit0_8 : Fin 8 → Bool := fun i => decide (i.val = 0)
def bit1_8 : Fin 8 → Bool := fun i => decide (i.val = 1)

/-- Concrete `decide`-checked width-8 rejection witness. -/
theorem planePass_width8_rejects : planePass slot8 bit0_8 bit1_8 7 10 = false := by
  decide

def unitBit {n : Nat} (idx : Fin n) : Fin n → Bool :=
  fun i => decide (i = idx)

theorem finCount_unitBit {n : Nat} (idx : Fin n) : finCount (unitBit idx) = 1 := by
  unfold finCount unitBit
  have hcongr : ∀ i : Fin n,
      (if decide (i = idx) = true then (1 : Nat) else 0) = (if idx = i then 1 else 0) := by
    intro i
    by_cases h : idx = i
    · subst h; simp
    · have h' : i ≠ idx := fun heq => h heq.symm
      simp [h, h']
  rw [finSumNat_congr hcongr]
  exact finSumNat_indicator idx

theorem foldSlotAux_allFalse {F : Nat} :
    ∀ {m : Nat} (s : Fin m → Fin F) (x : Fin m → Bool) (j : Fin F),
      (∀ i, x i = false) → foldSlotAux x s j = false
  | 0, _, _, _, _ => rfl
  | m + 1, s, x, j, hx => by
    dsimp only [foldSlotAux]
    rw [foldSlotAux_allFalse (fun i => s i.castSucc) (fun i => x i.castSucc) j (fun i => hx i.castSucc)]
    rw [hx ⟨m, Nat.lt_succ_self m⟩]
    by_cases hs : s ⟨m, Nat.lt_succ_self m⟩ = j <;> simp [hs]

theorem foldSlotAux_unitBit {F : Nat} :
    ∀ {m : Nat} (idx : Fin m) (s : Fin m → Fin F) (j : Fin F),
      foldSlotAux (unitBit idx) s j = decide (s idx = j)
  | 0, idx, _, _ => Fin.elim0 idx
  | m + 1, idx, s, j => by
    dsimp only [foldSlotAux]
    by_cases hlast : idx.val = m
    · have hidx : idx = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hlast
      have hzero : ∀ i : Fin m, unitBit idx i.castSucc = false := by
        intro i
        unfold unitBit
        have hne : i.castSucc ≠ idx := by
          intro heq
          have hv : i.val = idx.val := congrArg Fin.val heq
          have hilt : i.val < m := i.isLt
          omega
        simp [hne]
      rw [foldSlotAux_allFalse _ _ _ hzero]
      have htrue : unitBit idx ⟨m, Nat.lt_succ_self m⟩ = true := by
        unfold unitBit; simp [hidx]
      rw [htrue, hidx]
      by_cases hs : s ⟨m, Nat.lt_succ_self m⟩ = j <;> simp [hs]
    · have hlt : idx.val < m := by
        have := idx.isLt; omega
      let idx' : Fin m := ⟨idx.val, hlt⟩
      have hpre : (fun i : Fin m => unitBit idx i.castSucc) = unitBit idx' := by
        funext i
        unfold unitBit
        by_cases hv : i.val = idx.val
        · have h1 : i.castSucc = idx := Fin.ext hv
          have h2 : i = idx' := Fin.ext hv
          rw [decide_eq_true h1, decide_eq_true h2]
        · have h1 : i.castSucc ≠ idx := fun heq => hv (congrArg Fin.val heq)
          have h2 : i ≠ idx' := fun heq => hv (congrArg Fin.val heq)
          rw [decide_eq_false h1, decide_eq_false h2]
      have hne_last : unitBit idx ⟨m, Nat.lt_succ_self m⟩ = false := by
        unfold unitBit
        have hne : ⟨m, Nat.lt_succ_self m⟩ ≠ idx := fun heq => hlast (congrArg Fin.val heq).symm
        simp [hne]
      rw [hpre, hne_last, foldSlotAux_unitBit idx' (fun i => s i.castSucc) j]
      have hs_eq : s idx'.castSucc = s idx := congrArg s (Fin.ext rfl)
      rw [hs_eq]
      by_cases hs : s ⟨m, Nat.lt_succ_self m⟩ = j <;> simp [hs]

theorem finCount_xor_two_unitBits {F : Nat} (j0 j1 : Fin F) (hne : j0 ≠ j1) :
    finCount (finXor (fun j => decide (j0 = j)) (fun j => decide (j1 = j))) = 2 := by
  unfold finCount finXor
  have hsplit : ∀ j : Fin F,
      (if xor (decide (j0 = j)) (decide (j1 = j)) = true then (1 : Nat) else 0) =
      (if j0 = j then 1 else 0) + (if j1 = j then 1 else 0) := by
    intro j
    by_cases h0 : j0 = j
    · have h1 : j1 ≠ j := fun heq => hne (h0.trans heq.symm)
      simp [h0, h1]
    · by_cases h1 : j1 = j
      · simp [h0, h1]
      · simp [h0, h1]
  rw [finSumNat_congr hsplit, finSumNat_add, finSumNat_indicator j0, finSumNat_indicator j1]

/-- Universal constructive rejection at every width `n ≥ 2` and `F ≥ 2`. -/
theorem planePass_rejects_every_width {n F : Nat} (hn : 2 ≤ n) (hF : 2 ≤ F) :
    let b0 : Fin n := ⟨0, by omega⟩
    let b1 : Fin n := ⟨1, by omega⟩
    let s : Fin n → Fin F := fun i => if i.val = 0 then ⟨0, by omega⟩ else ⟨1, by omega⟩
    planePass s (unitBit b0) (unitBit b1) 7 10 = false := by
  intro b0 b1 s
  have hca : finCount (unitBit b0) = 1 := finCount_unitBit b0
  have hcb : finCount (unitBit b1) = 1 := finCount_unitBit b1
  have hf0 : foldPlane s (unitBit b0) = fun j => decide (s b0 = j) := by
    funext j; exact foldSlotAux_unitBit b0 s j
  have hf1 : foldPlane s (unitBit b1) = fun j => decide (s b1 = j) := by
    funext j; exact foldSlotAux_unitBit b1 s j
  have hne : s b0 ≠ s b1 := by
    intro heq
    have h0 : (s b0).val = 0 := rfl
    have h1 : (s b1).val = 1 := rfl
    have hv : (s b0).val = (s b1).val := congrArg Fin.val heq
    omega
  have hdlo : finCount (finXor (foldPlane s (unitBit b0)) (foldPlane s (unitBit b1))) = 2 := by
    rw [hf0, hf1]
    exact finCount_xor_two_unitBits (s b0) (s b1) hne
  have hnot : ¬ budgetOK s (unitBit b0) (unitBit b1) 7 10 := by
    unfold budgetOK
    rw [hca, hcb, hdlo]
    have him : iminFor 7 10 (1 + 1) = 1 := by decide
    rw [him]
    omega
  cases hp : planePass s (unitBit b0) (unitBit b1) 7 10 with
  | false => rfl
  | true => exact absurd ((planePass_iff_budget s (unitBit b0) (unitBit b1) 7 10).mp hp) hnot

/-- Exact shipped 2048-bit → 128-bit (`16 B` stage-1) non-trivial rejection corollary. -/
theorem planePass_rejects_2048_128 :
    let b0 : Fin 2048 := ⟨0, by decide⟩
    let b1 : Fin 2048 := ⟨1, by decide⟩
    let s : Fin 2048 → Fin 128 := fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
    planePass s (unitBit b0) (unitBit b1) 7 10 = false :=
  planePass_rejects_every_width (n := 2048) (F := 128) (by decide) (by decide)

/-- Exact shipped 2048-bit → 256-bit (`32 B` stage-1) non-trivial rejection corollary. -/
theorem planePass_rejects_2048_256 :
    let b0 : Fin 2048 := ⟨0, by decide⟩
    let b1 : Fin 2048 := ⟨1, by decide⟩
    let s : Fin 2048 → Fin 256 := fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
    planePass s (unitBit b0) (unitBit b1) 7 10 = false :=
  planePass_rejects_every_width (n := 2048) (F := 256) (by decide) (by decide)

/-! ## Section 3: All-Size Top-K, Progressive Threshold & Parallel-Slice Contracts -/

theorem strictlyBetterCount_eq (db : List Hit) (x : Hit) :
    strictlyBetterCount db x = (db.filter (fun y => hitBetterBool y x)).length :=
  rfl

theorem inExactTopK_iff (db : List Hit) (k : Nat) (x : Hit) :
    InExactTopK db k x ↔ x ∈ db ∧ (db.filter (fun y => hitBetterBool y x)).length < k :=
  Iff.rfl

theorem safeThreshold_iff (db : List Hit) (k : Nat) (tau : Score) :
    SafeThreshold db k tau ↔ k ≤ (db.filter (fun y => scoreGeBool y.sc tau)).length :=
  Iff.rfl

/-- All-size `concatSlices` contract (kills `concatSlices := []` outside witness length 2). -/
theorem concatSlices_eq_flatten (slices : List (List Hit)) :
    concatSlices slices = slices.flatten := by
  induction slices with
  | nil => rfl
  | cons s rest ih =>
    dsimp only [concatSlices, List.flatten]
    rw [ih]
    rfl

/-- All-pair `maxScore` domination & choice contract (kills `maxScore a b := a`). -/
theorem maxScore_ge_both (a b : Score) :
    Score.ge (maxScore a b) a ∧ Score.ge (maxScore a b) b ∧ (maxScore a b = a ∨ maxScore a b = b) := by
  unfold maxScore
  cases h : scoreGtBool a b with
  | true =>
    have hgt : Score.gt a b := (scoreGtBool_eq_true a b).mp h
    have hge : Score.ge a b := by
      unfold Score.gt at hgt; unfold Score.ge; omega
    exact ⟨Score.ge_refl a, hge, Or.inl rfl⟩
  | false =>
    have hnot : ¬ Score.gt a b := fun hg => by
      have ht := (scoreGtBool_eq_true a b).mpr hg
      rw [h] at ht
      exact Bool.noConfusion ht
    have hge : Score.ge b a := by
      unfold Score.gt at hnot; unfold Score.ge; omega
    exact ⟨hge, Score.ge_refl b, Or.inr rfl⟩

end CertifiedTanimoto.PlaneContract

#print axioms CertifiedTanimoto.PlaneContract.finCount_eq_finSumNat
#print axioms CertifiedTanimoto.PlaneContract.finXor_apply
#print axioms CertifiedTanimoto.PlaneContract.finAnd_apply
#print axioms CertifiedTanimoto.PlaneContract.unionCnt_add_and
#print axioms CertifiedTanimoto.PlaneContract.tanimotoScore_eq
#print axioms CertifiedTanimoto.PlaneContract.binBound_eq
#print axioms CertifiedTanimoto.PlaneContract.fiberCount_eq
#print axioms CertifiedTanimoto.PlaneContract.planePass_iff_budget
#print axioms CertifiedTanimoto.PlaneContract.cascade2Accept_iff
#print axioms CertifiedTanimoto.PlaneContract.planePass_width8_rejects
#print axioms CertifiedTanimoto.PlaneContract.planePass_rejects_every_width
#print axioms CertifiedTanimoto.PlaneContract.planePass_rejects_2048_128
#print axioms CertifiedTanimoto.PlaneContract.planePass_rejects_2048_256
#print axioms CertifiedTanimoto.PlaneContract.strictlyBetterCount_eq
#print axioms CertifiedTanimoto.PlaneContract.inExactTopK_iff
#print axioms CertifiedTanimoto.PlaneContract.safeThreshold_iff
#print axioms CertifiedTanimoto.PlaneContract.concatSlices_eq_flatten
#print axioms CertifiedTanimoto.PlaneContract.maxScore_ge_both
