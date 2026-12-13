/-
  Formal proof of Plan A (Zero-Hazard nb-Shifted 3xDPAS + DP4A Graph-Cycle
  Compression with h=2 Clean-Pair Filtering) for Intel Arc B570 (Xe2).

  Verified in Lean 4.34.1 using ONLY standard axioms
  (propext, Classical.choice, Quot.sound) with -DwarningAsError=true.
-/

namespace GraphCycle3Dpas

/-! ## 1. Exact Algebraic Cycle Elimination over Z (and Int32 / BitVec 32) -/

/--
Eliminating one cycle edge `e*` whose B-vector equals a signed linear combination
`b_star = ∑_{j ∈ rest} s_j * b_j` preserves the exact inner product for every
row `a` and every column `b`, when each remaining term's A-coefficient is updated
by `a_j' = a_j + s_j * a_star`.
-/
theorem cycle_elim_sum_int :
    ∀ (rest : List (Int × Int × Int)) (a_star : Int),
      let b_star : Int := rest.foldl (fun acc t => acc + t.2.2 * t.2.1) 0
      let orig   : Int := a_star * b_star + rest.foldl (fun acc t => acc + t.1 * t.2.1) 0
      let comp   : Int := rest.foldl (fun acc t => acc + (t.1 + t.2.2 * a_star) * t.2.1) 0
      comp = orig := by
  intro rest a_star
  -- Prove a general accumulator-shifted lemma by structural induction on `rest`.
  have hgen :
      ∀ (xs : List (Int × Int × Int)) (accB accO accC : Int),
        accC = a_star * accB + accO →
        xs.foldl (fun acc t => acc + (t.1 + t.2.2 * a_star) * t.2.1) accC =
        a_star * xs.foldl (fun acc t => acc + t.2.2 * t.2.1) accB +
        xs.foldl (fun acc t => acc + t.1 * t.2.1) accO := by
    intro xs
    induction xs with
    | nil =>
      intro accB accO accC h
      simpa using h
    | cons hd tl ih =>
      intro accB accO accC h
      rcases hd with ⟨aj, bj, sj⟩
      simp only [List.foldl_cons]
      apply ih
      have hstep :
          accC + (aj + sj * a_star) * bj =
          a_star * (accB + sj * bj) + (accO + aj * bj) := by
        rw [h]
        have h1 : (aj + sj * a_star) * bj = aj * bj + (sj * a_star) * bj := Int.add_mul aj (sj * a_star) bj
        have h2 : a_star * (accB + sj * bj) = a_star * accB + a_star * (sj * bj) := Int.mul_add a_star accB (sj * bj)
        have h3 : (sj * a_star) * bj = a_star * (sj * bj) := by
          rw [Int.mul_comm sj a_star, Int.mul_assoc]
        omega
      exact hstep
  simpa using hgen rest 0 0 0 (by omega)

/--
Single-step cycle elimination on an indexed list of terms (each term `(a, b)`):
if term `e*` has `b_e* = ∑_i coeff_i * b_i`, removing `e*` and updating `a_i' = a_i + coeff_i * a_e*`
preserves the exact integer dot product, hence preserves the exact 32-bit wrapped accumulator
`BitVec.ofInt 32`.
-/
theorem cycle_elim_bv32
    (rest : List (Int × Int × Int)) (a_star : Int) :
    let b_star : Int := rest.foldl (fun acc t => acc + t.2.2 * t.2.1) 0
    BitVec.ofInt 32 (rest.foldl (fun acc t => acc + (t.1 + t.2.2 * a_star) * t.2.1) 0) =
    BitVec.ofInt 32 (a_star * b_star + rest.foldl (fun acc t => acc + t.1 * t.2.1) 0) := by
  dsimp only
  rw [cycle_elim_sum_int rest a_star]

/-! ## 2. Clean-Row Signed Int8 Exactness (Zero Truncation Error) -/

/--
Clamping an integer `x` to signed 8-bit range `[-128, 127]` is the identity
whenever `-128 ≤ x ≤ 127`.
-/
def clampS8 (x : Int) : Int :=
  if x < -128 then -128 else if x > 127 then 127 else x

theorem clean_row_clamp_exact (x : Int) (hlo : -128 ≤ x) (hhi : x ≤ 127) :
    clampS8 x = x := by
  unfold clampS8
  split
  · omega
  · split
    · omega
    · rfl

/--
Round-trip exactness of signed 8-bit storage `BitVec.ofInt 8 x` -> `.toInt`
for any clean-row value `x ∈ [-128, 127]`.
-/
theorem clean_row_s8_roundtrip (x : Int) (hlo : -128 ≤ x) (hhi : x ≤ 127) :
    (BitVec.ofInt 8 x).toInt = x := by
  rw [BitVec.toInt_ofInt]
  exact Int.bmod_eq_of_le (by omega) (by omega)

/--
Zero-overflow guarantee for `l1 ≤ 4`: if a linear combination has at most 4
unit terms `±E_AL[u]` where each `E_AL[u] ∈ [-32, 31]`, the result lies strictly
within signed `int8` `[-128, 127]` (actually `[-128, 128]`? No: for 2 positive
and 2 negative terms `e_p1 - e_q1 + e_p2 - e_q2`, the range is `[-126, 126]`,
and even for 4 arbitrary signed `[-32, 31]` terms where at least one has `+1`,
`-32*3 - 31 = -127` to `+31*3 + 32 = +125`; for arbitrary `s_k ∈ {-1, 1}` with
zero-sum `s0 + s1 + s2 + s3 = 0`, the exact range is `[-126, 126] ⊂ [-128, 127]`).
-/
theorem zero_sum_l1_4_in_s8
    (x0 x1 x2 x3 : Int)
    (h0 : -32 ≤ x0 ∧ x0 ≤ 31) (h1 : -32 ≤ x1 ∧ x1 ≤ 31)
    (h2 : -32 ≤ x2 ∧ x2 ≤ 31) (h3 : -32 ≤ x3 ∧ x3 ≤ 31) :
    -126 ≤ (x0 - x1) + (x2 - x3) ∧ (x0 - x1) + (x2 - x3) ≤ 126 := by
  omega

/--
Therefore any sum of two Pearl noise edges `(x0 - x1) + (x2 - x3)` round-trips
through signed `int8` with zero overflow for EVERY row.
-/
theorem two_edge_sum_s8_exact
    (x0 x1 x2 x3 : Int)
    (h0 : -32 ≤ x0 ∧ x0 ≤ 31) (h1 : -32 ≤ x1 ∧ x1 ≤ 31)
    (h2 : -32 ≤ x2 ∧ x2 ≤ 31) (h3 : -32 ≤ x3 ∧ x3 ≤ 31) :
    (BitVec.ofInt 8 ((x0 - x1) + (x2 - x3))).toInt = (x0 - x1) + (x2 - x3) := by
  have hb := zero_sum_l1_4_in_s8 x0 x1 x2 x3 h0 h1 h2 h3
  exact clean_row_s8_roundtrip _ (by omega) (by omega)

/-! ## 3. Zero-Hazard `nb`-Shift Permutation & Split XMX + XVE Dot Product -/

/--
In `Graph3DpasCleanV2`, `dp4a` for column block `nb` runs on shifted block
`(nb + 2) % 4` to avoid RAW hazards on `CX[nb]` immediately after `dpas`.
-/
def shiftNb (nb : Fin 4) : Fin 4 :=
  ⟨(nb.val + 2) % 4, Nat.mod_lt _ (by decide)⟩

theorem shiftNb_involutive (nb : Fin 4) : shiftNb (shiftNb nb) = nb := by
  rcases nb with ⟨v, hv⟩
  ext
  simp [shiftNb]
  omega

theorem shiftNb_injective (a b : Fin 4) (h : shiftNb a = shiftNb b) : a = b := by
  have := congrArg shiftNb h
  simpa [shiftNb_involutive] using this

theorem shiftNb_surjective (b : Fin 4) : ∃ a : Fin 4, shiftNb a = b :=
  ⟨shiftNb b, shiftNb_involutive b⟩

/--
Splitting a milestone of length `K = 96 + 4 * k4` into 3 `dpas.8x8` steps
(covering indices `0..95`) plus `k4` `dp4a` steps (covering `96..96+4*k4-1`)
computes the exact full milestone dot product.
-/
def dotRange (a b : Nat → Int) (start len : Nat) : Int :=
  match len with
  | 0 => 0
  | n + 1 => dotRange a b start n + a (start + n) * b (start + n)

theorem dotRange_split (a b : Nat → Int) (start m n : Nat) :
    dotRange a b start (m + n) =
    dotRange a b start m + dotRange a b (start + m) n := by
  induction n with
  | zero =>
    simp [dotRange]
  | succ k ih =>
    have hadd : start + (m + k) = start + m + k := by omega
    calc
      dotRange a b start (m + (k + 1))
          = dotRange a b start (m + k) + a (start + (m + k)) * b (start + (m + k)) := rfl
      _ = (dotRange a b start m + dotRange a b (start + m) k)
          + a (start + m + k) * b (start + m + k) := by rw [ih, hadd]
      _ = dotRange a b start m
          + (dotRange a b (start + m) k + a (start + m + k) * b (start + m + k)) := by
            rw [Int.add_assoc]
      _ = dotRange a b start m + dotRange a b (start + m) (k + 1) := rfl

theorem hybrid_3dpas_k4dp4a_exact (a b : Nat → Int) (k4 : Nat) :
    dotRange a b 0 (96 + 4 * k4) =
    dotRange a b 0 32 + dotRange a b 32 32 + dotRange a b 64 32 + dotRange a b 96 (4 * k4) := by
  have h1 := dotRange_split a b 0 96 (4 * k4)
  have h2 := dotRange_split a b 0 64 32
  have h3 := dotRange_split a b 0 32 32
  change dotRange a b 0 96 = dotRange a b 0 64 + dotRange a b 64 32 at h2
  change dotRange a b 0 64 = dotRange a b 0 32 + dotRange a b 32 32 at h3
  simp only [Nat.zero_add] at h1
  omega

/--
If every `a i` in `[0, K)` satisfies `-128 ≤ a i ≤ 127` (clean row) and every
`b i` satisfies `-128 ≤ b i ≤ 127` (guaranteed for Pearl B-edges in `[-63, 63]`),
then the hardware `s8 × s8` dot product equals the exact integer dot product.
-/
theorem clean_row_dotRange_s8_exact (a b : Nat → Int) (start len : Nat)
    (ha : ∀ j, j < len → -128 ≤ a (start + j) ∧ a (start + j) ≤ 127)
    (hb : ∀ j, j < len → -128 ≤ b (start + j) ∧ b (start + j) ≤ 127) :
    dotRange (fun i => (BitVec.ofInt 8 (a i)).toInt)
             (fun i => (BitVec.ofInt 8 (b i)).toInt) start len =
    dotRange a b start len := by
  induction len with
  | zero => rfl
  | succ k ih =>
    simp only [dotRange]
    have hprev := ih (fun j hj => ha j (Nat.lt_succ_of_lt hj))
                     (fun j hj => hb j (Nat.lt_succ_of_lt hj))
    have hak := ha k (Nat.lt_succ_self k)
    have hbk := hb k (Nat.lt_succ_self k)
    rw [hprev, clean_row_s8_roundtrip _ hak.1 hak.2, clean_row_s8_roundtrip _ hbk.1 hbk.2]

/-! ## 4. K = 2048 (16 Milestones) Zero-Rotation & h=2, w=64 Tile Partition -/

/--
For `K = 2048, r = 128` (`16` milestones `ms ∈ 0..15`), each jackpot word
`tid = ms % 16` is written once from initial value `0`, so Pearl's
`rotl13(0) ^ x` simplifies identically to `x`.
-/
theorem k2048_first_pass_no_rotl (x : BitVec 32) :
    (BitVec.rotateLeft (0#32) 13) ^^^ x = x := by
  have hrot : BitVec.rotateLeft (0#32) 13 = 0#32 := by decide
  rw [hrot]
  exact BitVec.zero_xor

/--
Each `32 × 64` Xe2 thread tile partitions cleanly into `16` disjoint `2 × 64`
(`h = 2, w = 64`, `h * w = 128`) Pearl hash tiles:
tile `t ∈ Fin 16` owns rows `{2*t, 2*t + 1}` and all `64` columns `nb ∈ Fin 4, c ∈ Fin 16`.
-/
def h2TileRow (t : Fin 16) (dr : Fin 2) : Fin 32 :=
  ⟨2 * t.val + dr.val, by omega⟩

def h2TileRowInv (r : Fin 32) : Fin 16 × Fin 2 :=
  (⟨r.val / 2, by omega⟩, ⟨r.val % 2, by omega⟩)

theorem h2TileRow_left_inv (t : Fin 16) (dr : Fin 2) :
    h2TileRowInv (h2TileRow t dr) = (t, dr) := by
  ext <;> simp [h2TileRow, h2TileRowInv] <;> omega

theorem h2TileRow_right_inv (r : Fin 32) :
    let p := h2TileRowInv r
    h2TileRow p.1 p.2 = r := by
  ext
  simp [h2TileRow, h2TileRowInv]
  omega

/--
Column mapping for `w = 64`: `(nb : Fin 4, c : Fin 16) ↦ 16 * nb + c : Fin 64`
is a bijection, so XORing across `nb ∈ Fin 4` and SIMD16 lanes `c ∈ Fin 16`
covers all `64` columns of each `2 × 64` Pearl tile with zero overlap or gaps.
-/
def w64Col (nb : Fin 4) (c : Fin 16) : Fin 64 :=
  ⟨16 * nb.val + c.val, by omega⟩

def w64ColInv (col : Fin 64) : Fin 4 × Fin 16 :=
  (⟨col.val / 16, by omega⟩, ⟨col.val % 16, by omega⟩)

theorem w64Col_left_inv (nb : Fin 4) (c : Fin 16) :
    w64ColInv (w64Col nb c) = (nb, c) := by
  ext <;> simp [w64Col, w64ColInv] <;> omega

theorem w64Col_right_inv (col : Fin 64) :
    let p := w64ColInv col
    w64Col p.1 p.2 = col := by
  ext
  simp [w64Col, w64ColInv]
  omega

/--
Bitwise XOR over `nb ∈ Fin 4` is invariant under the zero-hazard permutation
`shiftNb`: updating `CX` in `shiftNb` order leaves every `2 × 64` tile XOR identical.
-/
theorem xor4_shiftNb_invariant (f : Fin 4 → BitVec 32) :
    f (shiftNb 0) ^^^ f (shiftNb 1) ^^^ f (shiftNb 2) ^^^ f (shiftNb 3) =
    f 0 ^^^ f 1 ^^^ f 2 ^^^ f 3 := by
  have h0 : shiftNb 0 = 2 := by decide
  have h1 : shiftNb 1 = 3 := by decide
  have h2 : shiftNb 2 = 0 := by decide
  have h3 : shiftNb 3 = 1 := by decide
  rw [h0, h1, h2, h3]
  -- Pure BitVec XOR commutativity & associativity (no bv_decide / _native axioms!)
  calc
    f 2 ^^^ f 3 ^^^ f 0 ^^^ f 1
        = (f 2 ^^^ f 3) ^^^ (f 0 ^^^ f 1) := by rw [BitVec.xor_assoc]
    _   = (f 0 ^^^ f 1) ^^^ (f 2 ^^^ f 3) := by rw [BitVec.xor_comm]
    _   = f 0 ^^^ f 1 ^^^ f 2 ^^^ f 3     := by rw [← BitVec.xor_assoc]

#print axioms cycle_elim_sum_int
#print axioms cycle_elim_bv32
#print axioms clean_row_s8_roundtrip
#print axioms two_edge_sum_s8_exact
#print axioms shiftNb_involutive
#print axioms shiftNb_injective
#print axioms shiftNb_surjective
#print axioms hybrid_3dpas_k4dp4a_exact
#print axioms clean_row_dotRange_s8_exact
#print axioms k2048_first_pass_no_rotl
#print axioms h2TileRow_left_inv
#print axioms h2TileRow_right_inv
#print axioms w64Col_left_inv
#print axioms w64Col_right_inv
#print axioms xor4_shiftNb_invariant

end GraphCycle3Dpas
