import Std

/-!
Formal verification of the Xe2 Dual-Issue XMX (`dpas.8x8`) + XVE (`dp4a`)
Pearl kernel (`34 × 64` per thread, `272 × 256` per 8×4 workgroup),
zero-barrier `rotl13` cooperative epilogue reduction, and `const0` SWAR
Strassen byte arithmetic.

All theorems are proved over arbitrary inputs without distributional assumptions,
using only the standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`)
with no `sorry`, no `admit`, and no `_native` / `bv_decide` trust extensions.
-/
namespace DualIssueXe2

abbrev Word := BitVec 32

def mix (old x : Word) : Word := old.rotateLeft 13 ^^^ x

/-! ## 1. Linearity of `rotateLeft` over XOR and zero-barrier cooperative folding -/

/-- `rotateLeft` is a linear automorphism of `(BitVec 32, ^^^)`. -/
theorem rotl_xor_distrib (a b : Word) (r : Nat) :
    (a ^^^ b).rotateLeft r = a.rotateLeft r ^^^ b.rotateLeft r := by
  ext i hi
  simp only [BitVec.getElem_rotateLeft, BitVec.getElem_xor]
  split <;> rfl

theorem rotl_zero (r : Nat) : (0 : Word).rotateLeft r = 0 := by
  ext i hi
  simp only [BitVec.getElem_rotateLeft]
  split <;> simp

private theorem xor4_rearrange (a b c d : Word) :
    (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
  ext i hi
  simp only [BitVec.getElem_xor]
  cases a[i] <;> cases b[i] <;> cases c[i] <;> cases d[i] <;> rfl

/-- Mixing a sum of two streams equals XORing the two independently folded streams. -/
theorem mix_xor_distrib (o1 o2 x1 x2 : Word) :
    mix (o1 ^^^ o2) (x1 ^^^ x2) = mix o1 x1 ^^^ mix o2 x2 := by
  unfold mix
  rw [rotl_xor_distrib, xor4_rearrange]

/-- Fold a list of partial words by XOR. -/
def xorAll : List Word → Word
  | [] => 0
  | w :: ws => w ^^^ xorAll ws

theorem rotl_xorAll (ws : List Word) (r : Nat) :
    (xorAll ws).rotateLeft r = xorAll (ws.map (fun w => w.rotateLeft r)) := by
  induction ws with
  | nil => exact rotl_zero r
  | cons w ws ih =>
    simp only [xorAll, List.map_cons, rotl_xor_distrib, ih]

theorem xorAll_zeros (ts : List Nat) :
    xorAll (ts.map (fun _ => (0 : Word))) = 0 := by
  induction ts with
  | nil => rfl
  | cons _ ts ih =>
    simp only [List.map_cons, xorAll, ih]
    rfl

theorem xorAll_map_mix (ts : List Nat) (f g : Nat → Word) :
    xorAll (ts.map (fun t => (f t).rotateLeft 13)) ^^^ xorAll (ts.map g) =
      xorAll (ts.map (fun t => mix (f t) (g t))) := by
  induction ts with
  | nil =>
    simp only [List.map_nil, xorAll]
    rfl
  | cons t ts ih =>
    simp only [List.map_cons, xorAll]
    rw [xor4_rearrange, ih]
    rfl

/-- Reference Pearl fold of a single stream over `n` milestones for slot `w < 16`. -/
def foldStream (stream : Nat → Word) (w : Nat) : Nat → Word
  | 0 => 0
  | n + 1 =>
    let prior := foldStream stream w n
    if n % 16 = w then mix prior (stream n) else prior

/--
Zero-barrier cooperative folding theorem:
For any finite list of threads `ts` (e.g. `tm = 0..7` in the 8×4 workgroup) and any
number of milestones `n`, folding each thread's partial row-XOR stream independently
across all `n` milestones and XORing the threads ONCE in the epilogue yields the
exact same 32-bit jackpot word as synchronizing and XORing all threads at every milestone.
-/
theorem coop_fold_equiv (ts : List Nat) (partialXor : Nat → Nat → Word) (w n : Nat) :
    foldStream (fun ms => xorAll (ts.map (fun t => partialXor t ms))) w n =
      xorAll (ts.map (fun t => foldStream (partialXor t) w n)) := by
  induction n with
  | zero =>
    simp only [foldStream]
    exact (xorAll_zeros ts).symm
  | succ n ih =>
    simp only [foldStream]
    by_cases h : n % 16 = w
    · simp only [h, ↓reduceIte, ih]
      unfold mix
      rw [rotl_xorAll, List.map_map]
      exact xorAll_map_mix ts (fun t => foldStream (partialXor t) w n) (fun t => partialXor t n)
    · simp only [h, ↓reduceIte, ih]

/-! ## 2. Zero-transpose Xe2 `dpas.8x8` `src1` crosspack-4 ↔ SIMD16 `dp4a` layout -/

/-- Byte offset of element `(k, col)` in Xe2 `dpas.8x8` `src1` crosspack-4 layout (`32 × 16` = 512 B). -/
def bSrc1Offset (k col : Nat) : Nat := (k / 4) * 64 + col * 4 + (k % 4)

/-- Byte offset of byte `b` in SIMD16 lane `lane` of GRF `grf` (64 bytes/GRF, 4 bytes/lane). -/
def dp4aLaneByte (grf lane b : Nat) : Nat := grf * 64 + lane * 4 + b

theorem bSrc1Offset_lt_512 (k col : Nat) (hk : k < 32) (hc : col < 16) :
    bSrc1Offset k col < 512 := by
  unfold bSrc1Offset
  omega

/-- Every `(k, col)` in `32 × 16` lands directly in GRF `k/4`, SIMD16 lane `col`, byte `k%4`. -/
theorem bSrc1_matches_dp4a_zero_transpose (k col : Nat) :
    bSrc1Offset k col = dp4aLaneByte (k / 4) col (k % 4) := rfl

/-- The crosspack-4 layout is injective on `[0, 32) × [0, 16)` (no byte aliasing). -/
theorem bSrc1Offset_injective (k1 c1 k2 c2 : Nat)
    (hk1 : k1 < 32) (hc1 : c1 < 16) (hk2 : k2 < 32) (hc2 : c2 < 16)
    (heq : bSrc1Offset k1 c1 = bSrc1Offset k2 c2) :
    k1 = k2 ∧ c1 = c2 := by
  unfold bSrc1Offset at heq
  omega

/-- Exact dot-product grouping: summing 32 products equals summing 8 `dp4a` 4-byte groups. -/
theorem dot32_eq_sum8_dp4a (a b : Nat → Int) :
    (List.range 32).foldl (fun acc k => acc + a k * b k) 0 =
      (List.range 8).foldl (fun acc k4 =>
        acc + (a (4 * k4) * b (4 * k4) + a (4 * k4 + 1) * b (4 * k4 + 1) +
               a (4 * k4 + 2) * b (4 * k4 + 2) + a (4 * k4 + 3) * b (4 * k4 + 3))) 0 := by
  simp [List.range, List.range.loop]
  omega

/-! ## 3. Workgroup `272`-row partition into `17` disjoint `16`-row Pearl tiles -/

/--
Global row index within a `272`-row workgroup strip (`8` M-threads × `34` rows/thread):
- XMX rows (`slot < 32`): thread `tm < 8` owns rows `tm * 32 + slot` (covers `[0, 256)` = 16 tiles).
- XVE rows (`32 ≤ slot < 34`): thread `tm < 8` owns rows `256 + tm * 2 + (slot - 32)` (covers `[256, 272)` = 17th tile).
-/
def dualRowIndex (tm slot : Nat) : Nat :=
  if slot < 32 then tm * 32 + slot else 256 + tm * 2 + (slot - 32)

/-- Inverse mapping from row `r < 272` to `(tm, slot)` in `[0, 8) × [0, 34)`. -/
def dualRowInverse (r : Nat) : Nat × Nat :=
  if r < 256 then (r / 32, r % 32) else ((r - 256) / 2, 32 + (r - 256) % 2)

theorem dualRowIndex_lt_272 (tm slot : Nat) (htm : tm < 8) (hs : slot < 34) :
    dualRowIndex tm slot < 272 := by
  unfold dualRowIndex
  split <;> omega

theorem dualRow_left_inv (tm slot : Nat) (htm : tm < 8) (hs : slot < 34) :
    dualRowInverse (dualRowIndex tm slot) = (tm, slot) := by
  unfold dualRowIndex dualRowInverse
  split
  · have : tm * 32 + slot < 256 := by omega
    simp [this]
    omega
  · have : ¬ (256 + tm * 2 + (slot - 32) < 256) := by omega
    simp [this]
    omega

theorem dualRow_right_inv (r : Nat) (hr : r < 272) :
    let p := dualRowInverse r
    p.1 < 8 ∧ p.2 < 34 ∧ dualRowIndex p.1 p.2 = r := by
  unfold dualRowInverse dualRowIndex
  by_cases h : r < 256
  · simp only [h, ↓reduceIte]
    have hmod : r % 32 < 32 := by omega
    simp only [hmod, ↓reduceIte]
    omega
  · simp only [h, ↓reduceIte]
    have hnot : ¬ (32 + (r - 256) % 2 < 32) := by omega
    simp only [hnot, ↓reduceIte]
    omega

/-- `272 = 17 * 16`, so the `272`-row strip tiles cleanly into `17` Pearl `16×16` tile rows. -/
theorem dual_strip_tiles_exact : 8 * 34 = 17 * 16 := by decide

/-! ## 4. Exactness of biased-u8 SWAR Strassen sums and differences on `[-63, 63]` -/

theorem swar_add_no_carry (a b : Int) (ha1 : -63 ≤ a) (ha2 : a ≤ 63)
    (hb1 : -63 ≤ b) (hb2 : b ≤ 63) :
    2 ≤ (a + 64) + (b + 64) ∧ (a + 64) + (b + 64) ≤ 254 := by
  omega

theorem swar_sub_no_borrow (a b : Int) (ha1 : -63 ≤ a) (ha2 : a ≤ 63)
    (hb1 : -63 ≤ b) (hb2 : b ≤ 63) :
    2 ≤ (a + 64 + 128) - (b + 64) ∧ (a + 64 + 128) - (b + 64) ≤ 254 := by
  omega

/-- Adding `0x80` and XORing `0x80` are identical on `BitVec 8`. -/
theorem add_0x80_eq_xor_0x80 : ∀ x : BitVec 8, x + 0x80#8 = x ^^^ 0x80#8 := by
  decide

theorem swar_add_bits_exact (a b : BitVec 8) :
    ((a + 64#8) + (b + 64#8)) ^^^ 0x80#8 = a + b := by
  rw [← add_0x80_eq_xor_0x80]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add]
  have ha : a.toNat < 256 := a.isLt
  have hb : b.toNat < 256 := b.isLt
  change (((a.toNat + 64) % 256 + (b.toNat + 64) % 256) % 256 + 128) % 256 =
    (a.toNat + b.toNat) % 256
  omega

theorem swar_sub_bits_exact (a b : BitVec 8) :
    (((a + 64#8) + 0x80#8) - (b + 64#8)) ^^^ 0x80#8 = a - b := by
  rw [← add_0x80_eq_xor_0x80]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_sub]
  have ha : a.toNat < 256 := a.isLt
  have hb : b.toNat < 256 := b.isLt
  change ((256 - (b.toNat + 64) % 256 + ((a.toNat + 64) % 256 + 128) % 256) % 256 + 128) % 256 =
    (256 - b.toNat + a.toNat) % 256
  omega

theorem swar_add_signed_exact (a b : BitVec 8)
    (ha : -63 ≤ a.toInt ∧ a.toInt ≤ 63) (hb : -63 ≤ b.toInt ∧ b.toInt ≤ 63) :
    (((a + 64#8) + (b + 64#8)) ^^^ 0x80#8).toInt = a.toInt + b.toInt := by
  rw [swar_add_bits_exact, BitVec.toInt_add]
  exact Int.bmod_eq_of_le (by omega) (by omega)

theorem swar_sub_signed_exact (a b : BitVec 8)
    (ha : -63 ≤ a.toInt ∧ a.toInt ≤ 63) (hb : -63 ≤ b.toInt ∧ b.toInt ≤ 63) :
    ((((a + 64#8) + 0x80#8) - (b + 64#8)) ^^^ 0x80#8).toInt = a.toInt - b.toInt := by
  rw [swar_sub_bits_exact, BitVec.toInt_sub]
  exact Int.bmod_eq_of_le (by omega) (by omega)

#print axioms coop_fold_equiv
#print axioms bSrc1_matches_dp4a_zero_transpose
#print axioms dualRow_right_inv
#print axioms swar_add_signed_exact
#print axioms swar_sub_signed_exact

end DualIssueXe2
