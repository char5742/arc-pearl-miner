import Std

/-!
Pearl K = 4096, r = 128, 8 independent tiles per Xe2 thread.
The input is arbitrary. No distributional property of the matrix, hash
or winning target is assumed. A word is a physical 32-bit XOR.
-/
namespace Xe2Fold

abbrev Word := BitVec 32
abbrev Trace := Nat → Nat → Word

def mix (old x : Word) := old.rotateLeft 13 ^^^ x

/-- Specification from compute_jackpot. A given slot changes once every 16 milestones. -/
def reference (x : Trace) (tile w : Nat) : Nat → Word
  | 0 => 0
  | n + 1 =>
    let prior := reference x tile w n
    if n % 16 = w then mix prior (x n tile) else prior

theorem firstBlock (x : Trace) (tile w n : Nat) (hn : n ≤ 16) :
    reference x tile w n = if w < n then x w tile else 0 := by
  induction n with
  | zero => simp [reference]
  | succ n ih =>
    rw [reference, ih (by omega), Nat.mod_eq_of_lt (show n < 16 by omega)]
    by_cases h : n = w
    · subst w
      simp [mix]
    · simp [h, show w < n + 1 ↔ w < n by omega]

theorem secondBlock (x : Trace) (tile w n : Nat) (hw : w < 16) (hn : n ≤ 16) :
    reference x tile w (16 + n) =
      if w < n then mix (x w tile) (x (16 + w) tile) else x w tile := by
  induction n with
  | zero => simp [firstBlock x tile w 16 (by decide), hw]
  | succ n ih =>
    rw [← Nat.add_assoc, reference, ih (by omega),
      show (16 + n) % 16 = n by omega]
    by_cases h : n = w
    · subst w
      simp
    · simp [h, show w < n + 1 ↔ w < n by omega]

/-- Indirect address in dwords relative to a 16-GRF allocation. -/
def offset (slot lane : Nat) := 8 * slot + lane

theorem bounded (m i : Nat) (hm : m < 32) (hi : i < 8) :
    4 * offset m i + 4 ≤ 16 * 64 := by
  unfold offset
  omega

theorem injective (m n i j : Nat) (hi : i < 8) (hj : j < 8)
    (h : offset m i = offset n j) : m = n ∧ i = j := by
  unfold offset at h
  omega

/-- Counter m+1 on the delayed path, counter m on the immediate path. -/
theorem slot (m : Nat) (hm : m < 32) :
    (m + 1 + 31) % 32 = m ∧ m % 32 = m := by omega

/-- Each element of the bank starts with arbitrary data, including a
    speculative slot-31 write from a branch-free first iteration. -/
def bank (x : Trace) (init : Nat → Word) : Nat → Nat → Word
  | 0, a => init a
  | n + 1, a =>
    if a / 8 = (n + 1 + 31) % 32 then x n (a % 8) else bank x init n a

theorem written (x : Trace) (init : Nat → Word) (m i n : Nat)
    (hi : i < 8) (hm : m < n) (hn : n ≤ 32) :
    bank x init n (offset m i) = x m i := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [bank, (slot n (by omega)).1,
      show offset m i / 8 = m by unfold offset; omega,
      show offset m i % 8 = i by unfold offset; omega]
    split
    · congr 1
      omega
    · exact ih (by omega) (by omega)

/-- P[w / 2].ud(8 * (w % 2) + i) is the paired BLAKE3 source. -/
def paired (w i : Nat) := 16 * (w / 2) + 8 * (w % 2) + i

def emitted (x : Trace) (init : Nat → Word) (i w : Nat) :=
  let r := bank x init 32
  mix (r (paired w i)) (r (8 * 16 + paired w i))

theorem exactFold (x : Trace) (init : Nat → Word) (i w : Nat)
    (hi : i < 8) (hw : w < 16) :
    emitted x init i w = reference x i w 32 := by
  dsimp only [emitted]
  rw [show 8 * 16 + paired w i = offset (16 + w) i by unfold paired offset; omega,
      show paired w i = offset w i by unfold paired offset; omega,
      written x init w i 32 hi (by omega) (by decide),
      written x init (16 + w) i 32 hi (by omega) (by decide)]
  exact ((secondBlock x i w 16 hw (by decide)).trans (ite_eq_left hw)).symm

#print axioms exactFold
#print axioms injective
#print axioms bounded
end Xe2Fold
