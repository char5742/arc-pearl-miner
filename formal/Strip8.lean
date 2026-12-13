import Std

/- Xe2 work-group walk. M = 2^k rows, N = 8*s columns. Directions alternate
   between strips. The same involution is its own inverse. -/
namespace Strip8

def flip (k strip row : Nat) : Nat :=
  if strip % 2 = 1 then row ^^^ (2^k - 1) else row

theorem involution (k strip row : Nat) : flip k strip (flip k strip row) = row := by
  unfold flip
  split <;> simp [Nat.xor_assoc]

theorem within (k strip row : Nat) (h : row < 2^k) : flip k strip row < 2^k := by
  unfold flip
  split
  · exact Nat.xor_lt_two_pow h (by have := Nat.two_pow_pos k; omega)
  · exact h

def walk (k g : Nat) : Nat × Nat :=
  let strip := g / 8 / 2^k
  (flip k strip (g / 8 % 2^k), 8 * strip + g % 8)

def index (k row col : Nat) :=
  8 * (flip k (col / 8) row + 2^k * (col / 8)) + col % 8

-- The actual nGEN instructions assemble the column from two disjoint
-- bit fields. No high bits are dropped for a 32-bit group ID.
theorem highField (x : Nat) (hx : x < 2^32) :
    (x &&& 0xfffffff8) = 8 * (x / 8) := by
  have hi : (x &&& 0xfffffff8) / 8 = x / 8 := by
    rw [Nat.and_div_two_pow (n := 3)]
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 29) (by omega)
  have lo : (x &&& 0xfffffff8) % 8 = 0 := by
    rw [Nat.and_mod_two_pow (n := 3)]
    exact Nat.and_zero _
  omega

theorem colBits (k g : Nat) (hg : g < 2^32) :
    ((g >>> k) &&& 0xfffffff8 ||| (g &&& 7)) = (walk k g).2 := by
  have low : (g &&& 7) = g % 8 := Nat.and_two_pow_sub_one_eq_mod g 3
  rw [Nat.shiftRight_eq_div_pow, highField _ (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hg), low]
  have join := Nat.two_pow_add_eq_or_of_lt (i := 3) (show g % 8 < 8 by omega) (g / 2^k / 8)
  dsimp only [walk]
  rw [← join, Nat.div_div_eq_div_mul, Nat.mul_comm (2^k), ← Nat.div_div_eq_div_mul]

theorem rowBits (k g : Nat) :
    ((g >>> 3) &&& (2^k - 1)) = g / 8 % 2^k := by
  rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod]

theorem directionBit (k g : Nat) :
    ((walk k g).2 &&& 8) ≠ 0 ↔ (g / 8 / 2^k) % 2 = 1 := by
  let n := (walk k g).2
  have hi : (n &&& 8) / 8 = n / 8 % 2 := by
    rw [Nat.and_div_two_pow (n := 3)]
    exact Nat.and_one_is_mod _
  have lo : (n &&& 8) % 8 = 0 := by
    rw [Nat.and_mod_two_pow (n := 3)]
    exact Nat.and_zero _
  have ndef : n = 8 * (g / 8 / 2^k) + g % 8 := rfl
  change n &&& 8 ≠ 0 ↔ _
  omega

theorem recover (k g : Nat) : index k (walk k g).1 (walk k g).2 = g := by
  dsimp only [index, walk]
  rw [show (8 * (g / 8 / 2^k) + g % 8) / 8 = g / 8 / 2^k by omega,
      involution, Nat.mod_add_div]
  omega

theorem cover (k row col : Nat) (h : row < 2^k) :
    walk k (index k row col) = (row, col) := by
  let q := flip k (col / 8) row + 2^k * (col / 8)
  have valid := within k (col / 8) row h
  have qdiv : q / 2^k = col / 8 := by
    unfold q
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos k), Nat.div_eq_of_lt valid, Nat.zero_add]
  have qmod : q % 2^k = flip k (col / 8) row := by
    unfold q
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt valid]
  dsimp only [walk]
  rw [show index k row col / 8 = q by change (8*q + col%8)/8 = q; omega,
      qdiv, qmod, involution]
  congr 1
  change 8 * (col/8) + (8*q + col%8) % 8 = col
  omega

theorem inGrid (k s g : Nat) (h : g < s * 2^k * 8) :
    (walk k g).1 < 2^k ∧ (walk k g).2 < 8*s := by
  have hq : g / 8 / 2^k < s := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos k), Nat.div_lt_iff_lt_mul (by decide)]
    exact h
  exact ⟨within k _ _ (Nat.mod_lt _ (Nat.two_pow_pos k)), by dsimp [walk]; omega⟩

theorem indexBound (k s row col : Nat) (hr : row < 2^k) (hc : col < 8*s) :
    index k row col < s * 2^k * 8 := by
  have h := within k (col / 8) row hr
  have hq : col / 8 + 1 ≤ s := by omega
  have hmul := Nat.mul_le_mul_right (2^k) hq
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (col / 8)] at hmul
  unfold index
  omega

theorem unique (k x y : Nat) (h : walk k x = walk k y) : x = y := by
  exact (recover k x).symm.trans ((congrArg (fun p => index k p.1 p.2) h).trans (recover k y))

#print axioms cover
#print axioms unique
#print axioms inGrid
#print axioms colBits
#print axioms rowBits
#print axioms directionBit
#print axioms indexBound
end Strip8

/- Compare the five panel sizes in arc_panels.hpp. Times are in
   microseconds. D = marginal dispatch time × job interval, both measured
   in microseconds. Clear the positive denominators in d/t + 1.5*t/H.
   This proves the discrete decision given the model, not the timing model. -/
namespace PanelChoice

def numerator (d t : Nat) := 2 * d + 3 * t * t

def choose (d : Nat) :=
  if d ≤ 3 * 12250 ^ 2 then 12250
  else if d ≤ 3 * 24500 ^ 2 then 24500
  else if d ≤ 3 * 49000 ^ 2 then 49000
  else if d ≤ 3 * 98000 ^ 2 then 98000
  else 196000

theorem minimum (d t : Nat)
    (allowed : t = 12250 ∨ t = 24500 ∨ t = 49000 ∨ t = 98000 ∨ t = 196000) :
    numerator d (choose d) * t ≤ numerator d t * choose d := by
  unfold choose
  repeat' first | split | rcases allowed with rfl | allowed
  all_goals unfold numerator
  all_goals omega

#print axioms minimum
end PanelChoice
