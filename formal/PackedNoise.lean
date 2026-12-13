import Std

/- The fast OpenCL path uses four unsigned byte lanes in one 32-bit word.
   Its input bytes are (digest & 63) - 16, including negative values stored
   modulo 256. Each branch below describes one output dword. -/
namespace PackedNoise

abbrev Byte := BitVec 8

def pack (a b c d : Byte) : BitVec 32 := d ++ c ++ b ++ a

def prepared (a b c d : Byte) :=
  pack (a - 16) (b - 16) (c - 16) (d - 16) ^^^ 0x80808080#32

theorem unpack {n : Nat} (x : BitVec n) (y : Byte) :
    (x ++ y).toNat = x.toNat * 256 + y.toNat := by
  rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt y.isLt, Nat.shiftLeft_eq]

set_option maxRecDepth 2048 in
theorem bias : ∀ a : Byte, a < 64 → ((a - 16) ^^^ 128).toNat = a.toNat + 112 := by
  decide +kernel

theorem scalar (x y : Byte) (hx : x < 64) (hy : y < 64) :
    (64 + x - y).toNat = 64 + x.toNat - y.toNat := by
  change x.toNat < 64 at hx
  change y.toNat < 64 at hy
  rw [BitVec.toNat_sub, BitVec.toNat_add, show (64 : Byte).toNat = 64 by rfl]
  omega

theorem normalize (a b c d : Byte) :
    prepared a b c d =
    pack ((a - 16) ^^^ 128) ((b - 16) ^^^ 128) ((c - 16) ^^^ 128) ((d - 16) ^^^ 128) := by
  unfold prepared
  rw [show 0x80808080#32 = pack 128 128 128 128 by rfl]
  unfold pack
  rw [BitVec.xor_append (w := 24) (v := 8), BitVec.xor_append, BitVec.xor_append]

theorem expandFour (a b c d e f g h : Byte)
    (ha : a < 64) (hb : b < 64) (hc : c < 64) (hd : d < 64)
    (he : e < 64) (hf : f < 64) (hg : g < 64) (hh : h < 64) :
    prepared a b c d - prepared e f g h + 0x40404040#32 =
    pack (64 + a - e) (64 + b - f) (64 + c - g) (64 + d - h) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_add, BitVec.toNat_sub]
  rw [normalize, normalize, show (0x40404040#32).toNat = 1077952576 by rfl]
  simp only [pack, unpack, bias _ ha, bias _ hb, bias _ hc, bias _ hd,
    bias _ he, bias _ hf, bias _ hg, bias _ hh,
    scalar a e ha he, scalar b f hb hf, scalar c g hc hg, scalar d h hd hh]
  simp only [BitVec.lt_def, show (64 : Byte).toNat = 64 by rfl] at ha hb hc hd he hf hg hh
  omega

theorem unsignedRange (a b : Byte) (ha : a < 64) (hb : b < 64) :
    1 ≤ 64 + a - b ∧ 64 + a - b ≤ 127 := by
  have := scalar a b ha hb
  change a.toNat < 64 at ha
  change b.toNat < 64 at hb
  change 1 ≤ (64 + a - b).toNat ∧ (64 + a - b).toNat ≤ 127
  omega

-- OpenCL byte swizzle s048c159d26ae37bf selects row i%4, column i/4.
def swizzle (i : Nat) := 4 * (i % 4) + i / 4

theorem transpose (i : Nat) (hi : i < 16) :
    swizzle i < 16 ∧ swizzle (swizzle i) = i := by
  unfold swizzle
  omega

-- Inverse layouts. t is a 32-wide k tile, g a quartet within that tile.
-- Each original row and k quartet has an in-range writer that selects
-- the correct noise row, pair index and packed destination.
def aWriter (r t g : Nat) := t * 64 + r / 16 * 32 + g * 4 + r % 16 / 4
def aRow (w i : Nat) := ((w % 4) + w / 32 % 2 * 4) * 4 + i
def aGroup (w : Nat) := (w / 4 % 8) + w / 64 * 8

theorem distinctA (w v i j : Nat) (hi : i < 4) (hj : j < 4)
    (h : 4*w + i = 4*v + j) : w = v ∧ i = j := by omega

theorem packedA (r t g : Nat) (hr : r < 32) (ht : t < 4) (hg : g < 8) :
    let w := aWriter r t g
    w < 256 ∧ aRow w (r % 4) = r ∧ aGroup w = t * 8 + g ∧
    4 * w + r % 4 = 256 * t + r / 16 * 128 + g * 16 + r % 16 := by
  dsimp only [aWriter, aRow, aGroup]
  omega

def bWriter (c t g : Nat) := t * 128 + c % 16 * 8 + g
def bCol (w i : Nat) := w / 8 % 16 + i * 16
def bGroup (w : Nat) := w / 128 * 8 + w % 8
def bAddr (w i : Nat) := w % 128 + w / 128 * 512 + i * 128

theorem packedB (c t g : Nat) (hc : c < 64) (ht : t < 2) (hg : g < 8) :
    let w := bWriter c t g
    w < 256 ∧ c / 16 < 4 ∧ bCol w (c / 16) = c ∧ bGroup w = t * 8 + g ∧
    bAddr w (c / 16) = 512 * t + c * 8 + g := by
  dsimp only [bWriter, bCol, bGroup, bAddr]
  omega

theorem distinctB (w v i j : Nat) (hw : w < 256) (hv : v < 256)
    (hi : i < 4) (hj : j < 4) (h : bAddr w i = bAddr v j) : w = v ∧ i = j := by
  unfold bAddr at h
  omega

#print axioms expandFour
#print axioms unsignedRange
#print axioms transpose
#print axioms packedA
#print axioms packedB
#print axioms distinctA
#print axioms distinctB
end PackedNoise
