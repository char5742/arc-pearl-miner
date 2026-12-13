import Std

/-!
An upper bound on independent dot-product updates using at most two
Xe2 DPAS steps. This proof uses rational vectors and finite sums only.
The scalar witness in the Rust example does not need an exact inverse.

Start at `scaledLimit` for the inequality checked by xe2_budget.rs.
`oneMore` charges at most 1 per unrestricted outer product, and
`narrowBound` charges at most 1/2 per centered four-bit product.
-/
namespace TwoDpas

abbrev V (n : Nat) := Fin n → Rat
abbrev Factors (n : Nat) := List (V n × V n)
variable {n : Nat}

def total (f : V n) := ((List.finRange n).map f).sum
def lin (x : V n) (k : Rat) (y : V n) : V n := fun i => x i + k * y i
def dot (x y : V n) := total fun i => x i * y i
def unit (i : Fin n) : V n := fun j => if j = i then 1 else 0

theorem sq (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have := Rat.mul_nonneg h' h'
    grind

theorem totalLin (x : V n) (k : Rat) (y : V n) :
    total (fun i => x i + k * y i) = total x + k * total y := by
  unfold total
  induction List.finRange n with
  | nil => simp; grind
  | cons i is ih => simp only [List.map_cons, List.sum_cons]; grind

theorem totalLe {x y : V n} (h : ∀ i, x i ≤ y i) : total x ≤ total y := by
  unfold total
  induction List.finRange n with
  | nil => simp
  | cons i is ih => simp only [List.map_cons, List.sum_cons]; grind

theorem comm (x y : V n) : dot x y = dot y x := by
  unfold dot
  congr 1
  funext i
  grind

theorem right (x y z : V n) (k : Rat) :
    dot x (lin y k z) = dot x y + k * dot x z := by
  unfold dot
  rw [← totalLin]
  congr 1
  funext i
  simp only [lin]
  grind

theorem left (x y z : V n) (k : Rat) :
    dot (lin x k y) z = dot x z + k * dot y z := by
  rw [comm, right, comm z, comm z]

@[simp] theorem dotZero (x : V n) : dot x (fun _ => 0) = 0 := by
  simp [dot, total]
  induction List.finRange n with
  | nil => rfl
  | cons i is ih => simp only [List.map_cons, List.sum_cons]; grind

theorem nonneg (x : V n) : 0 ≤ dot x x := by
  rw [← dotZero x]
  exact totalLe (fun i => by simpa using sq (x i))

@[simp] theorem pick (i : Fin n) (x : V n) : dot (unit i) x = x i := by
  have aux (is : List (Fin n)) (hd : is.Nodup) :
      (is.map (fun j => unit i j * x j)).sum = if i ∈ is then x i else 0 := by
    induction is with
    | nil => simp
    | cons j js ih =>
      rw [List.nodup_cons] at hd
      rw [List.map_cons, List.sum_cons, ih hd.2]
      by_cases h : j = i
      · subst j
        simp [unit, hd.1]; grind
      · simp [unit, h, Ne.symm h]; grind
  unfold dot total
  rw [aux _ (List.nodup_finRange n), ite_eq_left (List.mem_finRange i)]

theorem separate (x y : V n) (h : ∀ z, dot z x = dot z y) : x = y := by
  funext i
  simpa using h (unit i)

theorem positive (x : V n) (h : x ≠ fun _ => 0) : 0 < dot x x := by
  have nz : ∃ i, x i ≠ 0 := by
    apply Classical.byContradiction
    intro he
    apply h
    funext i
    exact Classical.byContradiction fun hi => he ⟨i, hi⟩
  obtain ⟨i, hi⟩ := nz
  have hh := nonneg (lin x (-x i) (unit i))
  rw [left, right, right, comm x (unit i), pick, pick, show unit i i = 1 by simp [unit]] at hh
  have hn := sq (x i)
  have hx : x i * x i ≠ 0 := by grind
  grind

-- Each pair contributes the outer product u vᵀ.
def act : Factors n → V n → V n
  | [], _ => fun _ => 0
  | (u,v)::cs, x => lin (act cs x) (dot v x) u

theorem actLin (cs : Factors n) (x y : V n) (t : Rat) :
    act cs (lin x t y) = lin (act cs x) t (act cs y) := by
  induction cs with
  | nil => funext i; simp [lin, act]; grind
  | cons uv cs ih =>
    obtain ⟨u,v⟩ := uv
    rw [act, right, ih, act, act]
    funext i
    simp only [lin]
    grind

def adj (cs : Factors n) := act (cs.map Prod.swap)

theorem adjoint (cs : Factors n) (x y : V n) : dot x (adj cs y) = dot (act cs x) y := by
  induction cs with
  | nil => rw [comm (act [] x)]; simp [adj,act]
  | cons uv cs ih =>
    obtain ⟨u,v⟩ := uv
    change dot x (lin (adj cs y) (dot u y) v) = dot (lin (act cs x) (dot v x) u) y
    rw [right, left, ih, comm x v]
    grind

-- CᵀC + τ²I with τ=8192. Solve it over the rationals, one coordinate at a time.
def normal (cs : Factors n) (x : V n) := lin (adj cs (act cs x)) 67108864 x

theorem bilinear (cs : Factors n) (x y : V n) :
    dot x (normal cs y) = dot (act cs x) (act cs y) + 67108864 * dot x y := by
  rw [normal, right, adjoint]

theorem normalLin (cs : Factors n) (x y : V n) (t : Rat) :
    normal cs (lin x t y) = lin (normal cs x) t (normal cs y) := by
  apply separate
  intro z
  simp only [bilinear, right, actLin]
  grind

theorem solveOn (cs : Factors n) (is : List (Fin n)) (b : V n) :
    ∃ x : V n, (∀ i ∈ is, normal cs x i = b i) ∧ (∀ i, i ∉ is → x i = 0) := by
  induction is generalizing b with
  | nil => exact ⟨fun _ => 0, by simp, by simp⟩
  | cons j is ih =>
    obtain ⟨x, hx, sx⟩ := ih b
    by_cases hj : j ∈ is
    · exact ⟨x, by grind, by grind⟩
    obtain ⟨p, hp, sp⟩ := ih (normal cs (unit j))
    let z := lin (unit j) (-1) p
    have zn : z j = 1 := by simp [z, lin, unit, sp j hj]; grind
    have hz (i) (hi : i ∈ is) : normal cs z i = 0 := by
      unfold z
      rw [normalLin, lin, hp i hi]
      grind
    have sz (i) (hi : i ∉ j::is) : z i = 0 := by
      simp [z, lin, unit, show i ≠ j by grind, sp i (by grind)]
      grind
    have pivot : normal cs z j ≠ 0 := by
      intro h0
      have pos := positive z (by intro he; rw [he] at zn; exact (by decide : (0 : Rat) ≠ 1) zn)
      have bound := nonneg (act cs z)
      have van : dot z (normal cs z) = 0 := by
        rw [← dotZero z]
        unfold dot
        congr 1
        funext i
        by_cases hi : i ∈ j::is
        · have : normal cs z i = 0 := by grind
          rw [this]
        · rw [sz i hi]; grind
      rw [bilinear] at van
      grind
    let t := (b j - normal cs x j) / normal cs z j
    refine ⟨lin x t z, ?_, ?_⟩
    · intro i hi
      rw [normalLin, lin]
      rcases List.mem_cons.mp hi with h | h
      · subst i
        unfold t
        rw [Rat.div_mul_cancel pivot]
        grind
      · rw [hx i h, hz i h]
        grind
    · intro i hi
      rw [lin, sx i (by grind), sz i hi]
      grind

theorem solve (cs : Factors n) (b : V n) : ∃ x, normal cs x = b := by
  obtain ⟨x, h, _⟩ := solveOn cs (List.finRange n) b
  exact ⟨x, funext fun i => h i (List.mem_finRange i)⟩

-- The score is n - ‖I-CX‖²_F - τ²‖X‖²_F, summed by columns.
def gain (cs : Factors n) (x : V n) (i : Fin n) : Rat :=
  2 * act cs x i - dot (act cs x) (act cs x) - 67108864 * dot x x

def score (cs : Factors n) (x : Fin n → V n) :=
  total fun i => gain cs (x i) i

theorem residual (cs : Factors n) (x : V n) (i : Fin n) :
    let e := lin (unit i) (-1) (act cs x)
    gain cs x i = 1 - dot e e - 67108864 * dot x x := by
  dsimp only [gain]
  rw [left, right, right, comm (act cs x) (unit i), pick, pick]
  simp only [unit, ↓reduceIte]
  grind

theorem gainBound (cs : Factors n) (x y : V n) (i : Fin n)
    (h : normal cs y = adj cs (unit i)) : gain cs x i ≤ act cs y i := by
  have eq (v : V n) : dot v (normal cs y) = act cs v i := by
    rw [h, adjoint, comm, pick]
  have l : 0 ≤ dot (lin x (-1) y) (normal cs (lin x (-1) y)) := by
    rw [bilinear]
    have := nonneg (act cs (lin x (-1) y))
    have := nonneg (lin x (-1) y)
    grind
  have sym : dot y (normal cs x) = dot x (normal cs y) := by
    rw [bilinear, bilinear, comm y x, comm (act cs y) (act cs x)]
  rw [normalLin, left, right, right, sym, eq x, eq y, bilinear] at l
  unfold gain
  grind

theorem narrowContribution (cs : Factors n) (a b z : V n)
    (h : normal cs z = b) (small : dot a a + dot b b ≤ 16384) :
    dot a (act cs z) ≤ 1/2 := by
  have h₀ := bilinear cs z z
  rw [h, comm z b] at h₀
  have h₁ := nonneg (lin b (-134217728) z)
  have h₂ := nonneg (lin a (-16384) (act cs z))
  rw [left, right, right, comm z b] at h₁
  rw [left, right, right, comm (act cs z) a] at h₂
  grind

def Small (ps : Factors n) :=
  ∀ p ∈ ps, dot p.1 p.1 + dot p.2 p.2 ≤ 16384

theorem narrowSum (cs ps : Factors n) (y : Fin n → V n)
    (h : ∀ i, normal cs (y i) = adj cs (unit i)) (hs : Small ps) :
    2 * total (fun i => act ps (y i) i) ≤ (ps.length : Rat) := by
  induction ps with
  | nil =>
    have hz := dotZero (fun _ : Fin n => (0 : Rat))
    simp only [dot, Rat.zero_mul] at hz
    simp only [act, hz, List.length_nil]
    grind
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    have old := ih (by intro v hv; exact hs v (List.mem_cons_of_mem _ hv))
    obtain ⟨z, hz⟩ := solve cs b
    have new := narrowContribution cs a b z hz (hs (a,b) (by simp))
    have eq (i) : dot b (y i) = act cs z i := by
      rw [← hz, comm, bilinear, comm (act cs (y i)) (act cs z), comm (y i) z,
          ← bilinear, h, adjoint, comm, pick]
    have val : total (fun i => act ((a,b)::ps) (y i) i) =
        total (fun i => act ps (y i) i) + 1 * dot a (act cs z) := by
      unfold dot
      rw [← totalLin]
      congr 1
      funext i
      rw [act, lin, eq]
      grind
    rw [val, List.length_cons]
    grind

theorem narrowBound (ps : Factors n) (hs : Small ps) (x : Fin n → V n) :
    2 * score ps x ≤ (ps.length : Rat) := by
  let y := fun i => Classical.choose (solve ps (adj ps (unit i)))
  have h (i) := Classical.choose_spec (solve ps (adj ps (unit i)))
  have ub := narrowSum ps ps y h hs
  have hle : score ps x ≤ total (fun i => act ps (y i) i) :=
    totalLe fun i => gainBound ps (x i) (y i) i (h i)
  grind

-- Remove an unrestricted term by projecting its output direction away.
-- The remaining input factors are untouched, output norms can only shrink.
def coef (u a : V n) : Rat := -(dot u a) * (dot u u)⁻¹
def project (u a : V n) := lin a (coef u a) u
def dropDir (u : V n) (cs : Factors n) : Factors n :=
  cs.map fun p => (project u p.1, p.2)

theorem orthogonal (u a : V n) (hu : 0 < dot u u) : dot u (project u a) = 0 := by
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt hu)
  rw [project, right, coef]
  grind

theorem contract (u a : V n) (hu : 0 < dot u u) :
    dot (project u a) (project u a) ≤ dot a a := by
  have eq : dot (project u a) (project u a) = dot a (project u a) := by
    conv => lhs; arg 1; unfold project
    rw [left, orthogonal u a hu]
    grind
  have h := nonneg (lin a (-1) (project u a))
  rw [left, right, right, comm (project u a) a, eq] at h
  grind

theorem preserve (u : V n) (ps : Factors n) (hu : 0 < dot u u)
    (h : Small ps) : Small (dropDir u ps) := by
  intro p hp
  obtain ⟨⟨a,b⟩, hab, rfl⟩ := List.mem_map.mp hp
  have hs : dot a a + dot b b ≤ 16384 := h (a,b) hab
  have := contract u a hu
  change dot (project u a) (project u a) + dot b b ≤ 16384
  grind

theorem actProj (u : V n) (cs : Factors n) (x : V n) :
    act (dropDir u cs) x = project u (act cs x) := by
  induction cs with
  | nil =>
    funext i
    simp [dropDir, act, project, coef, lin]
    grind
  | cons p cs ih =>
    obtain ⟨a,b⟩ := p
    change lin (act (dropDir u cs) x) (dot b x) (project u a) = project u (lin (act cs x) (dot b x) a)
    rw [ih]
    funext i
    simp only [project, coef, right, lin]
    grind

theorem payDirection (cs : Factors n) (u v : V n) (hu : 0 < dot u u) (x : V n) (i : Fin n) :
    dot u u * gain ((u,v)::cs) x i ≤ u i * u i + dot u u * gain (dropDir u cs) x i := by
  let y := act (dropDir u cs) x
  let t := dot v x - coef u (act cs x)
  have h1 : act ((u,v)::cs) x = lin y t u := by
    funext j
    unfold y t
    rw [actProj, act, project, lin, lin, lin]
    grind
  have h2 : dot u y = 0 := by
    unfold y
    rw [actProj, orthogonal u _ hu]
  have gap := sq (u i - t * dot u u)
  simp only [gain, h1, left, right, comm y u, h2, lin]
  grind

theorem oneMore (cs : Factors n) (u v : V n) (hu : 0 < dot u u) (x : Fin n → V n) :
    score ((u,v)::cs) x ≤ score (dropDir u cs) x + 1 := by
  have h := totalLe (fun i => payDirection cs u v hu (x i) i)
  rw [totalLin] at h
  have zero : total (fun _ : Fin n => (0 : Rat)) = 0 := by
    simpa [dot] using dotZero (fun _ : Fin n => (0 : Rat))
  have scale (f : V n) : total (fun i => dot u u * f i) = dot u u * total f := by
    have t := totalLin (fun _ : Fin n => (0 : Rat)) (dot u u) f
    simpa only [zero, Rat.zero_add] using t
  rw [scale] at h
  apply Rat.le_of_mul_le_mul_left _ hu
  unfold score
  change _ ≤ dot u u + _ at h
  grind

theorem budget (large small : Factors n) (hs : Small small) (x : Fin n → V n) :
    2 * score (large ++ small) x ≤ 2 * (large.length : Rat) + (small.length : Rat) := by
  match large with
  | [] =>
    simp only [List.nil_append, List.length_nil]
    have := narrowBound small hs x
    grind
  | p :: cs =>
    obtain ⟨u,v⟩ := p
    rw [List.cons_append, List.length_cons]
    by_cases hu : u = fun _ => 0
    · subst u
      have h : score (((fun _ => 0),v)::(cs ++ small)) x = score (cs ++ small) x := by
        have eq (z : V n) : act (((fun _ => 0),v)::(cs ++ small)) z = act (cs ++ small) z := by
          funext i
          rw [act, lin]
          grind
        simp only [score, gain, eq]
      rw [h]
      have := budget cs small hs x
      grind
    · have pos := positive u hu
      have add := oneMore (cs ++ small) u v pos x
      have old := budget (dropDir u cs) (dropDir u small) (preserve u small pos hs) x
      simp only [dropDir, List.map_append, List.length_map] at add old
      grind
termination_by large.length
decreasing_by all_goals simp [dropDir]

-- Unsigned [0,15] and signed [-8,7] both have radius 7.5. Shifting
-- each factor by its midpoint adds only row and column corrections.
def FourBit (v : V 128) := ∀ i, -15 ≤ 2*v i ∧ 2*v i ≤ 15

theorem center (a b m n : Rat) :
    a*b = (a-m)*(b-n) + a*n + (b-n) * m := by grind

theorem fourNorm (v : V 128) (h : FourBit v) : dot v v ≤ 7200 := by
  have one (i) : v i * v i ≤ (225/4 : Rat) := by
    obtain ⟨lo, hi⟩ := h i
    have := Rat.mul_nonneg (show 0 ≤ 15+2*v i by grind) (show 0 ≤ 15-2*v i by grind)
    grind
  have hsum := totalLe (x := fun i => v i * v i) (y := fun _ => 225/4) one
  have val : total (fun _ : Fin 128 => 225/4) = 7200 := by decide +kernel
  rw [val] at hsum
  exact hsum

theorem twoSteps (large small : Factors 128) (wide narrow : Nat)
    (steps : wide + narrow ≤ 2)
    (hl : large.length ≤ 2 + 32*wide) (hs : small.length ≤ 64*narrow)
    (bounds : ∀ p ∈ small, FourBit p.1 ∧ FourBit p.2) (x : Fin 128 → V 128) :
    score (large ++ small) x ≤ 66 := by
  have hc : Small small := by
    intro p hp
    have := fourNorm p.1 (bounds p hp).1
    have := fourNorm p.2 (bounds p hp).2
    grind
  have cardinality : 2 * large.length + small.length ≤ 132 := by omega
  have cast := Rat.natCast_le_natCast.mpr cardinality
  rw [Rat.natCast_add, Rat.natCast_mul] at cast
  change 2 * (large.length : Rat) + (small.length : Rat) ≤ 132 at cast
  have := budget large small hc x
  grind

-- The CPU checker multiplies through by Q². Columns of X are witnesses
-- only, so rounding errors in the solver cannot give a false exclusion.
def scaledScore (cs : Factors n) (x : Fin n → V n) (q : Rat) : Rat :=
  total fun i =>
    let e := fun j => q * unit i j - act cs (x i) j
    q*q - dot e e - 67108864 * dot (x i) (x i)

theorem scaleGain (cs : Factors n) (w : V n) (i : Fin n) (q : Rat) (hq : q ≠ 0) :
    let e := fun j => q * unit i j - act cs w j
    q*q - dot e e - 67108864 * dot w w =
      q*q * gain cs (lin (fun _ => 0) q⁻¹ w) i := by
  have az : act cs (fun _ => 0) = fun _ => 0 := by
    apply separate
    intro z
    rw [comm, ← adjoint, comm]
    simp
  have inv := Rat.mul_inv_cancel _ hq
  have z (v : V n) : dot (fun _ => 0) v = 0 := by rw [comm, dotZero]
  have he : (fun j => q * unit i j - act cs w j) =
      lin (lin (fun _ => 0) q (unit i)) (-1) (act cs w) := by
    funext j
    simp only [lin]
    grind
  dsimp only [gain]
  rw [he, actLin, az]
  simp only [left, right, dotZero, z, pick, comm (act cs w) (unit i), lin, unit, ↓reduceIte]
  grind

theorem scaledLimit (large small : Factors 128) (wide narrow : Nat)
    (steps : wide + narrow ≤ 2)
    (hl : large.length ≤ 2 + 32*wide) (hs : small.length ≤ 64*narrow)
    (bounds : ∀ p ∈ small, FourBit p.1 ∧ FourBit p.2)
    (x : Fin 128 → V 128) (q : Rat) (hq : q ≠ 0) :
    scaledScore (large ++ small) x q ≤ q*q * 66 := by
  let y := fun i => lin (fun _ => 0) q⁻¹ (x i)
  have h := twoSteps large small wide narrow steps hl hs bounds y
  have hz : total (fun _ : Fin 128 => (0 : Rat)) = 0 := by
    simpa [dot] using dotZero (fun _ : Fin 128 => (0 : Rat))
  have hscl : scaledScore (large ++ small) x q = q*q * score (large ++ small) y := by
    unfold scaledScore score
    have hh := totalLin (fun _ : Fin 128 => (0 : Rat)) (q*q)
      (fun i => gain (large ++ small) (y i) i)
    simp only [hz, Rat.zero_add] at hh
    rw [← hh]
    congr 1
    funext i
    exact scaleGain (large ++ small) (x i) i q hq
  rw [hscl]
  exact Rat.mul_le_mul_of_nonneg_left h (sq q)

-- Bounds on absolute values in the Rust checker, with |X[i,j]| ≤ 2^16.
theorem checkerWidths :
    let c := 128 * 63 * 63
    let q := (2 : Nat)^28
    let r := q + 128 * c * 2^16
    c < 2^31 ∧ r < 2^63 ∧
      128*q^2 + 128^2 * (r^2 + (8192 * 2^16)^2) < 2^127 := by
  decide +kernel

#print axioms scaledLimit
#print axioms center
#print axioms checkerWidths
end TwoDpas
