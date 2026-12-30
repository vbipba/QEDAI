import Mathlib

/-! How `extract_goal` prints a `set` variable of the context (sketch-and-prove gaps).
Run inside a Lake project with Mathlib: `lake env lean scripts/lean_checks/Extract.lean`.
Expected: one `theorem qedai_hole_1 … := sorry` info line showing `T` as a `let`
in the type (Lean 4.34) or as a binder with a default value. -/

theorem demo (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) : (E.erase p).card < E.card := by
  set T := E.erase p with hT
  have h2 : T ⊆ E := Finset.erase_subset p E
  have h1 : T.card + 1 = E.card := by
    extract_goal using qedai_hole_1
    sorry
  omega
