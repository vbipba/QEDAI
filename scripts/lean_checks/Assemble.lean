import Mathlib

/-! The two ways sketch-and-prove closes a gap with its verified lemma
(`backend/src/steps/sketch_prove.py`, `gap_filling`):
`exact qedai_hole_k <explicit binders>` for a plain statement, and
`apply (qedai_hole_k <binders>) <;> assumption` when the statement binds a `let`
(a `set` variable of the sketch) and the hypotheses after it are arrows.
Run inside a Lake project with Mathlib: `lake env lean scripts/lean_checks/Assemble.lean`.
Expected: no `error:` line, exit code 0. -/

theorem qedai_hole_1 (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) :
  let T := E.erase p
  T ⊆ E → T.card + 1 = E.card := by
  intro T h2
  simp only [T]
  exact Finset.card_erase_add_one hp

theorem qedai_hole_3 (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) (B : Finset ℕ) (hB : B ⊆ E) : B.card ≤ E.card :=
  Finset.card_le_card hB

theorem demo_apply (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) : (E.erase p).card < E.card := by
  set T := E.erase p with hT
  have h2 : T ⊆ E := Finset.erase_subset p E
  have h1 : T.card + 1 = E.card := by
    (
      apply (qedai_hole_1 E p hp) <;> assumption
    )
  omega

theorem demo_exact (E : Finset ℕ) (p : ℕ) (hp : p ∈ E) (B : Finset ℕ) (hB : B ⊆ E) : B.card ≤ E.card ∧ True := by
  have h1 : B.card ≤ E.card := (by
      exact qedai_hole_3 E p hp B hB
    )
  exact ⟨h1, trivial⟩
