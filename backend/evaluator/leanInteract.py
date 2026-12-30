from lean_interact import LeanREPLConfig, LeanServer, Command

# 1. Setup the Lean 4 Server
config = LeanREPLConfig()
server = LeanServer(config)

def leanEval(lean_code : str):
    # 2. Define your Lean 4 code (with a deliberate error and a 'sorry')
   
    # 3. Execute the code
    response = server.run(Command(cmd=lean_code))

    # 4. Extract and count problems
    errors = [m for m in response.messages if m.severity == "error"]
    warnings = [m for m in response.messages if m.severity == "warning"]
    sorries = response.sorries

    print(f"Total Errors: {len(errors)}")
    print(f"Total Warnings: {len(warnings)}")
    print(f"Total Sorries: {len(sorries)}")

    # Sample output of a specific error message
    if errors:
        print(f"First Error: {errors[0].data}")

    return {"TotalErrors" : len(errors),
                "TotalWarnings" :len(warnings),
                "TotalSorries" : len(sorries),
                "ErrorDetails" : [e.data for e in errors]
                }

lean_code = """import Mathlib

open Classical

/-- A line in the plane is a set of points satisfying ax + by = c for some a, b, c with (a, b) ≠ (0, 0). -/
def is_line (l : Set (ℝ × ℝ)) : Prop :=
  ∃ a b c : ℝ, (a ≠ 0 ∨ b ≠ 0) ∧ l = {p | a * p.1 + b * p.2 = c}

/-- A line is sunny if it is not parallel to the x-axis, the y-axis, and the line x + y = 0. -/
def is_sunny (l : Set (ℝ × ℝ)) : Prop :=
  ∃ a b c : ℝ, (a ≠ 0 ∧ b ≠ 0 ∧ a ≠ b) ∧ l = {p | a * p.1 + b * p.2 = c}

/-- The set of points (a, b) where a and b are positive integers such that a + b ≤ n + 1. -/
def problem_points (n : ℕ) : Set (ℝ × ℝ) :=
  {p | ∃ a b : ℕ, 1 ≤ a ∧ 1 ≤ b ∧ a + b ≤ n + 1 ∧ p = (↑a, ↑b)}

/-- The theorem stating that for n ≥ 3, the possible values of k are 0, 1, ..., n - 2. -/
theorem sunny_lines_k_values (n : ℕ) (hn : 3 ≤ n) :
  {k : ℕ | ∃ L : Finset (Set (ℝ × ℝ)),
    L.card = n ∧
    (∀ l ∈ L, is_line l) ∧
    (∀ p ∈ problem_points n, ∃ l ∈ L, p ∈ l) ∧
    (L.filter is_sunny).card = k} = {k : ℕ | k ≤ n - 2} :=
sorry
"""
if __name__ == "__main__":
  leanEval(lean_code)
