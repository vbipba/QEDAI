from __future__ import annotations

import asyncio
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SERA = _load_module(
    "qedai_robust_sera_under_test",
    ROOT / "backend" / "src" / "steps" / "error_repair.py",
)


def proof_chain(chain_id: int, tactic: str, subgoals=(1,)):
    haves = []
    for subgoal_id in subgoals:
        haves.extend(
            (
                f"  have qedai_sg_{subgoal_id} : True := by",
                f"    {tactic}",
            )
        )
    source = "\n".join(
        (
            "import Mathlib",
            "theorem qedai_root : True := by",
            *haves,
            f"  exact qedai_sg_{subgoals[-1]}",
        )
    )
    return SimpleNamespace(
        chain_id=chain_id,
        subgoal_proof_indices={subgoal_id: 0 for subgoal_id in subgoals},
        complete_proof=source,
        proof_length=len(source.splitlines()),
        estimated_success_likelihood=0.8,
        composition_time=0.01,
        subgoal_count=len(subgoals),
        avg_candidate_confidence=0.8,
        objective_vector=(0.8,) * 9,
        prefix_verified=True,
        full_verified=True,
        lean_state_hash=f"state-{chain_id}",
        verification_calls=1,
        unresolved_goals=0,
        repair_distance=0.0,
        import_cost=1.0,
        repeated_error_penalty=0.0,
        tactic_signature=(tactic,),
        structured_failures=[],
    )


def candidate(tactic: str, confidence: float = 0.8):
    return SimpleNamespace(
        verified=True,
        tactics=[tactic],
        proof_script=tactic,
        confidence_score=confidence,
        score_vector=(confidence,) * 7,
        lean_state_hash=f"candidate:{tactic}",
    )


class ScriptedVerifier:
    def __init__(self, always_fail: str | None = None):
        self.calls = []
        self.always_fail = always_fail

    async def __call__(self, proof_id: int, proof_code: str):
        self.calls.append((proof_id, proof_code))
        if self.always_fail is not None:
            valid = False
            output = self.always_fail
        elif "bad_tactic" in proof_code:
            valid = False
            output = "QEDAI.lean:4:5: error: tactic 'bad_tactic' failed"
        elif "    assumption" in proof_code:
            valid = False
            output = "QEDAI.lean:4:5: error: tactic 'assumption' failed"
        else:
            valid = True
            output = ""
        return SimpleNamespace(
            proof_id=proof_id,
            proof_code=proof_code,
            is_valid=valid,
            verification_time=0.01,
            error_details=None,
            lean_output=output,
        )


class RecordingPareto:
    def __init__(self):
        self.chain_ids = []

    def filter_proofs(self, chains, candidates):
        ids = [chain.chain_id for chain in chains]
        self.chain_ids.append(ids)
        return SimpleNamespace(
            pareto_optimal_proofs=[(chain_id, object()) for chain_id in sorted(ids)],
            success=True,
        )


class CrashingVerifier:
    async def __call__(self, proof_id: int, proof_code: str):
        raise RuntimeError("Lean worker disappeared")


class CleanRecheckRejectingVerifier:
    def __init__(self):
        self.counts = {}

    async def __call__(self, proof_id: int, proof_code: str):
        count = self.counts.get(proof_code, 0) + 1
        self.counts[proof_code] = count
        if "bad_tactic" in proof_code:
            valid = False
            output = "QEDAI.lean:4:5: error: tactic 'bad_tactic' failed"
        elif count == 1:
            valid = True
            output = ""
        else:
            valid = False
            output = "QEDAI.lean:4:5: error: type mismatch during clean reconstruction"
        return SimpleNamespace(
            proof_id=proof_id,
            proof_code=proof_code,
            is_valid=valid,
            verification_time=0.01,
            error_details=None,
            lean_output=output,
        )


class RealLeanVerifier:
    def __init__(self):
        self.calls = []

    async def __call__(self, proof_id: int, proof_code: str):
        self.calls.append(proof_code)

        def compile_source():
            path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    suffix=".lean",
                    dir=ROOT,
                    delete=False,
                ) as handle:
                    handle.write(proof_code)
                    path = Path(handle.name)
                completed = subprocess.run(
                    ["lean", str(path)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                output = "\n".join(
                    item for item in (completed.stdout, completed.stderr) if item
                )
                return completed.returncode == 0, output
            finally:
                if path is not None:
                    path.unlink(missing_ok=True)

        valid, output = await asyncio.to_thread(compile_source)
        return SimpleNamespace(
            proof_id=proof_id,
            proof_code=proof_code,
            is_valid=valid,
            verification_time=0.0,
            error_details=None,
            lean_output=output,
        )


class TestRobustSERAVGP(unittest.TestCase):
    def test_portfolio_is_exhausted_before_repair_and_success_is_clean_rechecked(self):
        controller = SERA.RobustSERAVGPController(portfolio_batch_size=2)
        controller.begin_problem()
        bad = proof_chain(0, "bad_tactic")
        good = proof_chain(1, "rfl")
        verifier = ScriptedVerifier()

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [bad, good],
                [(0, object()), (1, object())],
                {1: [candidate("rfl")]},
                verifier,
            )
        )

        self.assertTrue(result.success)
        self.assertEqual(result.stop_reason, SERA.StopReason.VERIFIED)
        self.assertEqual(result.verified_chain_id, 1)
        self.assertEqual(result.repair_actions, [])
        self.assertEqual(len(verifier.calls), 3)
        self.assertEqual(sum("bad_tactic" not in code for _, code in verifier.calls), 2)

    def test_local_repair_is_lean_gated_clean_rechecked_and_reparetoed(self):
        controller = SERA.RobustSERAVGPController(
            portfolio_batch_size=1,
            repair_beam_size=5,
            max_verification_calls=12,
        )
        controller.begin_problem()
        chain = proof_chain(0, "bad_tactic")
        verifier = ScriptedVerifier()
        pareto = RecordingPareto()

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("rfl", 0.95)]},
                verifier,
                pareto_filter=pareto,
                subgoal_specs={1: {"dependencies": []}},
            )
        )

        self.assertTrue(result.success, result.error_message)
        self.assertIn("rfl", result.verified_proof)
        self.assertNotIn("bad_tactic", result.verified_proof)
        self.assertGreater(result.verified_chain_id, chain.chain_id)
        self.assertTrue(any(action.verified for action in result.repair_actions))
        self.assertTrue(any(any(chain_id > 0 for chain_id in ids) for ids in pareto.chain_ids))
        repaired_calls = [code for _, code in verifier.calls if "bad_tactic" not in code]
        self.assertGreaterEqual(len(repaired_calls), 2)
        self.assertLessEqual(result.verification_calls, 12)

    def test_unknown_identifier_routes_to_selective_pgtm_refresh(self):
        controller = SERA.RobustSERAVGPController(max_verification_calls=6)
        controller.begin_problem()
        chain = proof_chain(0, "exact Missing.lemma", subgoals=(1, 2))
        verifier = ScriptedVerifier(
            "QEDAI.lean:4:11: error: unknown identifier 'Missing.lemma'\nqedai_sg_1"
        )

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("exact Missing.lemma")], 2: [candidate("rfl")]},
                verifier,
                subgoal_specs={
                    1: {"dependencies": []},
                    2: {"dependencies": [1]},
                },
            )
        )

        self.assertFalse(result.success)
        self.assertLessEqual(result.verification_calls, 6)
        self.assertEqual(result.retry_directive.route, SERA.RepairRoute.PGTM_REFRESH)
        self.assertEqual(result.retry_directive.affected_subgoal_ids, (1,))
        self.assertEqual(result.retry_directive.invalidate_subgoal_ids, (1, 2))
        self.assertTrue(result.retry_directive.refresh_retrieval)

    def test_repeated_error_has_an_explicit_terminal_reason(self):
        controller = SERA.RobustSERAVGPController(
            max_verification_calls=10,
            max_repeated_errors=3,
        )
        controller.begin_problem()
        chain = proof_chain(0, "bad_tactic")
        verifier = ScriptedVerifier(
            "QEDAI.lean:4:5: error: tactic 'bad_tactic' failed\nqedai_sg_1"
        )

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("rfl")]},
                verifier,
                subgoal_specs={1: {"dependencies": []}},
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, SERA.StopReason.REPEATED_ERROR)
        self.assertEqual(result.retry_directive.route, SERA.RepairRoute.DPPS_RESUME)
        self.assertLessEqual(result.verification_calls, 10)

    def test_first_pass_repair_is_not_success_when_clean_recheck_fails(self):
        controller = SERA.RobustSERAVGPController(max_verification_calls=12)
        controller.begin_problem()
        chain = proof_chain(0, "bad_tactic")

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("rfl")]},
                CleanRecheckRejectingVerifier(),
                subgoal_specs={1: {"dependencies": []}},
            )
        )

        self.assertFalse(result.success)
        self.assertIsNone(result.verified_proof)
        self.assertEqual(result.repaired_proofs, [])
        self.assertFalse(any(action.verified for action in result.repair_actions))

    def test_verifier_infrastructure_failure_stops_without_model_repair(self):
        controller = SERA.RobustSERAVGPController()
        controller.begin_problem()
        chain = proof_chain(0, "rfl")
        llm_calls = []

        async def llm_repair(*args):
            llm_calls.append(args)
            return [chain.complete_proof]

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("rfl")]},
                CrashingVerifier(),
                llm_repair_callback=llm_repair,
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, SERA.StopReason.INFRASTRUCTURE_FAILURE)
        self.assertEqual(result.retry_directive.route, SERA.RepairRoute.STOP)
        self.assertEqual(llm_calls, [])

    def test_error_directed_routing_matches_the_white_paper(self):
        controller = SERA.RobustSERAVGPController()
        controller.begin_problem()
        proof = proof_chain(0, "rfl").complete_proof

        type_error = controller.analyze_error("Q.lean:4:3: error: type mismatch", proof)
        goals = controller.analyze_error("Q.lean:4:3: error: unsolved goals", proof)
        infrastructure = controller.analyze_error(
            "error: verifier infrastructure failure: worker disappeared", proof
        )

        self.assertEqual(type_error.route, SERA.RepairRoute.FORMALIZATION_RECHECK)
        self.assertEqual(goals.route, SERA.RepairRoute.PLANNER_REPLAN)
        self.assertEqual(infrastructure.route, SERA.RepairRoute.STOP)

    def test_compatibility_api_never_claims_an_unverified_patch(self):
        controller = SERA.ErrorRepairModule()
        controller.begin_problem()
        proof = proof_chain(0, "bad_tactic").complete_proof
        result = asyncio.run(
            controller.analyze_and_repair(
                "QEDAI.lean:4:5: error: type mismatch",
                proof,
                {1: [candidate("rfl")]},
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(result.repaired_proofs, [])
        self.assertTrue(result.repair_actions)
        self.assertTrue(
            all(
                not SERA.FORBIDDEN_PROOF_TOKENS.search(action.repaired_proof or "")
                for action in result.repair_actions
            )
        )

    def test_unsafe_portfolio_is_rejected_before_any_lean_call(self):
        controller = SERA.RobustSERAVGPController()
        controller.begin_problem()
        chain = proof_chain(0, "sorry")
        verifier = ScriptedVerifier()

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("rfl")]},
                verifier,
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, SERA.StopReason.UNSAFE_PORTFOLIO)
        self.assertEqual(verifier.calls, [])
        self.assertEqual(
            result.retry_directive.route,
            SERA.RepairRoute.FORMALIZATION_RECHECK,
        )

    def test_selective_candidate_cache_preserves_unaffected_subgoals(self):
        old_one = candidate("bad_tactic", 0.2)
        old_two = candidate("rfl", 0.9)
        new_one = candidate("simp", 0.95)
        merged = SERA.merge_subgoal_candidate_cache(
            {1: [old_one], 2: [old_two]},
            {1: [new_one]},
            refreshed_subgoal_ids={1},
            blacklist_tactics={"bad_tactic"},
        )

        self.assertEqual(merged[1], [new_one])
        self.assertEqual(merged[2], [old_two])

    @unittest.skipUnless(shutil.which("lean"), "Lean is not installed")
    def test_real_lean_accepts_repair_and_clean_reconstruction(self):
        controller = SERA.RobustSERAVGPController(
            portfolio_batch_size=1,
            repair_beam_size=2,
            max_verification_calls=6,
        )
        controller.begin_problem()
        chain = proof_chain(0, "bad_tactic")
        chain.complete_proof = "\n".join(chain.complete_proof.splitlines()[1:])
        verifier = RealLeanVerifier()

        result = asyncio.run(
            controller.verify_repair_portfolio(
                [chain],
                [(0, object())],
                {1: [candidate("exact True.intro")]},
                verifier,
                subgoal_specs={1: {"dependencies": []}},
            )
        )

        self.assertTrue(result.success, result.error_message)
        self.assertRegex(
            result.verified_proof,
            r"(?m)^    (?:exact True\.intro|simp|simp_all|aesop|assumption)$",
        )
        self.assertNotIn("bad_tactic", result.verified_proof)
        self.assertGreaterEqual(len(verifier.calls), 3)


if __name__ == "__main__":
    unittest.main()
