"""
Step 7: Lean Verification

Formal proof verification using Lean4 Compiler/Verifier.

Verifies that selected proof candidates are syntactically and semantically correct.
Passing proofs become final output. Failing proofs trigger error analysis (Step 8).

Input: Selected proof candidates from Pareto filtering
Output: Verification results with detailed error information
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any

from ..verifier.lean_verifier import (
    LeanVerifier,
    VerificationResult as LeanVerificationResult,
    forbidden_trust_tokens,
)


@dataclass
class VerifiedProof:
    """A verified or failed proof with detailed results"""
    proof_id: int
    proof_code: str
    is_valid: bool
    verification_time: float
    error_details: Optional[Dict[str, Any]] = None
    lean_output: str = ""
    confidence_score: float = 1.0


@dataclass
class LeanVerificationResult:
    """Result from Lean verification step"""
    verified_proofs: List[VerifiedProof]
    total_proofs_verified: int
    successful_proofs: int
    failed_proofs: int
    verification_time: float
    first_valid_proof: Optional[VerifiedProof] = None
    success: bool = True
    error_message: Optional[str] = None


class LeanVerificationStep:
    """
    Step 7: Lean Verification
    
    Verifies proof candidates using Lean4 Compiler/Verifier.
    Handles syntax and semantic validation.
    Collects detailed error information for failed proofs.
    """
    
    def __init__(self, lean_verifier: LeanVerifier, timeout_per_proof: Optional[int] = 30):
        """
        Initialize Lean Verification Step.
        
        Args:
            lean_verifier: LeanVerifier instance for proof validation
            timeout_per_proof: Timeout in seconds for each proof verification
        """
        self.verifier = lean_verifier
        self.timeout_per_proof = timeout_per_proof
        self.logger = logging.getLogger(__name__)
    
    async def verify_proofs(
        self,
        proof_candidates: List[Dict[str, Any]],
        required_imports: List[str] = None,
        max_parallel_verifications: int = 4
    ) -> LeanVerificationResult:
        """
        Verify multiple proof candidates in parallel.
        
        Args:
            proof_candidates: List of proof candidates to verify, each with:
                - proof_id: unique identifier
                - proof_code: Lean proof code
                - formalized_statement: the theorem being proved
            required_imports: Required Lean4 imports
            max_parallel_verifications: Maximum parallel verification tasks
            
        Returns:
            LeanVerificationResult with verification outcomes for all proofs
        """
        start_time = time.time()
        self.logger.info(f"[STEP 7] Lean Verification: verifying {len(proof_candidates)} proof candidates")
        
        if not proof_candidates:
            return LeanVerificationResult(
                verified_proofs=[],
                total_proofs_verified=0,
                successful_proofs=0,
                failed_proofs=0,
                verification_time=0.0,
                error_message="No proof candidates provided",
                success=False
            )
        
        # Prepare imports
        if required_imports is None:
            required_imports = []
        
        # Verify proofs in parallel with concurrency limit
        verification_tasks = []
        for candidate in proof_candidates:
            proof_id = candidate.get("proof_id", 0)
            proof_code = candidate.get("proof_code", "")
            
            # Wrap proof with imports
            complete_lean_code = self._wrap_proof_with_imports(
                proof_code,
                required_imports,
                candidate.get("formalized_statement", "")
            )
            
            task = self._verify_single_proof(
                proof_id=proof_id,
                proof_code=complete_lean_code,
                original_code=proof_code
            )
            verification_tasks.append(task)
        
        # Run verifications with semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_parallel_verifications)
        
        async def limited_verify(task):
            async with semaphore:
                return await task
        
        try:
            verified_proofs = await asyncio.gather(
                *[limited_verify(task) for task in verification_tasks],
                return_exceptions=False
            )
        except Exception as e:
            self.logger.error(f"[STEP 7] Error during parallel verification: {e}")
            return LeanVerificationResult(
                verified_proofs=[],
                total_proofs_verified=len(proof_candidates),
                successful_proofs=0,
                failed_proofs=len(proof_candidates),
                verification_time=time.time() - start_time,
                error_message=str(e),
                success=False
            )
        
        # Analyze results
        verification_time = time.time() - start_time
        successful_proofs = [p for p in verified_proofs if p.is_valid]
        failed_proofs = [p for p in verified_proofs if not p.is_valid]
        
        # Find first valid proof (if any)
        first_valid_proof = successful_proofs[0] if successful_proofs else None
        
        self.logger.info(
            f"[STEP 7] Verification complete: "
            f"{len(successful_proofs)} passed, {len(failed_proofs)} failed "
            f"({verification_time:.2f}s)"
        )
        
        return LeanVerificationResult(
            verified_proofs=verified_proofs,
            total_proofs_verified=len(proof_candidates),
            successful_proofs=len(successful_proofs),
            failed_proofs=len(failed_proofs),
            verification_time=verification_time,
            first_valid_proof=first_valid_proof,
            success=len(successful_proofs) > 0
        )
    
    def detect_vacuous_formalization(self, proof_code: str) -> List[str]:
        """
        Detect if the formalized proof contains vacuous statements or placeholders.
        
        Examples of vacuous statements:
        - Definitions mapped directly to True (e.g., def Sunny : Prop := True).
        - Logical equivalences simplified to True (e.g., Theorem ↔ True).
        - Usage of boolean programming operators instead of propositional logic (e.g., && or ||).
        """
        warnings = []
        import re
        
        # 1. Check for definitions returning True
        vacuous_def_pattern = re.compile(
            r"def\s+\w+.*?:\s*(Prop|Set\s+\([^)]+\))\s*:=\s*(True|by\s*exact\s*True|by\s*trivial)\b",
            re.DOTALL | re.IGNORECASE
        )
        if vacuous_def_pattern.search(proof_code):
            warnings.append("VacuousDefinitionError: Found a placeholder definition mapped directly to True.")
            
        # 2. Check for boolean operators inside Prop or theorem statements
        if "&&" in proof_code:
            warnings.append("SyntaxError: Found boolean AND operator '&&' instead of propositional logic operator '∧'.")
        if "||" in proof_code:
            warnings.append("SyntaxError: Found boolean OR operator '||' instead of propositional logic operator '∨'.")
            
        # 3. Check for equivalence to True tautologies
        vacuous_theorem_pattern = re.compile(
            r"\b↔\s*True\b",
            re.IGNORECASE
        )
        if vacuous_theorem_pattern.search(proof_code):
            warnings.append("VacuousTheoremError: Theorem equivalence simplified directly to True (↔ True).")
            
        # 4. Reject every trust-boundary bypass accepted by Lean as a warning.
        forbidden = forbidden_trust_tokens(proof_code)
        if forbidden:
            warnings.append(
                "ForbiddenConstructError: Proof contains " + ", ".join(forbidden) + "."
            )
            
        return warnings

    async def _verify_single_proof(
        self,
        proof_id: int,
        proof_code: str,
        original_code: str
    ) -> VerifiedProof:
        """
        Verify a single proof candidate.
        
        Args:
            proof_id: Identifier for the proof
            proof_code: Complete Lean code with imports and wrapper
            original_code: Original proof code without wrapper
            
        Returns:
            VerifiedProof with verification results
        """
        start_time = time.time()
        
        try:
            # Call Lean verifier
            verification_result: LeanVerificationResult = await self.verifier.verify_proof(
                proof_code,
                timeout=self.timeout_per_proof
            )
            
            verification_time = time.time() - start_time
            
            if verification_result.success:
                # Run vacuity checks
                vacuity_errors = self.detect_vacuous_formalization(original_code)
                if vacuity_errors:
                    self.logger.warning(
                        f"[STEP 7] Proof {proof_id} compiled but failed vacuity check: {vacuity_errors}"
                    )
                    error_details = {
                        "error_count": len(vacuity_errors),
                        "warning_count": 0,
                        "categories": {
                            "type_errors": [],
                            "tactic_failures": [],
                            "missing_lemmas": [],
                            "import_errors": [],
                            "syntax_errors": [
                                {"message": err, "type": "vacuity_error"} for err in vacuity_errors
                            ],
                            "other_errors": []
                        },
                        "warnings": []
                    }
                    return VerifiedProof(
                        proof_id=proof_id,
                        proof_code=original_code,
                        is_valid=False,
                        verification_time=verification_time,
                        error_details=error_details,
                        lean_output="\n".join(vacuity_errors) + "\n" + verification_result.lean_output,
                        confidence_score=0.0
                    )
                
                self.logger.debug(f"[STEP 7] Proof {proof_id} verified successfully ({verification_time:.2f}s)")
                return VerifiedProof(
                    proof_id=proof_id,
                    proof_code=original_code,
                    is_valid=True,
                    verification_time=verification_time,
                    lean_output=verification_result.lean_output,
                    confidence_score=1.0
                )
            else:
                # Parse error details
                error_details = self._parse_lean_errors(
                    verification_result.errors,
                    verification_result.warnings
                )
                
                self.logger.debug(
                    f"[STEP 7] Proof {proof_id} verification failed: "
                    f"{len(verification_result.errors)} errors"
                )
                
                return VerifiedProof(
                    proof_id=proof_id,
                    proof_code=original_code,
                    is_valid=False,
                    verification_time=verification_time,
                    error_details=error_details,
                    lean_output=verification_result.lean_output,
                    confidence_score=0.0
                )
        
        except asyncio.TimeoutError:
            verification_time = time.time() - start_time
            self.logger.warning(f"[STEP 7] Proof {proof_id} verification timed out")
            return VerifiedProof(
                proof_id=proof_id,
                proof_code=original_code,
                is_valid=False,
                verification_time=verification_time,
                error_details={"error": "Verification timeout"},
                confidence_score=0.0
            )
        
        except Exception as e:
            verification_time = time.time() - start_time
            self.logger.error(f"[STEP 7] Error verifying proof {proof_id}: {e}")
            return VerifiedProof(
                proof_id=proof_id,
                proof_code=original_code,
                is_valid=False,
                verification_time=verification_time,
                error_details={"error": str(e)},
                confidence_score=0.0
            )
    
    def _wrap_proof_with_imports(
        self,
        proof_code: str,
        imports: List[str],
        theorem_statement: str
    ) -> str:
        """
        Wrap proof code with necessary imports and structure.
        
        Args:
            proof_code: The proof code
            imports: Required Lean4 imports
            theorem_statement: The theorem statement
            
        Returns:
            Complete Lean4 code ready for verification
        """
        import_block = "\n".join(f"import {imp}" for imp in imports)
        
        # Remove any existing imports from proof_code
        lines = proof_code.split("\n")
        non_import_lines = [
            line for line in lines
            if not line.strip().startswith("import ")
        ]
        proof_body = "\n".join(non_import_lines)
        
        # Build complete code
        complete_code = f"{import_block}\n\n{theorem_statement}\n{proof_body}"
        
        return complete_code
    
    def _parse_lean_errors(
        self,
        errors: List[Dict[str, Any]],
        warnings: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Parse Lean error and warning information into structured format.
        
        Args:
            errors: List of error dictionaries from Lean
            warnings: List of warning dictionaries from Lean
            
        Returns:
            Structured error details
        """
        error_categories = {
            "type_errors": [],
            "tactic_failures": [],
            "missing_lemmas": [],
            "import_errors": [],
            "syntax_errors": [],
            "other_errors": []
        }
        
        for error in errors:
            message = error.get("message", "").lower()
            
            if "type" in message or "has type" in message:
                error_categories["type_errors"].append(error)
            elif "tactic" in message or "failed" in message:
                error_categories["tactic_failures"].append(error)
            elif "unknown" in message or "not found" in message:
                error_categories["missing_lemmas"].append(error)
            elif "import" in message or "module" in message:
                error_categories["import_errors"].append(error)
            elif "syntax" in message:
                error_categories["syntax_errors"].append(error)
            else:
                error_categories["other_errors"].append(error)
        
        return {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "categories": error_categories,
            "warnings": warnings
        }
