"""
Lean 4 Proof Verifier

Integrates with Lean server for real-time verification of generated proofs.
Provides syntax checking, semantic validation, and proof optimization.
"""

import asyncio
import re
import subprocess
import tempfile
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from ..utils.logger import lean_logger


FORBIDDEN_TRUST_TOKENS = re.compile(
    r"\b(?:sorry|sorryAx|admit|axiom|unsafe|native_decide)\b",
    re.IGNORECASE,
)

# Lean warns "declaration uses `sorry`" (older releases: 'sorry') whenever a
# declaration reaches ``sorryAx`` -- also when no ``sorry`` is written, e.g.
# through the ``stop`` tactic or an ``apply?`` that only found partial
# results -- and still exits 0.  The token scan above cannot see those, so the
# verifier turns the warning into an error at the same position.
_SORRY_WARNING_LINE = re.compile(
    r"^(?P<prefix>.*?)\bwarning(?P<rest>: declaration uses ['`‘]sorry['`’].*)$",
    re.MULTILINE,
)


def sorry_warnings(output: str) -> List[str]:
    """Lean's "declaration uses sorry" warnings in ``output``, one per line."""

    return [match.group(0).strip() for match in _SORRY_WARNING_LINE.finditer(output or "")]


def promote_sorry_warnings(output: str) -> str:
    """Rewrite each "declaration uses sorry" warning in ``output`` as an error."""

    return _SORRY_WARNING_LINE.sub(r"\g<prefix>error\g<rest>", output or "")


_NAMED_SEVERITY = re.compile(
    r"\b(error|warning|info)\((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*\):"
)


def _normalize_named_diagnostics(output: str) -> str:
    """``error(lean.unknownIdentifier):`` -> ``error:`` (kept in sync with steps.lean_text)."""
    return _NAMED_SEVERITY.sub(r"\1:", output)


def _lean_code_only(source: str) -> str:
    """Remove comments and strings before trust-boundary token scanning.

    Lean block comments can nest, so a regular expression is not sufficient.
    Newlines are retained to keep any subsequent diagnostics understandable.
    """

    output: List[str] = []
    index = 0
    block_depth = 0
    in_string = False
    escaped = False
    while index < len(source):
        pair = source[index : index + 2]
        char = source[index]
        if block_depth:
            if pair == "/-":
                block_depth += 1
                output.extend("  ")
                index += 2
            elif pair == "-/":
                block_depth -= 1
                output.extend("  ")
                index += 2
            else:
                output.append("\n" if char == "\n" else " ")
                index += 1
            continue
        if in_string:
            output.append("\n" if char == "\n" else " ")
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if pair == "--":
            while index < len(source) and source[index] != "\n":
                output.append(" ")
                index += 1
            continue
        if pair == "/-":
            block_depth = 1
            output.extend("  ")
            index += 2
            continue
        if char == '"':
            in_string = True
            output.append(" ")
            index += 1
            continue
        output.append(char)
        index += 1
    return "".join(output)


def forbidden_trust_tokens(source: str) -> List[str]:
    """Return forbidden proof constructs found in executable Lean source."""

    return list(dict.fromkeys(
        match.group(0).lower()
        for match in FORBIDDEN_TRUST_TOKENS.finditer(_lean_code_only(source))
    ))

@dataclass
class VerificationResult:
    """Result of Lean proof verification"""
    success: bool
    errors: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]
    verification_time: float
    lean_output: str
    error_message: Optional[str] = None


class LeanVerifier:
    """Lean 4 proof verifier using CLI integration"""
    
    def __init__(self, config):
        self.config = config
        self.logger = lean_logger
        self.lean_executable = config.lean_executable
        
        self.logger.info("Lean verifier initialized using CLI mode")
    
    async def verify_proof(
        self,
        lean_code: str,
        timeout: Optional[int] = None
    ) -> VerificationResult:
        """
        Verify a Lean proof using the Lean CLI
        
        Args:
            lean_code: Lean code to verify
            timeout: Optional timeout in seconds
            
        Returns:
            VerificationResult with detailed information
        """
        start_time = asyncio.get_event_loop().time()
        temp_file: Optional[str] = None

        forbidden = forbidden_trust_tokens(lean_code)
        if forbidden:
            message = (
                "Lean trust boundary rejected forbidden construct(s): "
                + ", ".join(forbidden)
            )
            return VerificationResult(
                success=False,
                errors=[{"message": message, "type": "forbidden_construct"}],
                warnings=[],
                verification_time=0.0,
                lean_output=f"error: {message}",
                error_message=message,
            )
        
        try:
            # Create temporary Lean file in the current directory to ensure lake can find it
            self.logger.info("Step 6.1: Creating temporary Lean file for verification")
            # Using a fixed-name temporary file in the workspace can help Lake find dependencies
            # But NamedTemporaryFile is safer for concurrent requests. 
            # Let's ensure it's in the current directory.
            temp_dir = os.getcwd()
            with tempfile.NamedTemporaryFile(mode='w', suffix='.lean', dir=temp_dir, delete=False, encoding='utf-8') as f:
                f.write(lean_code)
                temp_file = f.name
            
            self.logger.info(f"Verification temporary file created at: {temp_file}")
            
            # Verify the proof using CLI
            result = await self._verify_with_lean_cli(temp_file, timeout)
            
            verification_time = asyncio.get_event_loop().time() - start_time
            
            self.logger.log_verification_result(result.success, result.errors)
            
            return VerificationResult(
                success=result.success,
                errors=result.errors,
                warnings=result.warnings,
                verification_time=verification_time,
                lean_output=result.lean_output,
                error_message=result.error_message
            )
            
        except Exception as e:
            self.logger.log_error(e, "Lean verification")
            return VerificationResult(
                success=False,
                errors=[{"message": str(e), "type": "system_error"}],
                warnings=[],
                verification_time=0.0,
                lean_output="",
                error_message=str(e)
            )
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.unlink(temp_file)
                except OSError as cleanup_error:
                    self.logger.warning(
                        "Could not remove Lean verification file %s: %s",
                        temp_file,
                        cleanup_error,
                    )
    
    async def _verify_with_lean_cli(
        self,
        lean_file: str,
        timeout: Optional[int] = None
    ) -> VerificationResult:
        """Verify the unmodified source in the pinned Lake environment."""
        try:
            self.logger.info("Running strict Lake/Lean verification")
            rel_file = os.path.relpath(lean_file)
            
            # Use the repository's pinned Lake environment only.
            cmd = ["lake", "env", self.lean_executable, rel_file]
            
            def run_sync(c, t):
                try:
                    res = subprocess.run(c, capture_output=True, timeout=t)
                    return res.returncode, res.stdout, res.stderr
                except subprocess.TimeoutExpired as e:
                    return -1, e.stdout or b"", e.stderr or b"Verification timeout"

            returncode, stdout, stderr = await asyncio.to_thread(run_sync, cmd, timeout)
            
            lean_output = stdout.decode('utf-8', errors='replace')
            error_output = stderr.decode('utf-8', errors='replace')
            # Lean names many errors (`error(lean.unknownIdentifier):`); every
            # parser downstream expects the plain `error:` form.
            combined_output = _normalize_named_diagnostics(lean_output + "\n" + error_output)
            # A proof that reached sorryAx is not a proof, whatever produced it.
            combined_output = promote_sorry_warnings(combined_output)

            # Verification is deliberately fail-closed. Missing Lake/Mathlib
            # state is an infrastructure error; the verifier never retries a
            # modified source or strips imports to manufacture a success.

            # Parse output
            self.logger.info("Step 6.3: Parsing Lean CLI output results")
            errors = self._parse_lean_errors(combined_output)
            warnings = self._parse_lean_warnings(combined_output)
            
            success = (returncode == 0) and (len(errors) == 0)
            self.logger.info(f"Step 6.4: Final verification decision: {'SUCCESS' if success else 'FAILED'} ({len(errors)} errors)")
            
            error_msg = None
            if not success:
                if len(errors) > 0:
                    error_msg = f"Lean errors: {len(errors)}\n{combined_output[:500]}"
                else:
                    error_msg = f"Lean process failed with code {returncode}\n{combined_output[:500]}"

            return VerificationResult(
                success=success,
                errors=errors,
                warnings=warnings,
                verification_time=0.0,
                lean_output=combined_output,
                error_message=error_msg
            )
            
        except Exception as e:
            import traceback
            error_repr = repr(e)
            traceback_str = traceback.format_exc()
            self.logger.error(f"Error in Lean CLI verification: {error_repr}\n{traceback_str}")
            return VerificationResult(
                success=False,
                errors=[{"message": error_repr, "type": "system_error"}],
                warnings=[],
                verification_time=0.0,
                lean_output="",
                error_message=f"System error: {error_repr}\n{traceback_str}"
            )

    async def _run_process_with_timeout(self, process, timeout):
        """Helper to run a process with timeout and communicate"""
        try:
            if timeout:
                return await asyncio.wait_for(process.communicate(), timeout=timeout)
            else:
                return await process.communicate()
        except asyncio.TimeoutError:
            try:
                process.kill()
            except:
                pass
            raise Exception("Verification timeout")
    
    def _parse_lean_errors(self, output: str) -> List[Dict[str, Any]]:
        """Parse Lean error messages from output"""
        errors = []
        
        lines = output.split('\n')
        for line in lines:
            line = line.strip()
            
            # Look for error patterns
            if 'error:' in line.lower():
                error_info = self._extract_error_info(line)
                if error_info:
                    errors.append(error_info)
            
            # Look for specific Lean error formats
            elif line.startswith('error:'):
                errors.append({
                    "message": line[6:].strip(),
                    "type": "syntax_error",
                    "line": 0,
                    "column": 0
                })
        
        return errors
    
    def _parse_lean_warnings(self, output: str) -> List[Dict[str, Any]]:
        """Parse Lean warning messages from output"""
        warnings = []
        
        lines = output.split('\n')
        for line in lines:
            line = line.strip()
            
            if 'warning:' in line.lower():
                warning_info = self._extract_warning_info(line)
                if warning_info:
                    warnings.append(warning_info)
        
        return warnings
    
    def _extract_error_info(self, line: str) -> Optional[Dict[str, Any]]:
        """Extract error information from a line"""
        try:
            # Parse line format: file:line:column: error: message
            parts = line.split(': ', 3)
            if len(parts) >= 4:
                file_part = parts[0]
                line_part = parts[1]
                column_part = parts[2]
                message = parts[3]
                
                # Extract line and column numbers
                try:
                    line_num = int(line_part)
                    column_num = int(column_part)
                except ValueError:
                    line_num = 0
                    column_num = 0
                
                return {
                    "file": file_part,
                    "line": line_num,
                    "column": column_num,
                    "message": message,
                    "type": "lean_error"
                }
        except:
            pass
        
        return {
            "message": line,
            "type": "unknown_error",
            "line": 0,
            "column": 0
        }
    
    def _extract_warning_info(self, line: str) -> Optional[Dict[str, Any]]:
        """Extract warning information from a line"""
        try:
            # Similar to error parsing but for warnings
            parts = line.split(': ', 3)
            if len(parts) >= 4:
                file_part = parts[0]
                line_part = parts[1]
                column_part = parts[2]
                message = parts[3]
                
                try:
                    line_num = int(line_part)
                    column_num = int(column_part)
                except ValueError:
                    line_num = 0
                    column_num = 0
                
                return {
                    "file": file_part,
                    "line": line_num,
                    "column": column_num,
                    "message": message,
                    "type": "lean_warning"
                }
        except:
            pass
        
        return {
            "message": line,
            "type": "unknown_warning",
            "line": 0,
            "column": 0
        }
    
    async def optimize_proof(self, lean_code: str) -> str:
        """Optimize a Lean proof for better performance"""
        # This would integrate with Lean's proof optimization features
        # For now, return the original code
        return lean_code
    
    async def get_proof_statistics(self, lean_code: str) -> Dict[str, Any]:
        """Get statistics about a Lean proof"""
        stats = {
            "lines_of_code": len(lean_code.split('\n')),
            "theorems": 0,
            "definitions": 0,
            "tactics_used": [],
            "imports": []
        }
        
        lines = lean_code.split('\n')
        for line in lines:
            line = line.strip()
            
            if line.startswith('theorem'):
                stats["theorems"] += 1
            elif line.startswith('def'):
                stats["definitions"] += 1
            elif line.startswith('import'):
                stats["imports"].append(line.replace('import ', '').strip())
            elif any(tactic in line for tactic in ['apply', 'rewrite', 'induction', 'cases']):
                stats["tactics_used"].append(line.strip())
        
        return stats
    
    def validate_syntax(self, lean_code: str) -> Tuple[bool, List[str]]:
        """Validate Lean syntax without full verification"""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.lean', delete=False) as f:
                f.write(lean_code)
                temp_file = f.name
            
            # Run lean with syntax checking only
            result = subprocess.run([
                self.config.lean_executable,
                "--parse-only",
                temp_file
            ], capture_output=True, text=True, timeout=30)
            self.logger.info(f"Syntax validation process return code: {result.returncode}")
            
            # Clean up
            os.unlink(temp_file)
            
            errors = []
            if result.returncode != 0:
                errors = result.stderr.split('\n')
                return False, errors
            
            return True, []
            
        except subprocess.TimeoutExpired:
            return False, ["Syntax validation timeout"]
        except Exception as e:
            return False, [str(e)]
    
    async def batch_verify(self, proofs: List[str]) -> List[VerificationResult]:
        """Verify multiple proofs efficiently"""
        results = []
        
        for i, proof in enumerate(proofs):
            self.logger.info(f"Verifying proof {i+1}/{len(proofs)}")
            result = await self.verify_proof(proof)
            results.append(result)
        
        return results


if __name__ == "__main__":
    import asyncio
    from src.utils.config import LeanConfig
    
    config = LeanConfig()
    verifier = LeanVerifier(config)
    
    async def main():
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

        result = await verifier.verify_proof(lean_code)
        print(result)
        
    asyncio.run(main())
