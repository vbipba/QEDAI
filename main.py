#!/usr/bin/env python3
"""Canonical CLI for the paper-aligned QEDAI pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from backend.src.utils.config import AIConfig

if TYPE_CHECKING:
    from backend.src.core.qedai_orchestrator import QEDAIOrchestrator, QEDAIResult


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


def load_config(args: argparse.Namespace) -> AIConfig:
    data: Dict[str, Any] = {}
    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.model_key:
        data["model_key"] = args.model_key
    if args.model_name:
        data["model_name"] = args.model_name
    if args.model_endpoint:
        data["model_endpoint"] = args.model_endpoint
    return AIConfig(**data)


def print_result(result: QEDAIResult) -> None:
    print("\n" + "=" * 60)
    print("SUCCESS" if result.success else "FAILED")
    print(f"Iterations: {result.iterations}")
    print(f"Total time: {result.total_time:.2f}s")
    print(f"Components: {', '.join(result.components_used)}")
    if result.success:
        print("\nLean 4 proof (clean-verified):\n")
        print(result.lean_proof)
        print("\nExplanation:\n")
        print(result.explanation)
    else:
        print(f"\nError: {result.error_message or 'No verified proof found'}")
        if result.lean_output:
            print("\nLast Lean output:\n")
            print(result.lean_output)


async def solve_one(
    system: QEDAIOrchestrator,
    problem: str,
    args: argparse.Namespace,
) -> QEDAIResult:
    return await system.solve_problem(
        problem,
        max_iterations=args.max_iterations,
        model_name=args.model_name,
        use_multi_agent=not args.no_multi_agent,
    )


async def interactive_mode(config: AIConfig, args: argparse.Namespace) -> None:
    from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

    system = QEDAIOrchestrator(config)
    print("QEDAI - Lean 4 verified proof pipeline")
    print("Enter a mathematical problem; type 'quit' to exit.")
    while True:
        try:
            problem = input("\nMathematical problem: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if problem.lower() == "quit":
            return
        if not problem:
            continue
        print_result(await solve_one(system, problem, args))


async def batch_mode(
    config: AIConfig,
    input_file: str,
    output_file: str,
    args: argparse.Namespace,
) -> None:
    from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

    system = QEDAIOrchestrator(config)
    problems = [
        line.strip()
        for line in Path(input_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload: list[Dict[str, Any]] = []
    for index, problem in enumerate(problems, start=1):
        print(f"[{index}/{len(problems)}] {problem[:80]}")
        result = await solve_one(system, problem, args)
        payload.append({
            "problem": problem,
            "success": result.success,
            "lean_proof": result.lean_proof,
            "formalized_code": result.formalized_code,
            "subgoals": result.subgoals,
            "components_used": result.components_used,
            "iterations": result.iterations,
            "confidence": result.confidence,
            "verification_time": result.verification_time,
            "total_time": result.total_time,
            "error_message": result.error_message,
            "lean_output": result.lean_output,
        })
    Path(output_file).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def setup_mode() -> None:
    checks = (["lean", "--version"], ["lake", "--version"])
    for command in checks:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=20)
            status = "OK" if result.returncode == 0 else "FAILED"
            detail = (result.stdout or result.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            status, detail = "FAILED", str(exc)
        print(f"{command[0]}: {status} {detail}")


def web_mode(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QEDAI verified theorem-proving pipeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--batch", nargs=2, metavar=("INPUT", "OUTPUT"))
    mode.add_argument("--web", action="store_true")
    mode.add_argument("--setup", action="store_true")
    mode.add_argument("--problem")
    parser.add_argument("--config")
    parser.add_argument("--model-key")
    parser.add_argument("--model-name")
    parser.add_argument("--model-endpoint")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--no-multi-agent", action="store_true")
    parser.add_argument("--host", default=os.getenv("QEDAI_WEB_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("BACKEND_PORT", "7860")))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    setup_logging(args.log_level, args.log_file)
    if args.setup:
        setup_mode()
        return
    if args.web:
        web_mode(args)
        return

    config = load_config(args)
    if args.batch:
        asyncio.run(batch_mode(config, args.batch[0], args.batch[1], args))
    elif args.problem:
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        system = QEDAIOrchestrator(config)
        print_result(asyncio.run(solve_one(system, args.problem, args)))
    else:
        asyncio.run(interactive_mode(config, args))


if __name__ == "__main__":
    main()
