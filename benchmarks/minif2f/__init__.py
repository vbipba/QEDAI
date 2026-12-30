"""Leakage-safe miniF2F evaluation for the canonical QEDAI pipeline."""

from .dataset import (
    DATASET_ID,
    DATASET_REVISION,
    EXPECTED_SPLIT_SIZES,
    MATHLIB_COMPAT_PROFILE,
    MiniF2FProblem,
    declaration_matches_reference,
    load_problems,
    problem_from_row,
    validate_reference_signatures,
)

__all__ = [
    "DATASET_ID",
    "DATASET_REVISION",
    "EXPECTED_SPLIT_SIZES",
    "MATHLIB_COMPAT_PROFILE",
    "MiniF2FProblem",
    "declaration_matches_reference",
    "load_problems",
    "problem_from_row",
    "validate_reference_signatures",
]
