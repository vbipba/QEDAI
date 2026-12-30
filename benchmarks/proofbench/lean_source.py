"""Moved to ``backend.src.steps.lean_source``; re-exported here for the benchmark adapters."""

from backend.src.steps.lean_source import (  # noqa: F401
    DeclarationSite,
    command_starts,
    declaration_docstring,
    index_declarations,
    module_name,
    remove_sorry_theorems,
    sanitize_module_syntax,
)
