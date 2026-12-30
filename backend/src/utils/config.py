"""
Configuration management for QEDAI system
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional, Dict, Any
import json
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()


def _json_object(raw: Any, name: str) -> Dict[str, Any]:
    """A JSON-object setting parsed; empty means ``{}``, anything else malformed raises."""
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def api_key_headers(key: Any) -> Dict[str, str]:
    """Extra request headers that also carry the API key as ``x-api-key``.

    The OpenAI library sends the key only as ``Authorization: Bearer``; the
    OpenMathOS gateway (Kimi K3.1 Pro) asks for its team key in ``x-api-key``.
    The header goes to the same endpoint as the bearer token.  Local servers
    (key empty or ``EMPTY``) get nothing extra.
    """
    text = str(key or "").strip()
    return {"x-api-key": text} if text and text.upper() != "EMPTY" else {}

_NO_TEMPERATURE = ("none", "off", "no", "default")


def temperature_setting(raw: Any, default: Optional[float] = None) -> Optional[float]:
    """A temperature setting: a number, or ``none`` for a model that takes no
    temperature at all (Claude Opus 5.5 and Fable reject the field; the request
    then carries neither temperature nor top-p).  Empty means ``default``."""
    text = str(raw if raw is not None else "").strip().lower()
    if not text:
        return default
    if text in _NO_TEMPERATURE:
        return None
    return float(text)


# Per-prover settings a portfolio member may override (QEDAI_PROVER<n>_<SUFFIX>).
_PROVER_ENV_FIELDS = (
    ("API_KEY", "prover_key", str),
    ("SAMPLES", "prover_samples", int),
    ("REVISIONS", "prover_revisions", int),
    ("MAX_TOKENS", "prover_max_tokens", int),
    ("CONTEXT_TOKENS", "prover_context_tokens", int),
    ("TEMPERATURE", "prover_temperature", temperature_setting),
    ("TIME_BUDGET", "prover_time_budget", float),
    ("VERIFY_PARALLELISM", "prover_verify_parallelism", int),
    ("MAX_RETRIES", "prover_max_retries", int),
    ("API_FORMAT", "prover_api_format", str),
)


@dataclass
class AIConfig:
    """Configuration for the AI system"""
    # LLM Configuration
    model_endpoint: str = os.getenv("QEDAI_MODEL_ENDPOINT", "https://api.openai.com/v1")
    model_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model_name: str = field(default_factory=lambda: os.getenv("QEDAI_MODEL_NAME", ""))
    # Extra JSON fields for every OpenAI-compatible request of the main model
    # (per role: QEDAI_<ROLE>_EXTRA_BODY).  GLM-4.6 thinks by default, which
    # spends the reply budget of short schema answers; switch it off with
    # '{"chat_template_kwargs": {"enable_thinking": false}}'.
    model_extra_body: str = field(default_factory=lambda: os.getenv("QEDAI_MODEL_EXTRA_BODY", ""))
    # Sampling temperature of the main-model clients (per role: QEDAI_<ROLE>_TEMPERATURE).
    # Kimi K3.1 Pro's API accepts only 1.0 and rejects every other value; ``none``
    # sends no temperature at all (Claude Opus 5.5 rejects the field).
    model_temperature: Optional[float] = field(
        default_factory=lambda: temperature_setting(os.getenv("QEDAI_MODEL_TEMPERATURE", ""), 0.1)
    )
    # Client retries per request (with back-off) on rate limits and server errors
    # (per role: QEDAI_<ROLE>_MAX_RETRIES).  Two suit a local server; a hosted API
    # with rate limits needs more.
    model_max_retries: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_MODEL_MAX_RETRIES", "2"))
    )
    # Seconds one request of the main-model clients may take (per role:
    # QEDAI_<ROLE>_TIMEOUT); 0 keeps the client library's default (600 s).
    # A Kimi sketch with 32k tokens of reasoning can take longer than that.
    model_timeout: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_MODEL_TIMEOUT", "0") or 0)
    )
    # "openai" or "anthropic" (per role: QEDAI_<ROLE>_API_FORMAT); see prover_api_format.
    model_api_format: str = field(
        default_factory=lambda: os.getenv("QEDAI_MODEL_API_FORMAT", "openai").strip().lower() or "openai"
    )

    # Whole-proof prover (for example Goedel-Prover-V2-32B served by vLLM).
    # The step is disabled while QEDAI_PROVER_MODEL_NAME is empty. Endpoint and
    # key fall back to the main model's when unset. See docs/WHOLE_PROOF_PROVER.md.
    prover_model_name: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_MODEL_NAME", "")
    )
    prover_endpoint: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_ENDPOINT", "")
    )
    prover_key: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_API_KEY", ""), repr=False
    )
    prover_samples: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_SAMPLES", "4"))
    )
    prover_revisions: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_REVISIONS", "2"))
    )
    prover_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_MAX_TOKENS", "32768"))
    )
    prover_context_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_CONTEXT_TOKENS", "40960"))
    )
    # ``none``: no temperature field in the request (Claude through the Anthropic API).
    prover_temperature: Optional[float] = field(
        default_factory=lambda: temperature_setting(os.getenv("QEDAI_PROVER_TEMPERATURE", ""), 1.0)
    )
    prover_time_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_PROVER_TIME_BUDGET", "900"))
    )
    prover_verify_parallelism: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_VERIFY_PARALLELISM", "2"))
    )
    # Client retries per request (with back-off) on rate limits and server
    # errors.  One suits a local vLLM server; a hosted API (Kimi) needs more.
    prover_max_retries: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_PROVER_MAX_RETRIES", "1"))
    )
    # Request format of the prover endpoint: "openai" (/chat/completions; vLLM
    # and most APIs) or "anthropic" (/messages; the OpenMathOS gateway serves
    # Kimi K3.1 Pro only so).  Main-model roles: QEDAI_<ROLE>_API_FORMAT.
    prover_api_format: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_API_FORMAT", "openai").strip().lower() or "openai"
    )
    # "goedel", "kimina" or "generic" (chat models such as GLM or Qwen); empty
    # chooses by model name.
    prover_prompt_profile: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_PROMPT_PROFILE", "")
    )
    # Extra JSON fields for the prover's requests, like QEDAI_MODEL_EXTRA_BODY;
    # e.g. '{"chat_template_kwargs": {"enable_thinking": false}}' for GLM.
    prover_extra_body: str = field(
        default_factory=lambda: os.getenv("QEDAI_PROVER_EXTRA_BODY", "")
    )
    # "full" runs the whole pipeline.  "prover-only" stops after the
    # whole-proof prover(s) of STEP 1b: the model-alone baseline that QEDAI is
    # compared against (docs/MODEL_VS_QEDAI.md).
    pipeline_mode: str = field(
        default_factory=lambda: os.getenv("QEDAI_PIPELINE_MODE", "full").strip().lower() or "full"
    )
    # What runs after the whole-proof prover fails (pipeline_mode "full"):
    #   "classic"         planner -> PGTM -> DPPS -> convergence -> SERA
    #   "sketch"          sketch-and-prove only (docs/SKETCH_AND_PROVE.md)
    #   "sketch+classic"  sketch-and-prove, then the classic loop
    fallback_strategy: str = field(
        default_factory=lambda: os.getenv("QEDAI_FALLBACK", "classic").strip().lower() or "classic"
    )
    sketch_samples: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_SAMPLES", "4")))
    sketch_revisions: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_REVISIONS", "2")))
    sketch_max_sketches: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_MAX_SKETCHES", "2")))
    sketch_max_holes: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_MAX_HOLES", "8")))
    # Fewest gaps a top-level sketch needs.  A reply without any gap is not a
    # sketch but a proof, and goes to the verifier; a bare `sorry` is refused.
    sketch_min_holes: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_MIN_HOLES", "1")))
    sketch_depth: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_DEPTH", "1")))
    sketch_time_budget: float = field(default_factory=lambda: float(os.getenv("QEDAI_SKETCH_TIME_BUDGET", "1500")))
    sketch_max_tokens: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_MAX_TOKENS", "8192")))
    sketch_hole_samples: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_HOLE_SAMPLES", "4")))
    sketch_hole_time_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_SKETCH_HOLE_TIME_BUDGET", "600"))
    )
    sketch_hole_parallelism: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_SKETCH_HOLE_PARALLELISM", "3"))
    )
    # Grounding.  The sketch prompt lists the declarations of the project files
    # the problem imports (ProofBench/Mathlib_Problems; nothing for miniF2F).
    sketch_library: bool = field(
        default_factory=lambda: os.getenv("QEDAI_SKETCH_LIBRARY", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    sketch_library_limit: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_SKETCH_LIBRARY_LIMIT", "40"))
    )
    # Every declaration name of the Lean environment, one per line
    # (scripts/build_name_index.py).  When set, a sketch Lean rejects for an
    # unknown identifier is revised with the closest existing names.
    name_index_path: str = field(default_factory=lambda: os.getenv("QEDAI_NAME_INDEX", "").strip())
    # Refutation: before the prover spends samples on a gap, a short Lean check
    # looks for a counterexample (`plausible`, then `decide` / `norm_num` on the
    # negation).  A refuted gap is dropped and its sketch redone once with the
    # counterexample.
    sketch_refute: bool = field(
        default_factory=lambda: os.getenv("QEDAI_SKETCH_REFUTE", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    sketch_refute_timeout: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_SKETCH_REFUTE_TIMEOUT", "60"))
    )
    # V2 stage 2 (docs/ARCHITECTURE_V2.md): the sketch model first writes the
    # proof in words, and the sketch follows it; the steps' comments give the
    # natural-language side of every gap.  0: sketch straight from the statement.
    sketch_informal_proof: bool = field(
        default_factory=lambda: os.getenv("QEDAI_SKETCH_INFORMAL_PROOF", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )
    sketch_informal_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_SKETCH_INFORMAL_MAX_TOKENS", "0"))  # 0: sketch_max_tokens
    )
    # V2 stage 5: a gap the prover leaves open goes to the tactic search (PGTM
    # retrieval, then DPPS) before it is sketched again.  0: prover only.
    sketch_search_gaps: bool = field(
        default_factory=lambda: os.getenv("QEDAI_SKETCH_SEARCH", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    sketch_search_time_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_SKETCH_SEARCH_TIME_BUDGET", "300"))
    )
    # V2 stages 6 and 7 on the sketch's gaps: the prover keeps up to
    # QEDAI_SKETCH_GAP_PROOFS verified proofs per gap; the Convergence Matcher
    # assembles their combinations (Lean checks every prefix; at most
    # QEDAI_SKETCH_ASSEMBLY_CALLS checks, beam QEDAI_SKETCH_ASSEMBLY_BEAM, at most
    # QEDAI_SKETCH_ASSEMBLY_CHAINS complete assemblies) and the Pareto selector
    # orders them for the final check (at most QEDAI_SKETCH_ASSEMBLY_CHECKS).
    # QEDAI_SKETCH_SELECT=0: the first proof of every gap is pasted in, as before.
    sketch_gap_proofs: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_GAP_PROOFS", "2")))
    sketch_select: bool = field(
        default_factory=lambda: os.getenv("QEDAI_SKETCH_SELECT", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    sketch_assembly_calls: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_ASSEMBLY_CALLS", "16")))
    sketch_assembly_beam: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_ASSEMBLY_BEAM", "2")))
    sketch_assembly_chains: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_ASSEMBLY_CHAINS", "3")))
    sketch_assembly_checks: int = field(default_factory=lambda: int(os.getenv("QEDAI_SKETCH_ASSEMBLY_CHECKS", "3")))
    sketch_assembly_time_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_SKETCH_ASSEMBLY_TIME_BUDGET", "240"))
    )
    # V2 stage 9, the refinement loop (backend/src/steps/refinement.py): after
    # the prover and the sketch stage fail, their closest candidates are
    # repaired by rule (SERA), then by the reasoning model with notes on what
    # failed, and finally the notes go back to the sketch stage once (replan).
    refine_enabled: bool = field(
        default_factory=lambda: os.getenv("QEDAI_REFINE", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    refine_rule_repairs: int = field(default_factory=lambda: int(os.getenv("QEDAI_REFINE_RULE_REPAIRS", "4")))
    refine_rounds: int = field(default_factory=lambda: int(os.getenv("QEDAI_REFINE_ROUNDS", "6")))
    refine_candidates: int = field(default_factory=lambda: int(os.getenv("QEDAI_REFINE_CANDIDATES", "2")))
    refine_time_budget: float = field(default_factory=lambda: float(os.getenv("QEDAI_REFINE_TIME_BUDGET", "600")))
    refine_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_REFINE_MAX_TOKENS", "0"))  # 0: sketch_max_tokens
    )
    # Who repairs at level 2: "sketch" (the reasoning model, with notes) or
    # "prover" (the whole-proof prover, one self-correction turn in the format it
    # was trained on; falls back to the sketch model when the arm has no prover).
    refine_model: str = field(
        default_factory=lambda: os.getenv("QEDAI_REFINE_MODEL", "sketch").strip().lower() or "sketch"
    )
    refine_replan: bool = field(
        default_factory=lambda: os.getenv("QEDAI_REFINE_REPLAN", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    replan_time_budget: float = field(default_factory=lambda: float(os.getenv("QEDAI_REPLAN_TIME_BUDGET", "600")))
    # QEDAI_PIPELINE_MODE=loop, the baseline QEDAI has to beat: the sketch
    # model alone, writing a proof and repairing it with Lean's messages and
    # notes, round after round, for the same budget as the QEDAI arm.
    loop_rounds: int = field(default_factory=lambda: int(os.getenv("QEDAI_LOOP_ROUNDS", "30")))
    loop_time_budget: float = field(default_factory=lambda: float(os.getenv("QEDAI_LOOP_TIME_BUDGET", "3000")))
    loop_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_LOOP_MAX_TOKENS", "0"))  # 0: sketch_max_tokens
    )

    # Proof Generation
    max_proof_depth: int = 10
    # Convergence needs every subgoal proved, so keep plans small.
    max_subgoals: int = 6
    timeout_ms: int = 300000
    max_iterations: int = 100

    # Vector Database
    enable_vector_db: bool = True
    vector_db_path: str = "./data/vector_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.7
    # Noise floor for premise retrieval (PGTM and the DPPS stagnation refresh).
    # Scores are 1 / (1 + squared L2 distance) of unit embeddings, so 0.4 is a
    # cosine similarity of about 0.25. On miniF2F queries against the Mathlib
    # corpus no top-1 score reaches 0.7, so premise retrieval cannot use the
    # exemplar threshold above; see docs/PGTM_LEMMA_CORPUS.md.
    premise_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_PREMISE_SIMILARITY_THRESHOLD", "0.4"))
    )

    # Reinforcement Learning
    enable_rl: bool = True
    rl_model_path: str = "./models/rl_model"
    her_buffer_size: int = 10000
    mcts_simulations: int = 1000

    # DPPS graph controller. Leave the profile empty for the deterministic
    # baseline; HEAT profiles require a trained qedai-heat-v1 checkpoint.
    dpps_architecture_profile: Optional[str] = field(
        default_factory=lambda: os.getenv("QEDAI_DPPS_ARCHITECTURE_PROFILE") or None
    )
    # Lean checks DPPS may spend per problem across all subgoals (PGTM splits
    # it between them).  600 suits fresh-process checking at ~20 s per check;
    # with the REPL (about a second per check) a few thousand fit in a
    # one-hour problem budget.
    dpps_compute_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_DPPS_COMPUTE_BUDGET", "600"))
    )
    # Partial-closure completion: when DPPS proves some subgoals but not all,
    # the proof model is asked to finish the root theorem around the verified
    # `have` blocks.  Samples per attempt, revision rounds, seconds per attempt.
    completion_samples: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_COMPLETION_SAMPLES", "4"))
    )
    completion_revisions: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_COMPLETION_REVISIONS", "1"))
    )
    completion_time_budget: float = field(
        default_factory=lambda: float(os.getenv("QEDAI_COMPLETION_TIME_BUDGET", "300"))
    )
    completion_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_COMPLETION_MAX_TOKENS", "8192"))
    )
    heat_checkpoint_path: Optional[str] = field(
        default_factory=lambda: os.getenv("QEDAI_HEAT_CHECKPOINT") or None
    )
    allow_encoder_fallback: bool = field(
        default_factory=lambda: os.getenv("QEDAI_ALLOW_ENCODER_FALLBACK", "true").lower() == "true"
    )

    # Lean Integration
    lean_executable: str = "lean"
    # Persistent Lean REPL for search-time checks (DPPS, convergence). Empty
    # keeps the fresh-process checker. See docs/LEAN_REPL.md.
    lean_repl_binary: str = field(
        default_factory=lambda: os.getenv("QEDAI_LEAN_REPL_BIN", "")
    )
    lean_repl_pool_size: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_LEAN_REPL_POOL", "2"))
    )
    lean_repl_max_commands: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_LEAN_REPL_MAX_COMMANDS", "200"))
    )
    lean_server_port: int = 8080
    lean_timeout: int = field(
        default_factory=lambda: int(os.getenv("QEDAI_LEAN_TIMEOUT", "300"))
    )

    # Web Interface
    web_host: str = "localhost"
    web_port: int = 3000
    enable_websocket: bool = True

    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/qedai.log"

    # Advanced Features
    enable_premise_retrieval: bool = True
    enable_neuro_symbolic_bridge: bool = True
    enable_hindsight_experience_replay: bool = True
    enable_mcts: bool = True

    def __post_init__(self):
        """Validate configuration after initialization"""
        self._validate_paths()
        self._validate_model_config()

    def _validate_paths(self):
        """Ensure required directories exist"""
        Path(self.vector_db_path).mkdir(parents=True, exist_ok=True)
        Path(self.rl_model_path).mkdir(parents=True, exist_ok=True)
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)

    def _validate_model_config(self):
        """Ensure required model configuration is present"""
        if not self.model_name:
            raise ValueError(
                "Missing required LLM model name. Set QEDAI_MODEL_NAME in your environment or .env file."
            )
        if not self.model_key:
            raise ValueError(
                "Missing required API key. Set OPENAI_API_KEY in your environment or .env file."
            )

    # Pipeline jobs that may run on their own model. Each reads
    # QEDAI_<ROLE>_MODEL_NAME / _MODEL_ENDPOINT / _API_KEY and falls back to
    # the main model for whatever is unset.
    MODEL_ROLES = ("formalizer", "planner", "dpps", "sketch")
    # A role without its own settings inherits from this one (else the main model).
    ROLE_FALLBACK = {"sketch": "dpps"}

    def for_role(self, role: str) -> 'AIConfig':
        """Return this config with the model overrides of one pipeline job."""
        if role not in self.MODEL_ROLES:
            raise ValueError(f"Unknown model role {role!r}")
        base = self.for_role(self.ROLE_FALLBACK[role]) if role in self.ROLE_FALLBACK else self
        prefix = f"QEDAI_{role.upper()}_"
        overrides: Dict[str, Any] = {
            name: value
            for name, value in (
                ("model_name", os.getenv(prefix + "MODEL_NAME", "").strip()),
                ("model_endpoint", os.getenv(prefix + "MODEL_ENDPOINT", "").strip()),
                ("model_key", os.getenv(prefix + "API_KEY", "").strip()),
                ("model_extra_body", os.getenv(prefix + "EXTRA_BODY", "").strip()),
            )
            if value
        }
        for suffix, name, cast in (("TEMPERATURE", "model_temperature", temperature_setting),
                                   ("TIMEOUT", "model_timeout", float),
                                   ("MAX_RETRIES", "model_max_retries", int)):
            value = os.getenv(prefix + suffix, "").strip()
            if value:
                overrides[name] = cast(value)
        api_format = os.getenv(prefix + "API_FORMAT", "").strip().lower()
        if api_format:
            overrides["model_api_format"] = api_format
        return replace(base, **overrides) if overrides else base

    def extra_body(self) -> Dict[str, Any]:
        """``model_extra_body`` parsed; a malformed value is a configuration error."""
        return _json_object(self.model_extra_body, "QEDAI_MODEL_EXTRA_BODY")

    def prover_extra_body_dict(self) -> Dict[str, Any]:
        """``prover_extra_body`` parsed; a malformed value is a configuration error."""
        return _json_object(self.prover_extra_body, "QEDAI_PROVER_EXTRA_BODY")

    def prover_configs(self) -> List['AIConfig']:
        """The whole-proof prover portfolio: this config's prover, then QEDAI_PROVER2_* ...

        Each further prover is configured like the first with its own prefix
        (``QEDAI_PROVER2_MODEL_NAME``, ``QEDAI_PROVER2_ENDPOINT``, ...); unset
        settings fall back to the first prover's, except the endpoint, which
        must be given.  At most four provers.
        """
        configs: List['AIConfig'] = [self] if self.prover_model_name else []
        for index in range(2, 5):
            prefix = f"QEDAI_PROVER{index}_"
            name = os.getenv(prefix + "MODEL_NAME", "").strip()
            if not name:
                continue
            endpoint = os.getenv(prefix + "ENDPOINT", "").strip()
            if not endpoint:
                raise ValueError(f"{prefix}MODEL_NAME is set but {prefix}ENDPOINT is not")
            overrides: Dict[str, Any] = {
                "prover_model_name": name,
                "prover_endpoint": endpoint,
                # The first prover's profile and extra body are not inherited:
                # they belong to a model family.
                "prover_prompt_profile": os.getenv(prefix + "PROMPT_PROFILE", "").strip(),
                "prover_extra_body": os.getenv(prefix + "EXTRA_BODY", "").strip(),
            }
            for suffix, attribute, cast in _PROVER_ENV_FIELDS:
                raw = os.getenv(prefix + suffix, "").strip()
                if raw:
                    overrides[attribute] = cast(raw)
            configs.append(replace(self, **overrides))
        return configs

    @classmethod
    def from_env(cls) -> 'AIConfig':
        """Create config from environment variables"""
        return cls(
            model_endpoint=os.getenv("QEDAI_MODEL_ENDPOINT", "https://api.openai.com/v1"),
            model_key=os.getenv("OPENAI_API_KEY", ""),
            model_name=os.getenv("QEDAI_MODEL_NAME", ""),
            max_proof_depth=int(os.getenv("QEDAI_MAX_PROOF_DEPTH", "10")),
            max_subgoals=int(os.getenv("QEDAI_MAX_SUBGOALS", "6")),
            timeout_ms=int(os.getenv("QEDAI_TIMEOUT_MS", "300000")),
            enable_vector_db=os.getenv("QEDAI_ENABLE_VECTOR_DB", "true").lower() == "true",
            vector_db_path=os.getenv("QEDAI_VECTOR_DB_PATH", "./data/vector_db"),
            embedding_model=os.getenv("QEDAI_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            premise_similarity_threshold=float(os.getenv("QEDAI_PREMISE_SIMILARITY_THRESHOLD", "0.4")),
            enable_rl=os.getenv("QEDAI_ENABLE_RL", "true").lower() == "true",
            dpps_architecture_profile=os.getenv("QEDAI_DPPS_ARCHITECTURE_PROFILE") or None,
            dpps_compute_budget=float(os.getenv("QEDAI_DPPS_COMPUTE_BUDGET", "600")),
            heat_checkpoint_path=os.getenv("QEDAI_HEAT_CHECKPOINT") or None,
            allow_encoder_fallback=os.getenv("QEDAI_ALLOW_ENCODER_FALLBACK", "true").lower() == "true",
            lean_executable=os.getenv("QEDAI_LEAN_EXECUTABLE", "lean"),
            lean_repl_binary=os.getenv("QEDAI_LEAN_REPL_BIN", ""),
            lean_repl_pool_size=int(os.getenv("QEDAI_LEAN_REPL_POOL", "2")),
            lean_repl_max_commands=int(os.getenv("QEDAI_LEAN_REPL_MAX_COMMANDS", "200")),
            lean_timeout=int(os.getenv("QEDAI_LEAN_TIMEOUT", "300")),
            web_host=os.getenv("QEDAI_WEB_HOST", "localhost"),
            web_port=int(os.getenv("QEDAI_WEB_PORT", "3000")),
            log_level=os.getenv("QEDAI_LOG_LEVEL", "INFO"),
            log_file=os.getenv("QEDAI_LOG_FILE", "./logs/qedai.log"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "model_endpoint": self.model_endpoint,
            "model_name": self.model_name,
            "prover_model_name": self.prover_model_name,
            "prover_endpoint": self.prover_endpoint,
            "prover_samples": self.prover_samples,
            "prover_revisions": self.prover_revisions,
            "prover_max_tokens": self.prover_max_tokens,
            "prover_context_tokens": self.prover_context_tokens,
            "prover_temperature": self.prover_temperature,
            "prover_time_budget": self.prover_time_budget,
            "prover_verify_parallelism": self.prover_verify_parallelism,
            "prover_max_retries": self.prover_max_retries,
            "prover_api_format": self.prover_api_format,
            "prover_prompt_profile": self.prover_prompt_profile,
            "prover_extra_body": self.prover_extra_body,
            "pipeline_mode": self.pipeline_mode,
            "fallback_strategy": self.fallback_strategy,
            "max_proof_depth": self.max_proof_depth,
            "max_subgoals": self.max_subgoals,
            "timeout_ms": self.timeout_ms,
            "enable_vector_db": self.enable_vector_db,
            "vector_db_path": self.vector_db_path,
            "embedding_model": self.embedding_model,
            "premise_similarity_threshold": self.premise_similarity_threshold,
            "enable_rl": self.enable_rl,
            "dpps_architecture_profile": self.dpps_architecture_profile,
            "dpps_compute_budget": self.dpps_compute_budget,
            "completion_samples": self.completion_samples,
            "completion_revisions": self.completion_revisions,
            "completion_time_budget": self.completion_time_budget,
            "completion_max_tokens": self.completion_max_tokens,
            "heat_checkpoint_path": self.heat_checkpoint_path,
            "allow_encoder_fallback": self.allow_encoder_fallback,
            "lean_executable": self.lean_executable,
            "lean_repl_binary": self.lean_repl_binary,
            "lean_repl_pool_size": self.lean_repl_pool_size,
            "lean_timeout": self.lean_timeout,
            "web_host": self.web_host,
            "web_port": self.web_port,
            "log_level": self.log_level,
            "log_file": self.log_file,
        }

    def save(self, path: str):
        """Save config to JSON file"""
        import json
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'AIConfig':
        """Load config from JSON file"""
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)


@dataclass
class ProofConfig:
    """Configuration specific to proof generation"""
    # Decomposition
    max_decomposition_depth: int = 5
    enable_subgoal_parallelization: bool = True

    # Strategy Selection
    strategy_selection_method: str = "neuro_symbolic"  # "neuro_symbolic", "rl", "mcts"
    strategy_confidence_threshold: float = 0.8

    # Tactic Generation
    max_tactics_per_subgoal: int = 10
    enable_tactic_chaining: bool = True
    enable_tactic_optimization: bool = True

    # Verification
    verify_each_subgoal: bool = True
    verification_timeout: int = 30
    enable_proof_optimization: bool = True


@dataclass
class LeanConfig:
    """Configuration for Lean integration"""
    # Server Configuration
    server_host: str = "localhost"
    server_port: int = 8080
    server_timeout: int = 60

    # Lean Executable
    lean_executable: str = "lean"

    # Proof Verification
    verify_proof_syntax: bool = True
    verify_proof_semantics: bool = True
    enable_proof_optimization: bool = True

    # Lean Environment
    lean_path: Optional[str] = None
    mathlib_path: Optional[str] = None
    custom_imports: List[str] = field(default_factory=list)

    # Error Handling
    max_error_retries: int = 3
    enable_error_recovery: bool = True
