"""
Logging utilities for QEDAI system
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import os


def setup_logger(
    name: str = "qedai",
    level: str = "INFO",
    log_file: Optional[str] = None,
    console_output: bool = True
) -> logging.Logger:
    """
    Set up a logger with both file and console output
    
    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (optional)
        console_output: Whether to output to console
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Prevent duplicate handlers
    if logger.handlers:
        return logger
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console_output:
        import sys
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class BaseQEDAILogger:
    """Base class for specialized QEDAI loggers"""
    
    def __init__(self, logger: Optional[logging.Logger] = None, name: str = "qedai"):
        self.logger = logger or setup_logger(name)
    
    def log_error(self, error: Exception, context: str = ""):
        """Log errors with context"""
        self.logger.error(f"Error in {context}: {str(error)}")
        self.logger.debug(f"Error details: {error}", exc_info=True)
    
    def info(self, msg: str):
        self.logger.info(msg)
        
    def debug(self, msg: str):
        self.logger.debug(msg)
        
    def warning(self, msg: str):
        self.logger.warning(msg)
        
    def error(self, msg: str):
        self.logger.error(msg)


class ProofLogger(BaseQEDAILogger):
    """Specialized logger for proof generation activities"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        super().__init__(logger, "proof")
    
    def log_proof_start(self, problem: str, config: dict):
        """Log the start of proof generation"""
        self.logger.info(f"Starting proof generation for problem: {problem[:100]}...")
        self.logger.debug(f"Configuration: {config}")
    
    def log_formalization(self, lean_code: str, confidence: float):
        """Log formalization results"""
        self.logger.info(f"Formalization completed with confidence: {confidence:.2f}")
        self.logger.debug(f"Lean code: {lean_code[:200]}...")
    
    def log_decomposition(self, subgoals: list, strategy: str):
        """Log goal decomposition"""
        self.logger.info(f"Decomposed goal into {len(subgoals)} subgoals using strategy: {strategy}")
        for i, subgoal in enumerate(subgoals):
            self.logger.debug(f"Subgoal {i+1}: {subgoal}")
    
    def log_tactic_generation(self, tactics: list, subgoal_id: int):
        """Log tactic generation for a subgoal"""
        self.logger.info(f"Generated {len(tactics)} tactics for subgoal {subgoal_id}")
        for i, tactic in enumerate(tactics):
            self.logger.debug(f"Tactic {i+1}: {tactic}")
    
    def log_verification(self, result: bool, proof_length: int, verification_time: float):
        """Log proof verification results"""
        status = "SUCCESS" if result else "FAILED"
        self.logger.info(f"Proof verification {status}: {proof_length} lines, {verification_time:.2f}s")
    
    def log_performance(self, metrics: dict):
        """Log performance metrics"""
        for key, value in metrics.items():
            self.logger.info(f"Performance metric - {key}: {value}")


class LeanLogger(BaseQEDAILogger):
    """Logger for Lean server interactions"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        super().__init__(logger, "lean")
    
    def log_server_start(self, port: int):
        """Log Lean server startup"""
        self.logger.info(f"Starting Lean server on port {port}")
    
    def log_server_stop(self):
        """Log Lean server shutdown"""
        self.logger.info("Stopping Lean server")
    
    def log_request(self, method: str, params: dict):
        """Log Lean server requests"""
        self.logger.debug(f"Lean request: {method} - {params}")
    
    def log_response(self, method: str, result: dict, error: Optional[str] = None):
        """Log Lean server responses"""
        if error:
            self.logger.error(f"Lean response error for {method}: {error}")
        else:
            self.logger.debug(f"Lean response for {method}: {result}")
    
    def log_verification_start(self, lean_code: str):
        """Log proof verification start"""
        self.logger.info("Starting Lean proof verification")
        self.logger.debug(f"Lean code: {lean_code[:300]}...")
    
    def log_verification_result(self, success: bool, errors: list):
        """Log verification results"""
        if success:
            self.logger.info("Lean verification successful")
        else:
            self.logger.error(f"Lean verification failed with {len(errors)} errors")
            for error in errors:
                self.logger.error(f"Lean error: {error}")


class AILogger(BaseQEDAILogger):
    """Logger for AI model interactions"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        super().__init__(logger, "ai")
    
    def log_model_call(self, model: str, prompt_tokens: int, completion_tokens: int):
        """Log LLM API calls"""
        self.logger.info(f"LLM call: {model}, {prompt_tokens} prompt tokens, {completion_tokens} completion tokens")
    
    def log_model_response(self, response: str, confidence: float):
        """Log LLM responses"""
        self.logger.info(f"LLM response confidence: {confidence:.2f}")
        self.logger.debug(f"LLM response: {response[:200]}...")
    
    def log_vector_search(self, query: str, results: list, similarity_scores: list):
        """Log vector database searches"""
        self.logger.info(f"Vector search for: {query[:100]}...")
        self.logger.debug(f"Found {len(results)} results with scores: {similarity_scores}")
    
    def log_rl_action(self, state: dict, action: str, reward: float):
        """Log reinforcement learning actions"""
        self.logger.debug(f"RL action: {action}, reward: {reward}, state: {state}")
    
    def log_mcts_simulation(self, simulations: int, best_action: str, value: float):
        """Log MCTS simulation results"""
        self.logger.info(f"MCTS: {simulations} simulations, best action: {best_action}, value: {value:.3f}")


# Global logger instances
proof_logger = ProofLogger()
lean_logger = LeanLogger()
ai_logger = AILogger()


def get_logger(name: str) -> logging.Logger:
    """Get a logger by name"""
    return logging.getLogger(name)


def configure_global_loggers(config):
    """Configure all global loggers with the given configuration"""
    global proof_logger, lean_logger, ai_logger
    
    # Setup main logger
    main_logger = setup_logger(
        name="qedai",
        level=config.log_level,
        log_file=config.log_file
    )
    
    # Configure specialized loggers
    proof_logger = ProofLogger(main_logger)
    lean_logger = LeanLogger(main_logger)
    ai_logger = AILogger(main_logger)
    
    return main_logger
