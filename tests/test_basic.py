"""
Basic tests for QEDAI system components
"""

import pytest
import asyncio
from backend.src.utils.config import AIConfig
from backend.src.formalizer.llm_formalizer import LLMFormalizer, FormalizationResult
from backend.src.planner.proof_planner import ProofPlanner, PlanningResult
from backend.src.vector_db.lemma_retrieval import LemmaRetriever, Lemma

import os
from dotenv import load_dotenv
load_dotenv()

model_name = os.getenv("QEDAI_MODEL_NAME")

class TestLLMFormalizer:
    """Test the LLM formalizer component"""
    
    def test_formalizer_initialization(self):
        """Test that LLM formalizer can be initialized"""
        config = AIConfig()
        config.model_key = "test-key"  # Mock key for testing
        
        formalizer = LLMFormalizer(config)
        assert formalizer is not None
        assert formalizer.config == config
    
    def test_formalization_result_structure(self):
        """Test that formalization results have correct structure"""
        result = FormalizationResult(
            lean_skeleton="theorem test : true := by trivial",
            identified_concepts=["logic", "truth"],
            required_imports=["Mathlib"],
            confidence_score=0.8
        )
        
        assert result.lean_skeleton == "theorem test : true := by trivial"
        assert result.identified_concepts == ["logic", "truth"]
        assert result.required_imports == ["Mathlib"]
        assert result.confidence_score == 0.8


class TestProofPlanner:
    """Test the proof planner component"""
    
    def test_planner_initialization(self):
        """Test that proof planner can be initialized"""
        config = AIConfig()
        from backend.src.utils.config import ProofConfig
        proof_config = ProofConfig()
        
        planner = ProofPlanner(config, proof_config)
        assert planner is not None
        assert planner.config == config
        assert planner.proof_config == proof_config
    
    def test_planning_result_structure(self):
        """Test that planning results have correct structure"""
        subgoals = [
            {"id": 0, "statement": "Prove A", "dependencies": []},
            {"id": 1, "statement": "Prove B", "dependencies": [0]}
        ]
        
        result = PlanningResult(
            subgoals=subgoals,
            strategy="neuro_symbolic",
            confidence=0.8,
            dependencies=[(0, 1)],
            estimated_complexity=2
        )
        
        assert result.subgoals == subgoals
        assert result.strategy == "neuro_symbolic"
        assert result.confidence == 0.8
        assert result.dependencies == [(0, 1)]
        assert result.estimated_complexity == 2


class TestLemmaRetriever:
    """Test the lemma retrieval component"""
    
    def test_lemma_structure(self):
        """Test that lemmas have correct structure"""
        lemma = Lemma(
            id="test_lemma",
            statement="For all x, x = x",
            proof="reflexivity",
            tags=["logic", "equality"],
            complexity=1,
            source="Basic Logic",
            dependencies=[]
        )
        
        assert lemma.id == "test_lemma"
        assert lemma.statement == "For all x, x = x"
        assert lemma.tags == ["logic", "equality"]
        assert lemma.complexity == 1
    
    def test_retriever_initialization(self):
        """Test that lemma retriever can be initialized"""
        retriever = LemmaRetriever(
            db_path="./test_db",
            embedding_model_name="all-MiniLM-L6-v2",
            similarity_threshold=0.7
        )
        
        assert retriever is not None
        assert retriever.db_path == "./test_db"
        assert retriever.similarity_threshold == 0.7


class TestAIConfig:
    """Test the AI configuration"""
    
    def test_config_initialization(self):
        """Test that AI config can be initialized with defaults"""
        config = AIConfig()
        
        assert config.model_endpoint == "https://api.openai.com/v1"
        assert config.model_name == model_name
        assert config.max_proof_depth == 10
        assert config.max_subgoals == 6  # convergence needs every subgoal proved
        assert config.timeout_ms == 300000
    
    def test_config_from_env(self, monkeypatch):
        """Test that config can be loaded from environment variables"""
        monkeypatch.setenv("QEDAI_MODEL_NAME", "gpt-3.5-turbo")
        monkeypatch.setenv("QEDAI_MAX_PROOF_DEPTH", "15")
        monkeypatch.setenv("QEDAI_ENABLE_VECTOR_DB", "false")
        
        config = AIConfig.from_env()
        
        assert config.model_name == "gpt-3.5-turbo"
        assert config.max_proof_depth == 15
        assert config.enable_vector_db == False
    
    def test_config_save_and_load(self, tmp_path):
        """Test that config can be saved and loaded"""
        config = AIConfig()
        config.model_name = "test-model"
        config.max_proof_depth = 5
        
        config_path = tmp_path / "test_config.json"
        config.save(str(config_path))
        
        loaded_config = AIConfig.load(str(config_path))
        
        assert loaded_config.model_name == "test-model"
        assert loaded_config.max_proof_depth == 5


class TestQEDAIIntegration:
    """Integration tests for QEDAI system"""
    
    @pytest.mark.asyncio
    async def test_qedai_basic_functionality(self):
        """Test basic QEDAI functionality without external dependencies"""
        # This test would require mocking external dependencies
        # For now, just test that the system can be initialized
        config = AIConfig()
        config.model_key = "test-key"  # Mock key
        
        # Import here to avoid circular imports in test setup
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
        
        # This would normally require actual LLM access, so we'll just test initialization
        # In a real test environment, you'd mock the external dependencies
        try:
            qedai = QEDAIOrchestrator(config)
            assert qedai is not None
            assert qedai.config == config
        except Exception as e:
            # Expected to fail without proper dependencies
            assert "test" in str(e).lower() or "mock" in str(e).lower()


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])
