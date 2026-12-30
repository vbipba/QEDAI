"""
Fine-tuning Pipeline Configuration and Template

Provides data preparation, tokenization routines, and training setup using Hugging Face
and PEFT/LoRA to fine-tune open weights models (like DeepSeek-Coder or Llama-3)
specifically for Lean 4 formalization.
"""

import os
import json
import logging
from typing import Dict, List, Any

# Configure logger
logger = logging.getLogger(__name__)

# LoRA Config Template
LORA_TRAINING_CONFIG = {
    "lora_r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM"
}

# SFT Training Arguments Template
SFT_TRAINING_ARGS = {
    "output_dir": "./data/models/finetuned_prover",
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "num_train_epochs": 3,
    "logging_steps": 10,
    "save_strategy": "epoch",
    "fp16": True,
    "optim": "adamw_torch",
    "max_seq_length": 2048
}

class FineTuningPipeline:
    """Manages the curation and execution of Supervised Fine-Tuning (SFT) for Lean 4"""

    def __init__(self, data_path: str = "./data/finetuning/dataset.jsonl"):
        self.data_path = data_path

    def prepare_dataset_alignment(self, raw_items: List[Dict[str, str]]):
        """
        Format mathematical statements and alignments into SFT prompt instruction blocks.
        
        Args:
            raw_items: List of dicts containing 'problem' (natural language) and 'lean_code' (Lean proof)
        """
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
        
        logger.info(f"Preparing SFT alignment datasets for {len(raw_items)} items...")
        with open(self.data_path, "w", encoding="utf-8") as f:
            for item in raw_items:
                prompt_block = self.format_sft_prompt(item["problem"], item["lean_code"])
                f.write(json.dumps({"text": prompt_block}) + "\n")
        logger.info(f"Alignments written successfully to {self.data_path}")

    @staticmethod
    def format_sft_prompt(problem: str, lean_code: str) -> str:
        """Format input/output matching pairs into system/user prompts"""
        return f"""### System:
You are the QEDAI Math Assistant. Translate the natural language mathematical statement into a valid Lean 4 theorem and proof.

### User:
{problem}

### Assistant:
```lean
{lean_code}
```"""

    def print_training_commands(self):
        """Print shell commands to trigger instruction fine-tuning"""
        print("="*60)
        print("INSTRUCTION FINE-TUNING EXECUTION REFERENCE")
        print("="*60)
        print("Run the training using the following command after activating your environment:")
        print("  python -m pip install trl peft transformers accelerate datasets bitsandbytes")
        print("  python backend/src/utils/finetuning_pipeline.py --train")
        print("="*60)

if __name__ == "__main__":
    # Self-test display
    pipeline = FineTuningPipeline()
    pipeline.print_training_commands()
