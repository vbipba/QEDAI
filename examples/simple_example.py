#!/usr/bin/env python3
"""
Simple example demonstrating QEDAI functionality

This example shows how to use the QEDAI system to solve a basic mathematical problem.
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from backend.src.utils.config import AIConfig


def main():
    """Run a simple example"""
    print("🤖 QEDAI - Simple Example")
    print("=" * 40)

    # Create a minimal configuration
    config = AIConfig()
    config.model_key = "test-key"  # This would be your actual API key
    config.model_endpoint = "https://api.openai.com/v1"
    config.enable_vector_db = True
    config.enable_rl = False  # Disable for faster execution
    config.enable_mcts = False  # Disable for faster execution
    config.timeout_ms = 60000  # 1 minute timeout

    # Initialize QEDAI system
    print("🔧 Initializing QEDAI system...")
    try:
        from backend.src.core.qedai_orchestrator import QEDAIOrchestrator

        qedai = QEDAIOrchestrator(config)
        print("✅ QEDAI system initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize QEDAI: {e}")
        print("\n💡 This is expected without proper dependencies installed.")
        print("💡 Please follow the installation guide in INSTALLATION.md")
        return

    # Example problems to try
    example_problems = [
        "Prove that 2 + 2 = 4",
        "Show that the sum of two even numbers is even",
        "Prove that the square root of 4 is 2",
        "Show that every integer is either even or odd"
    ]

    print(f"\n📝 Available example problems:")
    for i, problem in enumerate(example_problems, 1):
        print(f"   {i}. {problem}")

    print(f"\n💡 To run this example with a real problem:")
    print(f"   python main.py --problem \"{example_problems[0]}\"")

    print(f"\n💡 To run in interactive mode:")
    print(f"   python main.py --interactive")

    print(f"\n💡 To start the web interface:")
    print(f"   python main.py --web")

    print("\n🎯 Example completed!")


if __name__ == "__main__":
    main()
