"""
Homework Lesson 8 — Multi-Agent Research System
Запуск: python main.py
"""
import sys
from pathlib import Path
from config import settings
from supervisor import run_supervisor


def check_setup():
    if not settings.anthropic_api_key:
        print("❌ ANTHROPIC_API_KEY not set in .env")
        sys.exit(1)
    if not Path(settings.index_dir).exists():
        print(f"⚠️  Knowledge base index not found.")
        print(f"   Run: python ingest.py  (or continue without local KB)")


def main():
    print("=" * 60)
    print("🔬 Multi-Agent Research System")
    print("   Supervisor → Planner → Researcher → Critic → HITL")
    print("=" * 60)

    check_setup()

    print(f"✅ Model: {settings.model_name}")
    print(f"✅ Max revisions: {settings.max_revisions}")
    print(f"📁 Reports: {settings.output_dir}/")
    print("\nType your research request. Commands: 'exit' to quit\n")
    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "вихід"):
            print("Goodbye!")
            break

        try:
            result = run_supervisor(user_input)
            print(f"\n{'='*60}")
            print(f"Agent: {result}")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
