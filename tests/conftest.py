"""
Shared fixtures and configuration for all tests.
"""
import sys
import os
import pytest

# Додаємо hw8 до шляху щоб імпортувати агентів
HW8_PATH = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HW8_PATH)

from deepeval.models.base_model import DeepEvalBaseLLM
import anthropic


class AnthropicJudge(DeepEvalBaseLLM):
    """
    Кастомна LLM-judge модель на базі Anthropic Claude.
    DeepEval підтримує кастомні моделі через цей інтерфейс.
    """

    def __init__(self):
        self.client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", "")
        )
        self.model_name = "claude-haiku-4-5"

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name


@pytest.fixture(scope="session")
def judge_model():
    """Спільна judge модель для всіх тестів."""
    return AnthropicJudge()


@pytest.fixture(scope="session")
def planner():
    """Planner агент з hw8."""
    from agents.planner import run_planner
    return run_planner


@pytest.fixture(scope="session")
def researcher():
    """Researcher агент з hw8."""
    from agents.research import run_researcher
    return run_researcher


@pytest.fixture(scope="session")
def critic():
    """Critic агент з hw8."""
    from agents.critic import run_critic
    return run_critic
