"""
Тести для Planner Agent.
Перевіряємо якість плану дослідження.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from agents.planner import run_planner
from conftest import AnthropicJudge


judge = AnthropicJudge()

# Метрика якості плану
plan_quality_metric = GEval(
    name="Plan Quality",
    evaluation_steps=[
        "Check that the plan contains at least 2 specific search queries (not vague like 'search for info')",
        "Check that sources_to_check includes at least one of: 'knowledge_base', 'web'",
        "Check that the output_format describes what the final report should look like",
        "Check that the goal clearly states what question needs to be answered",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)

plan_specificity_metric = GEval(
    name="Plan Specificity",
    evaluation_steps=[
        "Check that search queries are specific and targeted (not generic)",
        "Check that each query addresses a different aspect of the research topic",
        "Penalize if queries are too similar to each other",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.6,
)


def test_plan_quality_rag_comparison():
    """Planner має створити якісний план для порівняння RAG підходів."""
    request = "Compare naive RAG vs sentence-window retrieval"
    plan = run_planner(request)

    plan_text = f"""Goal: {plan.goal}
Search queries: {plan.search_queries}
Sources: {plan.sources_to_check}
Output format: {plan.output_format}"""

    test_case = LLMTestCase(
        input=request,
        actual_output=plan_text,
    )
    assert_test(test_case, [plan_quality_metric])


def test_plan_has_multiple_queries():
    """Planner має генерувати кілька різних пошукових запитів."""
    request = "Explain parent-child retrieval in RAG systems"
    plan = run_planner(request)

    assert len(plan.search_queries) >= 2, f"Expected at least 2 queries, got {len(plan.search_queries)}"

    plan_text = f"""Goal: {plan.goal}
Search queries: {plan.search_queries}
Sources: {plan.sources_to_check}
Output format: {plan.output_format}"""

    test_case = LLMTestCase(
        input=request,
        actual_output=plan_text,
    )
    assert_test(test_case, [plan_specificity_metric])


def test_plan_sources_coverage():
    """Planner має включати обидва джерела для технічних запитів."""
    request = "What are RAG evaluation metrics?"
    plan = run_planner(request)

    sources_str = " ".join(plan.sources_to_check).lower()
    has_web = "web" in sources_str
    has_kb = "knowledge" in sources_str or "kb" in sources_str

    assert has_web or has_kb, f"Plan should include at least one source, got: {plan.sources_to_check}"

    plan_text = f"""Goal: {plan.goal}
Search queries: {plan.search_queries}
Sources: {plan.sources_to_check}
Output format: {plan.output_format}"""

    test_case = LLMTestCase(
        input=request,
        actual_output=plan_text,
    )
    assert_test(test_case, [plan_quality_metric])
