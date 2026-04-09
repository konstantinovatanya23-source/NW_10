"""
Тести для Research Agent.
Перевіряємо groundedness відповіді.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepeval import assert_test
from deepeval.metrics import GEval, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from agents.planner import run_planner
from agents.research import run_researcher
from schemas import ResearchPlan
from conftest import AnthropicJudge


judge = AnthropicJudge()

# Метрика groundedness
groundedness_metric = GEval(
    name="Groundedness",
    evaluation_steps=[
        "Extract every factual claim from 'actual output'",
        "For each claim, check if it appears to be based on actual research (not just LLM knowledge)",
        "Check if the output mentions specific sources, URLs, or document references",
        "Penalize if all content seems to come only from LLM training data without any retrieval",
        "Score higher if findings reference specific tools used (web_search, knowledge_search results)",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
    ],
    model=judge,
    threshold=0.6,
)

# Метрика повноти дослідження
research_completeness = GEval(
    name="Research Completeness",
    evaluation_steps=[
        "Check that the research covers the main topic from the input",
        "Check that multiple aspects of the topic are addressed",
        "Penalize if the research is too shallow (only 1-2 sentences per aspect)",
        "Check that the findings are organized and structured",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.6,
)

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.6,
    model=judge,
)


def test_research_grounded_rag():
    """Researcher має надати обґрунтовану відповідь про RAG підходи."""
    plan = ResearchPlan(
        goal="Compare naive RAG and sentence-window retrieval approaches",
        search_queries=["naive RAG approach", "sentence window retrieval RAG"],
        sources_to_check=["web", "knowledge_base"],
        output_format="Comparison report with pros and cons"
    )

    findings = run_researcher(plan)

    test_case = LLMTestCase(
        input="Compare naive RAG and sentence-window retrieval approaches",
        actual_output=findings[:3000],
    )
    assert_test(test_case, [groundedness_metric])


def test_research_completeness():
    """Researcher має покрити всі аспекти запиту."""
    plan = ResearchPlan(
        goal="Explain hybrid search in RAG systems",
        search_queries=["hybrid search RAG BM25 semantic", "hybrid retrieval implementation"],
        sources_to_check=["web", "knowledge_base"],
        output_format="Technical explanation with examples"
    )

    findings = run_researcher(plan)

    assert len(findings) > 200, "Research findings should be substantial"

    test_case = LLMTestCase(
        input="Explain hybrid search in RAG systems",
        actual_output=findings[:3000],
    )
    assert_test(test_case, [research_completeness])


def test_research_relevancy():
    """Researcher має надати релевантну відповідь."""
    plan = ResearchPlan(
        goal="What are RAG evaluation metrics?",
        search_queries=["RAG evaluation metrics RAGAS", "RAG answer relevancy groundedness"],
        sources_to_check=["web", "knowledge_base"],
        output_format="List of metrics with descriptions"
    )

    findings = run_researcher(plan)

    test_case = LLMTestCase(
        input="What are RAG evaluation metrics?",
        actual_output=findings[:3000],
    )
    assert_test(test_case, [answer_relevancy])
