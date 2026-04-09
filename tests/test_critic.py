"""
Тести для Critic Agent.
Перевіряємо якість критики та правильність verdict.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from agents.critic import run_critic
from schemas import CritiqueResult
from conftest import AnthropicJudge


judge = AnthropicJudge()

# Метрика якості критики
critique_quality = GEval(
    name="Critique Quality",
    evaluation_steps=[
        "Check that the critique identifies specific issues, not vague complaints like 'needs improvement'",
        "Check that revision_requests are actionable (researcher can act on them)",
        "If verdict is APPROVE, gaps list should be empty or contain only minor items",
        "If verdict is REVISE, there must be at least one specific revision_request",
        "Check that the evaluation covers freshness, completeness, and structure dimensions",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)

# Метрика для перевірки APPROVE вердикту
approve_quality = GEval(
    name="Approve Verdict Quality",
    evaluation_steps=[
        "Check that when verdict is APPROVE, the strengths list is non-empty",
        "Check that approved research has is_fresh=True, is_complete=True, is_well_structured=True",
        "Penalize if APPROVE is given to clearly incomplete research",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)


GOOD_FINDINGS = """
Research on RAG approaches:

web_search('naive RAG approach 2024'):
1. Naive RAG: Basic chunking approach splitting documents into 512-token chunks
   URL: https://example.com/naive-rag
   Fixed-size chunking with cosine similarity search. Fast but loses context.

web_search('sentence window retrieval RAG 2024'):
2. Sentence-Window RAG: Indexes individual sentences, returns surrounding context
   URL: https://example.com/sentence-window
   Improves answer quality by 22.7% in Answer Relevancy vs Naive RAG.

knowledge_search('RAG retrieval comparison'):
[1] Source: rag_overview.txt
Naive RAG uses fixed chunks. Sentence-window indexes sentences but returns windows.
Parent-child uses hierarchical structure for best quality.

Summary: Three main approaches differ in granularity and context preservation.
Naive: simple but loses context. Sentence-window: precise search + context.
Parent-child: best quality with hierarchical structure.
"""

POOR_FINDINGS = """
RAG stands for Retrieval Augmented Generation.
There are some approaches to RAG.
They have pros and cons.
"""


def test_critique_approve_good_research():
    """Critic має дати APPROVE для якісного дослідження."""
    critique = run_critic(GOOD_FINDINGS, "Compare naive RAG vs sentence-window retrieval")

    critique_text = f"""Verdict: {critique.verdict}
Is fresh: {critique.is_fresh}
Is complete: {critique.is_complete}
Is well structured: {critique.is_well_structured}
Strengths: {critique.strengths}
Gaps: {critique.gaps}
Revision requests: {critique.revision_requests}"""

    test_case = LLMTestCase(
        input=f"Evaluate this research:\n{GOOD_FINDINGS[:500]}",
        actual_output=critique_text,
    )
    assert_test(test_case, [critique_quality])


def test_critique_revise_poor_research():
    """Critic має дати REVISE для поганого дослідження."""
    critique = run_critic(POOR_FINDINGS, "Compare naive RAG vs sentence-window retrieval")

    assert critique.verdict == "REVISE", f"Expected REVISE for poor research, got {critique.verdict}"
    assert len(critique.revision_requests) > 0, "Should have revision requests for poor research"

    critique_text = f"""Verdict: {critique.verdict}
Revision requests: {critique.revision_requests}
Gaps: {critique.gaps}"""

    test_case = LLMTestCase(
        input=f"Evaluate this research:\n{POOR_FINDINGS}",
        actual_output=critique_text,
    )
    assert_test(test_case, [critique_quality])


def test_critique_actionable_feedback():
    """Revision requests мають бути конкретними та actionable."""
    critique = run_critic(POOR_FINDINGS, "Explain parent-child RAG retrieval")

    critique_text = f"""Verdict: {critique.verdict}
Revision requests: {critique.revision_requests}
Gaps: {critique.gaps}"""

    actionable_metric = GEval(
        name="Actionable Feedback",
        evaluation_steps=[
            "Check that each revision request starts with an action verb (Find, Add, Search, Include, etc.)",
            "Check that revision requests are specific enough for a researcher to act on",
            "Penalize vague requests like 'improve the research' or 'add more detail'",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=judge,
        threshold=0.6,
    )

    test_case = LLMTestCase(
        input="Evaluate poor research on parent-child RAG",
        actual_output=critique_text,
    )
    assert_test(test_case, [actionable_metric])
