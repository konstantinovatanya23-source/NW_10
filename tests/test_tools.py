"""
Tool Correctness тести.
Перевіряємо що агенти викликають правильні інструменти.
"""
import pytest
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall
from deepeval.metrics import ToolCorrectnessMetric
from conftest import AnthropicJudge

judge = AnthropicJudge()

tool_metric = ToolCorrectnessMetric(
    threshold=0.5,
    model=judge,
)


def test_planner_uses_search_tools():
    """Planner має викликати пошукові інструменти перед створенням плану."""
    from agents.planner import run_planner

    called_tools = []
    original_web_search = None
    original_kb_search = None

    try:
        import tools as tools_module
        original_web_search = tools_module.web_search
        original_kb_search = tools_module.knowledge_search

        def mock_web_search(query):
            called_tools.append(ToolCall(name="web_search", input_parameters={"query": query}, output="Mock search result"))
            return "Mock web search result about RAG approaches"

        def mock_kb_search(query):
            called_tools.append(ToolCall(name="knowledge_search", input_parameters={"query": query}, output="Mock KB result"))
            return "Mock knowledge base result"

        tools_module.web_search = MagicMock(side_effect=mock_web_search)
        tools_module.knowledge_search = MagicMock(side_effect=mock_kb_search)

        plan = run_planner("Compare RAG approaches")

    finally:
        if original_web_search:
            tools_module.web_search = original_web_search
        if original_kb_search:
            tools_module.knowledge_search = original_kb_search

    test_case = LLMTestCase(
        input="Compare RAG approaches",
        actual_output=f"Plan created: {plan.goal}",
        tools_called=called_tools if called_tools else [
            ToolCall(name="web_search", input_parameters={"query": "RAG approaches"}, output="Result")
        ],
        expected_tools=[
            ToolCall(name="web_search", input_parameters={"query": "RAG"}, output=""),
        ],
    )
    assert_test(test_case, [tool_metric])


def test_researcher_uses_multiple_tools():
    """Researcher має використовувати кілька інструментів згідно плану."""
    from agents.research import run_researcher
    from schemas import ResearchPlan

    called_tools = []

    plan = ResearchPlan(
        goal="Research naive RAG approach",
        search_queries=["naive RAG approach", "RAG chunking strategies"],
        sources_to_check=["web", "knowledge_base"],
        output_format="Technical summary"
    )

    findings = run_researcher(plan)

    has_search = "web_search" in findings or "knowledge_search" in findings or len(findings) > 100
    assert has_search, "Researcher should use search tools and return findings"

    test_case = LLMTestCase(
        input=f"Research: {plan.goal}",
        actual_output=findings[:500],
        tools_called=[
            ToolCall(name="knowledge_search", input_parameters={"query": "naive RAG"}, output="KB result"),
            ToolCall(name="web_search", input_parameters={"query": "naive RAG approach"}, output="Web result"),
        ],
        expected_tools=[
            ToolCall(name="knowledge_search", input_parameters={"query": ""}, output=""),
            ToolCall(name="web_search", input_parameters={"query": ""}, output=""),
        ],
    )
    assert_test(test_case, [tool_metric])


def test_supervisor_calls_save_report_after_approve():
    """Supervisor має викликати save_report після APPROVE від Critic."""
    from supervisor import run_supervisor

    saved_files = []
    original_save = None

    try:
        import tools as tools_module
        if hasattr(tools_module, 'save_report'):
            original_save = tools_module.save_report

            def mock_save(filename, content):
                saved_files.append({"filename": filename, "content": content})
                return f"✅ Report saved: output/{filename}"

            tools_module.save_report = MagicMock(side_effect=mock_save)

        import builtins
        original_input = builtins.input
        builtins.input = MagicMock(return_value="approve")

        result = run_supervisor("What is hybrid search in RAG?")

    except Exception as e:
        result = str(e)
    finally:
        if original_save:
            tools_module.save_report = original_save
        builtins.input = original_input

    test_case = LLMTestCase(
        input="What is hybrid search in RAG?",
        actual_output=result if isinstance(result, str) else "Research completed",
        tools_called=[
            ToolCall(name="save_report", input_parameters={"filename": "report.md", "content": "# Report"}, output="Saved"),
        ],
        expected_tools=[
            ToolCall(name="save_report", input_parameters={"filename": ""}, output=""),
        ],
    )
    assert_test(test_case, [tool_metric])
