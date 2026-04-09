"""
End-to-end тести на golden dataset.
Запускає повний pipeline і оцінює якість відповідей.
"""
import pytest
import json
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepeval import assert_test, evaluate
from deepeval.metrics import GEval, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from conftest import AnthropicJudge

judge = AnthropicJudge()

# Завантажуємо golden dataset
DATASET_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    GOLDEN_DATASET = json.load(f)

HAPPY_PATH = [ex for ex in GOLDEN_DATASET if ex["category"] == "happy_path"]
EDGE_CASES = [ex for ex in GOLDEN_DATASET if ex["category"] == "edge_case"]
FAILURE_CASES = [ex for ex in GOLDEN_DATASET if ex["category"] == "failure_case"]

# Метрики
answer_relevancy = AnswerRelevancyMetric(threshold=0.6, model=judge)

correctness_metric = GEval(
    name="Correctness",
    evaluation_steps=[
        "Check whether the facts in 'actual output' contradict 'expected output'",
        "Penalize omission of critical details mentioned in expected output",
        "Different wording of the same concept is acceptable",
        "Score 1.0 if actual output covers all key points from expected output",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    model=judge,
    threshold=0.5,
)

# Кастомна бізнес-метрика: чи є структура звіту
report_structure_metric = GEval(
    name="Report Structure",
    evaluation_steps=[
        "Check that the output has clear sections or paragraphs",
        "Check that the output addresses the research question directly",
        "Check that the output provides actionable or informative content",
        "Penalize one-sentence responses for complex research questions",
        "Check that technical terms are explained when used",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.6,
)


def run_pipeline(user_input: str) -> str:
    """Запускає повний pipeline і повертає вміст збереженого звіту."""
    import builtins
    import glob
    original_input = builtins.input
    builtins.input = MagicMock(return_value="approve")

    try:
        from supervisor import run_supervisor
        run_supervisor(user_input)

        # Читаємо останній збережений звіт
        output_dir = "output"
        reports = glob.glob(f"{output_dir}/*.md")
        if reports:
            latest = max(reports, key=os.path.getmtime)
            with open(latest, "r", encoding="utf-8") as f:
                return f.read()
        return "No report generated"
    except Exception as e:
        return f"Pipeline error: {str(e)}"
    finally:
        builtins.input = original_input


# ============================================================
# Happy path тести
# ============================================================

def test_e2e_happy_path_rag_comparison():
    """E2E тест для типового запиту про порівняння RAG."""
    example = HAPPY_PATH[0]

    result = run_pipeline(example["input"])

    test_case = LLMTestCase(
        input=example["input"],
        actual_output=result,
        expected_output=example["expected_output"],
    )
    assert_test(test_case, [correctness_metric, answer_relevancy])


def test_e2e_happy_path_metrics():
    """E2E тест для запиту про метрики RAG."""
    example = next(ex for ex in HAPPY_PATH if "metrics" in ex["input"].lower())

    result = run_pipeline(example["input"])

    test_case = LLMTestCase(
        input=example["input"],
        actual_output=result,
        expected_output=example["expected_output"],
    )
    assert_test(test_case, [correctness_metric])


# ============================================================
# Edge case тести
# ============================================================

def test_e2e_edge_case_vague_query():
    """E2E тест для розпливчастого запиту."""
    example = next(ex for ex in EDGE_CASES if ex["input"] == "RAG")

    result = run_pipeline(example["input"])

    test_case = LLMTestCase(
        input=example["input"],
        actual_output=result,
    )

    vague_handling = GEval(
        name="Vague Query Handling",
        evaluation_steps=[
            "Check that the system provides some useful response even for vague queries",
            "Accept if system asks for clarification",
            "Accept if system provides general overview of the topic",
            "Penalize completely empty or error responses",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=judge,
        threshold=0.5,
    )
    assert_test(test_case, [vague_handling])


# ============================================================
# Full golden dataset evaluation
# ============================================================

def test_golden_dataset_batch():
    """Запускає оцінку на всьому golden dataset і зберігає результати."""
    results = []
    passed = 0
    total = len(GOLDEN_DATASET[:5])  # Беремо перших 5 щоб не витрачати багато токенів

    for example in GOLDEN_DATASET[:5]:
        result = run_pipeline(example["input"])

        test_case = LLMTestCase(
            input=example["input"],
            actual_output=result,
            expected_output=example["expected_output"],
        )

        try:
            correctness_metric.measure(test_case)
            score = correctness_metric.score
            passed_test = score >= correctness_metric.threshold
            if passed_test:
                passed += 1
        except Exception as e:
            score = 0.0
            passed_test = False

        results.append({
            "input": example["input"][:50],
            "category": example["category"],
            "score": score,
            "passed": passed_test,
        })

    pass_rate = passed / total if total > 0 else 0
    avg_score = sum(r["score"] for r in results) / len(results) if results else 0

    print(f"\n{'='*50}")
    print(f"Golden Dataset Results:")
    print(f"  Passed: {passed}/{total} ({pass_rate*100:.1f}%)")
    print(f"  Avg Correctness: {avg_score:.2f}")
    print(f"{'='*50}")
    for r in results:
        status = "✅" if r["passed"] else "❌"
        print(f"  {status} [{r['category']}] {r['input']}: {r['score']:.2f}")

    assert pass_rate >= 0.4, f"Pass rate {pass_rate:.1%} is too low (expected >= 40%)"


def test_report_structure_quality():
    """Перевіряє структуру звіту для happy path прикладів."""
    example = HAPPY_PATH[1]
    result = run_pipeline(example["input"])

    test_case = LLMTestCase(
        input=example["input"],
        actual_output=result,
    )
    assert_test(test_case, [report_structure_metric])
