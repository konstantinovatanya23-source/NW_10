# Homework Lesson 10 — Testing Multi-Agent System

Автоматизовані тести для мультиагентної системи з homework-lesson-8, використовуючи DeepEval.

## Структура тестів

```
tests/
  golden_dataset.json   # 15 golden examples (happy path + edge cases + failure cases)
  conftest.py           # Shared fixtures (AnthropicJudge, agent fixtures)
  test_planner.py       # Planner Agent tests (Plan Quality, Specificity)
  test_researcher.py    # Research Agent tests (Groundedness, Completeness)
  test_critic.py        # Critic Agent tests (Critique Quality, Actionable Feedback)
  test_tools.py         # Tool Correctness tests
  test_e2e.py           # End-to-end evaluation on golden dataset
```

## Метрики

| Метрика | Файл | Threshold |
|---------|------|-----------|
| Plan Quality (GEval) | test_planner.py | 0.7 |
| Plan Specificity (GEval) | test_planner.py | 0.6 |
| Groundedness (GEval) | test_researcher.py | 0.6 |
| Research Completeness (GEval) | test_researcher.py | 0.6 |
| Critique Quality (GEval) | test_critic.py | 0.7 |
| Actionable Feedback (GEval) | test_critic.py | 0.6 |
| Tool Correctness | test_tools.py | 0.5 |
| Correctness (GEval) | test_e2e.py | 0.5 |
| Answer Relevancy | test_e2e.py | 0.6 |
| Report Structure (GEval) | test_e2e.py | 0.6 |

## Встановлення

```bash
pip install -r requirements.txt
```

## Запуск

```bash
# Всі тести
deepeval test run tests/

# Конкретний файл
deepeval test run tests/test_planner.py

# З детальним виводом
deepeval test run tests/ -v
```

## Golden Dataset

15 прикладів розбиті на категорії:
- **happy_path** (6): типові дослідницькі запити
- **edge_case** (5): неоднозначні/широкі/мультимовні запити
- **failure_case** (3): запити поза доменом, безглузді запити
