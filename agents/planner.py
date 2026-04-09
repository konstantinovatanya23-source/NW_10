"""
Planner Agent — декомпозує запит у структурований ResearchPlan.
Робить попередній пошук щоб зрозуміти домен, потім повертає план.
"""
import json
import anthropic
from schemas import ResearchPlan
from tools import web_search, knowledge_search
from config import settings, PLANNER_PROMPT


client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

TOOLS_SCHEMA = [
    {
        "name": "web_search",
        "description": "Search the internet to understand the research domain",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "knowledge_search",
        "description": "Search local knowledge base",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "create_plan",
        "description": "Create the final structured research plan",
        "input_schema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "search_queries": {"type": "array", "items": {"type": "string"}},
                "sources_to_check": {"type": "array", "items": {"type": "string"}},
                "output_format": {"type": "string"}
            },
            "required": ["goal", "search_queries", "sources_to_check", "output_format"]
        }
    }
]


def run_planner(request: str) -> ResearchPlan:
    """Запускає Planner Agent і повертає ResearchPlan."""
    messages = [{"role": "user", "content": f"Create a research plan for: {request}"}]

    for _ in range(6):
        response = client.messages.create(
            model=settings.model_name,
            max_tokens=2048,
            system=PLANNER_PROMPT,
            tools=TOOLS_SCHEMA,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type == "tool_use":
                if block.name == "web_search":
                    result = web_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Planner] web_search(\"{block.input['query']}\")")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "knowledge_search":
                    result = knowledge_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Planner] knowledge_search(\"{block.input['query']}\")")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "create_plan":
                    data = block.input
                    plan = ResearchPlan(
                        goal=data["goal"],
                        search_queries=data["search_queries"],
                        sources_to_check=data["sources_to_check"],
                        output_format=data["output_format"],
                    )
                    return plan

        if not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    # Fallback
    return ResearchPlan(
        goal=request,
        search_queries=[request],
        sources_to_check=["web", "knowledge_base"],
        output_format="Structured markdown report",
    )
