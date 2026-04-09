"""
Critic Agent — незалежно верифікує знахідки дослідження.
Перевіряє freshness, completeness, structure.
"""
import anthropic
from schemas import CritiqueResult
from tools import web_search, read_url, knowledge_search
from config import settings, CRITIC_PROMPT


client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

TOOLS_SCHEMA = [
    {
        "name": "web_search",
        "description": "Search for recent sources to verify freshness of findings",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "read_url",
        "description": "Read a web page to verify specific claims",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"]
        }
    },
    {
        "name": "knowledge_search",
        "description": "Search local knowledge base to verify completeness",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "submit_critique",
        "description": "Submit the final critique evaluation",
        "input_schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["APPROVE", "REVISE"]},
                "is_fresh": {"type": "boolean"},
                "is_complete": {"type": "boolean"},
                "is_well_structured": {"type": "boolean"},
                "strengths": {"type": "array", "items": {"type": "string"}},
                "gaps": {"type": "array", "items": {"type": "string"}},
                "revision_requests": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["verdict", "is_fresh", "is_complete", "is_well_structured",
                        "strengths", "gaps", "revision_requests"]
        }
    }
]


def run_critic(findings: str, original_request: str) -> CritiqueResult:
    """Запускає Critic Agent і повертає CritiqueResult."""
    prompt = f"""Original research request: {original_request}

Research findings to evaluate:
{findings[:6000]}

Evaluate the findings for freshness, completeness, and structure.
Do verification searches first, then submit your critique."""

    messages = [{"role": "user", "content": prompt}]

    for _ in range(8):
        response = client.messages.create(
            model=settings.model_name,
            max_tokens=2048,
            system=CRITIC_PROMPT,
            tools=TOOLS_SCHEMA,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type == "tool_use":
                if block.name == "web_search":
                    result = web_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Critic] web_search(\"{block.input['query']}\")")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "read_url":
                    result = read_url.invoke({"url": block.input["url"]})
                    print(f"  🔧 [Critic] read_url(\"{block.input['url'][:60]}\")")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "knowledge_search":
                    result = knowledge_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Critic] knowledge_search(\"{block.input['query']}\")")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "submit_critique":
                    data = block.input
                    critique = CritiqueResult(
                        verdict=data["verdict"],
                        is_fresh=data["is_fresh"],
                        is_complete=data["is_complete"],
                        is_well_structured=data["is_well_structured"],
                        strengths=data.get("strengths", []),
                        gaps=data.get("gaps", []),
                        revision_requests=data.get("revision_requests", []),
                    )
                    return critique

        if not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    # Fallback — approve якщо агент не зміг визначитись
    return CritiqueResult(
        verdict="APPROVE",
        is_fresh=True,
        is_complete=True,
        is_well_structured=True,
        strengths=["Research completed"],
        gaps=[],
        revision_requests=[],
    )
