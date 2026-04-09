"""
Research Agent — виконує план дослідження.
Перевикористовує інструменти з hw5.
"""
import anthropic
from schemas import ResearchPlan
from tools import web_search, knowledge_search, read_url
from config import settings, RESEARCHER_PROMPT


client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

TOOLS_SCHEMA = [
    {
        "name": "knowledge_search",
        "description": "Search local knowledge base (always check first)",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "web_search",
        "description": "Search the internet for information",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
    {
        "name": "read_url",
        "description": "Read full content of a web page",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"]
        }
    },
]


def run_researcher(plan: ResearchPlan, feedback: str = "") -> str:
    """Запускає Research Agent і повертає зібрані знахідки."""
    plan_text = f"""Research Plan:
Goal: {plan.goal}
Search queries: {', '.join(plan.search_queries)}
Sources: {', '.join(plan.sources_to_check)}
Output format: {plan.output_format}"""

    if feedback:
        plan_text += f"\n\nCritic feedback to address:\n{feedback}"

    messages = [{"role": "user", "content": plan_text}]

    findings_parts = []

    for _ in range(10):
        response = client.messages.create(
            model=settings.model_name,
            max_tokens=4096,
            system=RESEARCHER_PROMPT,
            tools=TOOLS_SCHEMA,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type == "text" and block.text.strip():
                findings_parts.append(block.text)

            elif block.type == "tool_use":
                if block.name == "knowledge_search":
                    result = knowledge_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Researcher] knowledge_search(\"{block.input['query']}\")")
                    print(f"  📎 {result[:100]}...")
                    findings_parts.append(f"KB search '{block.input['query']}':\n{result}")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "web_search":
                    result = web_search.invoke({"query": block.input["query"]})
                    print(f"  🔧 [Researcher] web_search(\"{block.input['query']}\")")
                    print(f"  📎 {result[:100]}...")
                    findings_parts.append(f"Web search '{block.input['query']}':\n{result}")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

                elif block.name == "read_url":
                    result = read_url.invoke({"url": block.input["url"]})
                    print(f"  🔧 [Researcher] read_url(\"{block.input['url'][:60]}...\")")
                    print(f"  📎 {result[:100]}...")
                    findings_parts.append(f"Article from {block.input['url']}:\n{result[:2000]}")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

        if not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    return "\n\n---\n\n".join(findings_parts) if findings_parts else "No findings gathered."
