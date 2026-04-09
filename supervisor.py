"""
Supervisor — оркеструє цикл Plan → Research → Critique з HITL на save_report.
"""
import os
import anthropic
from schemas import ResearchPlan, CritiqueResult
from agents.planner import run_planner
from agents.research import run_researcher
from agents.critic import run_critic
from tools import save_report
from config import settings, SUPERVISOR_PROMPT


client = anthropic.Anthropic(api_key=settings.anthropic_api_key)


def _print_plan(plan: ResearchPlan):
    print(f"\n  📎 ResearchPlan(")
    print(f"       goal=\"{plan.goal[:80]}\"")
    print(f"       search_queries={plan.search_queries}")
    print(f"       sources_to_check={plan.sources_to_check}")
    print(f"       output_format=\"{plan.output_format[:60]}\"")
    print(f"     )")


def _print_critique(critique: CritiqueResult):
    print(f"\n  📎 CritiqueResult(")
    print(f"       verdict=\"{critique.verdict}\"")
    print(f"       is_fresh={critique.is_fresh}, is_complete={critique.is_complete}, is_well_structured={critique.is_well_structured}")
    if critique.strengths:
        print(f"       strengths={critique.strengths[:2]}")
    if critique.gaps:
        print(f"       gaps={critique.gaps[:2]}")
    if critique.revision_requests:
        print(f"       revision_requests={critique.revision_requests}")
    print(f"     )")


def _hitl_save_report(filename: str, content: str) -> tuple[bool, str]:
    """
    HITL: показує звіт користувачу і чекає на approve/edit/reject.
    Повертає (saved: bool, final_content: str).
    """
    while True:
        print(f"\n{'='*60}")
        print(f"⏸️  ACTION REQUIRES APPROVAL")
        print(f"{'='*60}")
        print(f"  Tool:  save_report")
        print(f"  File:  {filename}")
        print(f"\n--- Preview (first 500 chars) ---")
        print(content[:500])
        if len(content) > 500:
            print(f"... [{len(content)} chars total]")
        print(f"---------------------------------\n")

        action = input("👉 approve / edit / reject: ").strip().lower()

        if action == "approve":
            result = save_report.invoke({"filename": filename, "content": content})
            print(f"\n✅ Approved! {result}")
            return True, content

        elif action == "edit":
            feedback = input("✏️  Your feedback: ").strip()
            if not feedback:
                print("No feedback provided, try again.")
                continue
            # Supervisor переробляє звіт на основі фідбеку
            print("\n🔄 Revising report based on your feedback...")
            content = _revise_report(content, feedback)
            # Знову показуємо для approve

        elif action == "reject":
            reason = input("Reason (optional): ").strip()
            print(f"\n❌ Rejected. Report not saved.")
            return False, content

        else:
            print("Please enter: approve / edit / reject")


def _revise_report(content: str, feedback: str) -> str:
    """Просить LLM переробити звіт на основі фідбеку."""
    response = client.messages.create(
        model=settings.model_name,
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": f"""Revise this markdown report based on the feedback below.
Return ONLY the revised report, no explanations.

FEEDBACK: {feedback}

CURRENT REPORT:
{content}"""
        }]
    )
    for block in response.content:
        if block.type == "text":
            return block.text
    return content


def run_supervisor(user_request: str) -> str:
    """
    Головна функція Supervisor.
    Оркеструє Plan → Research → Critique → (REVISE loop) → HITL save.
    """
    print(f"\n{'='*50}")
    print(f"[Supervisor → Planner]")
    print(f"🔧 plan(\"{user_request[:60]}...\")")

    # 1. Plan
    plan = run_planner(user_request)
    _print_plan(plan)

    findings = ""
    revision_count = 0
    feedback = ""

    while True:
        # 2. Research
        round_label = f"round {revision_count + 1}"
        print(f"\n{'='*50}")
        print(f"[Supervisor → Researcher]  ({round_label})")
        print(f"🔧 research(\"{plan.goal[:60]}...\")")

        findings = run_researcher(plan, feedback)

        # 3. Critique
        print(f"\n{'='*50}")
        print(f"[Supervisor → Critic]")
        print(f"🔧 critique(findings...)")

        critique = run_critic(findings, user_request)
        _print_critique(critique)

        if critique.verdict == "APPROVE":
            break

        # REVISE
        revision_count += 1
        if revision_count >= settings.max_revisions:
            print(f"\n⚠️  Max revisions ({settings.max_revisions}) reached. Proceeding with current findings.")
            break

        print(f"\n🔄 Critic requested revisions. Starting round {revision_count + 1}...")
        feedback = "\n".join(critique.revision_requests)

    # 4. Compose report
    print(f"\n{'='*50}")
    print(f"[Supervisor → Composing report...]")

    report_content = _compose_report(user_request, plan, findings, critique)

    # Визначаємо ім'я файлу
    filename = _make_filename(plan.goal)

    # 5. HITL save
    print(f"\n{'='*50}")
    print(f"[Supervisor → save_report]")
    print(f"🔧 save_report(filename=\"{filename}\", content=...)")

    saved, final_content = _hitl_save_report(filename, report_content)

    if saved:
        return (f"Research completed in {revision_count + 1} round(s). "
                f"Critic verdict: {critique.verdict}. "
                f"Report saved to {settings.output_dir}/{filename}")
    else:
        return "Research completed but report was not saved (rejected by user)."


def _compose_report(request: str, plan: ResearchPlan, findings: str, critique: CritiqueResult) -> str:
    """Просить LLM скласти фінальний markdown-звіт."""
    prompt = f"""Compose a complete, well-structured Markdown research report.

Original request: {request}
Research goal: {plan.goal}
Desired format: {plan.output_format}

Research findings:
{findings[:8000]}

Critic approved this research. Strengths noted: {', '.join(critique.strengths[:3])}

Write a comprehensive report with:
- Title and introduction
- Main sections with subheadings
- Comparison table if appropriate
- Conclusions and recommendations
- Sources list

Return ONLY the markdown report."""

    response = client.messages.create(
        model=settings.model_name,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}]
    )
    for block in response.content:
        if block.type == "text":
            return block.text
    return findings


def _make_filename(goal: str) -> str:
    """Генерує безпечне ім'я файлу з goal."""
    safe = "".join(c if c.isalnum() or c in " _-" else "" for c in goal)
    safe = safe.strip().replace(" ", "_")[:40].lower()
    return f"{safe}.md" if safe else "research_report.md"
