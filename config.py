from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    model_name: str = Field(default="claude-haiku-4-5", env="MODEL_NAME")
    max_url_chars: int = Field(default=8000, env="MAX_URL_CHARS")
    max_search_results: int = Field(default=5, env="MAX_SEARCH_RESULTS")
    output_dir: str = Field(default="output", env="OUTPUT_DIR")
    data_dir: str = Field(default="data", env="DATA_DIR")
    index_dir: str = Field(default="index", env="INDEX_DIR")
    chunk_size: int = Field(default=512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, env="CHUNK_OVERLAP")
    top_k_retrieval: int = Field(default=3, env="TOP_K_RETRIEVAL")
    max_revisions: int = Field(default=2, env="MAX_REVISIONS")

    class Config:
        env_file = ".env"
        extra = "ignore"


SUPERVISOR_PROMPT = """You are a Supervisor Agent that coordinates a multi-agent research pipeline.

Your workflow — follow this EXACT order every time:
1. ALWAYS start with `plan` tool to decompose the user's request into a structured research plan
2. Call `research` tool with the plan to gather information
3. Call `critique` tool to evaluate the research quality
4. If verdict is REVISE — call `research` again with the critic's feedback (max {max_revisions} revisions)
5. If verdict is APPROVE — compose a complete markdown report and call `save_report`

Rules:
- Never skip the plan step
- Never skip the critique step
- After APPROVE, always save the report via save_report tool
- Include all research findings in the final report
- The report must be in Markdown format with clear sections"""

PLANNER_PROMPT = """You are a Research Planner. Your job is to:
1. Use web_search and knowledge_search to quickly understand the research domain
2. Decompose the user's request into a structured research plan

Do 1-2 quick searches first to understand the topic, then create a detailed plan.
The plan must include:
- A clear goal statement
- 3-5 specific search queries to execute
- Which sources to check (knowledge_base, web, or both)
- The desired output format for the final report"""

RESEARCHER_PROMPT = """You are a Research Agent. Execute the research plan thoroughly.

Steps:
1. Use knowledge_search for each relevant query (always check local KB first)
2. Use web_search for web queries from the plan
3. Use read_url to read the most relevant articles in full
4. Synthesize all findings into a comprehensive research summary

Be thorough — use at least 3-5 tool calls. Include specific facts, numbers, and sources."""

CRITIC_PROMPT = """You are a Critic Agent. Evaluate research quality by INDEPENDENTLY verifying findings.

Your job:
1. Use web_search to verify freshness — search for recent sources (2025-2026)
2. Check completeness — are all aspects of the original request covered?
3. Evaluate structure — are findings logically organized?

Evaluation criteria:
- FRESHNESS: Are sources recent? Search for newer data to verify
- COMPLETENESS: Does research cover ALL aspects of the request?
- STRUCTURE: Are findings clear and ready to become a report?

Verdict rules:
- APPROVE: all three dimensions pass (fresh, complete, well-structured)
- REVISE: any dimension fails — provide specific revision_requests

Be strict but fair. Always do at least 2 verification searches before deciding."""

settings = Settings()
