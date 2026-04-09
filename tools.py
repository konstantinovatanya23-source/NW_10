"""
Інструменти для всіх агентів: web_search, read_url, knowledge_search, save_report.
"""
import os
import pickle
import trafilatura
import httpx
from ddgs import DDGS
from langchain_core.tools import tool
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import settings

# ============================================================
# Web Search
# ============================================================

@tool
def web_search(query: str) -> str:
    """Search the internet via DuckDuckGo. Use for finding current information."""
    try:
        results = DDGS().text(query, max_results=settings.max_search_results)
        if not results:
            return "No results found. Try a different query."
        formatted = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            url = r.get("href", "")
            # Truncation — context engineering
            body = r.get("body", "")[:300]
            formatted.append(f"{i}. {title}\n   URL: {url}\n   {body}")
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search error: {str(e)}"


# ============================================================
# Read URL
# ============================================================

@tool
def read_url(url: str) -> str:
    """Read full text content from a web page URL."""
    try:
        if not url.startswith(("http://", "https://")):
            return f"Invalid URL: {url}"
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            try:
                r = httpx.get(url, timeout=10, follow_redirects=True,
                              headers={"User-Agent": "Mozilla/5.0"})
                downloaded = r.text
            except Exception:
                return f"Could not download: {url}"
        text = trafilatura.extract(downloaded)
        if not text:
            return f"Could not extract text from: {url}"
        # Truncation
        if len(text) > settings.max_url_chars:
            text = text[:settings.max_url_chars] + f"\n\n[... truncated to {settings.max_url_chars} chars ...]"
        return f"Content from {url}:\n\n{text}"
    except Exception as e:
        return f"Error reading {url}: {str(e)}"


# ============================================================
# Knowledge Search (RAG)
# ============================================================

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        from pathlib import Path
        if not Path(settings.index_dir).exists():
            return None
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        _vectorstore = FAISS.load_local(
            settings.index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


@tool
def knowledge_search(query: str) -> str:
    """Search the local knowledge base. Use for questions about ingested documents."""
    try:
        vs = _get_vectorstore()
        if vs is None:
            return "Knowledge base not available. Run python ingest.py first."
        results = vs.similarity_search_with_score(query, k=settings.top_k_retrieval)
        if not results:
            return "Nothing found in knowledge base."
        output = [f"Found {len(results)} results in knowledge base:\n"]
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source_file", "unknown")
            output.append(f"[{i}] Source: {source}")
            output.append(doc.page_content[:600])
            output.append("")
        return "\n".join(output)
    except Exception as e:
        return f"Knowledge base error: {str(e)}"


# ============================================================
# Save Report (HITL-захищений через Supervisor)
# ============================================================

@tool
def save_report(filename: str, content: str) -> str:
    """Save the final markdown report to a file. Requires user approval."""
    try:
        os.makedirs(settings.output_dir, exist_ok=True)
        safe = "".join(c for c in filename if c.isalnum() or c in "._- ")
        if not safe.endswith(".md"):
            safe += ".md"
        path = os.path.join(settings.output_dir, safe)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ Report saved: {os.path.abspath(path)}"
    except Exception as e:
        return f"Error saving report: {str(e)}"
