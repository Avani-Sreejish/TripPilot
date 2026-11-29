"""RAG retrieval tool exposed to the Visa and Critic agents."""

from __future__ import annotations

from google.adk.tools import ToolContext

from app.rag.store import get_store


def search_visa_docs(query: str, country: str = "", tool_context: ToolContext | None = None) -> dict:
    """Search the visa and travel-policy knowledge base.

    Args:
        query: What to look up, e.g. "do US citizens need a visa for tourism, max stay".
        country: Optional destination country in lowercase English, e.g. "japan",
            "schengen", "uk", "usa". Leave empty to search all documents.

    Returns:
        A dict with numbered passages. Cite them as [1], [2], ... using `citation`.
    """
    passages = get_store().search(query, country=country or None)
    if not passages:
        return {"status": "no_results",
                "message": "No matching documents. Say the knowledge base does not cover this."}

    results = [{"ref": f"[{i}]", "citation": p.citation(), "url": p.url,
                "relevance": p.score, "text": p.text}
               for i, p in enumerate(passages, start=1)]

    if tool_context is not None:
        # Remember sources so the API can return them alongside the answer.
        seen = list(tool_context.state.get("sources", []))
        for r in results:
            entry = {"citation": r["citation"], "url": r["url"]}
            if entry not in seen:
                seen.append(entry)
        tool_context.state["sources"] = seen[-12:]
    return {"status": "ok", "results": results}
