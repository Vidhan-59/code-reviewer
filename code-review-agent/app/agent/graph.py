"""
graph.py — LangGraph state machine for the code review agent.

Flow:
  fetch_pr_data
       ↓
  security_scan  ←──────────── runs in parallel with →  retrieve_conventions
       ↓                                                         ↓
       └──────────────────── analyze_code ←───────────────────┘
                                  ↓
                         calculate_risk_score
                                  ↓
                         post_review_comment
                                  ↓
                               END
"""

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agent.tools import (
    analyze_code,
    calculate_risk_score,
    fetch_pr_data,
    post_review_comment,
    retrieve_conventions,
    security_scan,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# State Schema
# ─────────────────────────────────────────────

class ReviewState(TypedDict, total=False):
    # Input
    owner: str
    repo: str
    pr_number: int

    # Fetched data
    pr_data: dict[str, Any]
    files: list[dict[str, Any]]

    # Analysis results
    security_findings: list[dict[str, Any]]
    conventions: dict[str, list[dict[str, Any]]]
    llm_findings: list[dict[str, Any]]

    # Output
    risk_score: int
    risk_label: str
    risk_explanation: str

    # Control flow
    status: str
    error: str


# ─────────────────────────────────────────────
# Error wrapper
# ─────────────────────────────────────────────

def wrap_node(fn):
    """Wrap an async node function to catch and log errors gracefully."""
    async def wrapped(state: ReviewState) -> ReviewState:
        try:
            updates = await fn(state)
            return {**state, **updates}
        except Exception as e:
            logger.error(f"Node {fn.__name__} failed: {e}", exc_info=True)
            return {**state, "status": f"error_in_{fn.__name__}", "error": str(e)}
    wrapped.__name__ = fn.__name__
    return wrapped


# ─────────────────────────────────────────────
# Build the graph
# ─────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph review pipeline.

    Node execution order:
      1. fetch_pr_data       — get PR metadata + file diffs
      2. security_scan       — static pattern + CVE checks
      3. retrieve_conventions — semantic search in codebase index
      4. analyze_code        — LLM deep analysis (uses outputs of 2 + 3)
      5. calculate_risk_score — aggregate score
      6. post_review_comment — post to GitHub
    """
    graph = StateGraph(ReviewState)

    # Register nodes
    graph.add_node("fetch_pr_data", wrap_node(fetch_pr_data))
    graph.add_node("security_scan", wrap_node(security_scan))
    graph.add_node("retrieve_conventions", wrap_node(retrieve_conventions))
    graph.add_node("analyze_code", wrap_node(analyze_code))
    graph.add_node("calculate_risk_score", wrap_node(calculate_risk_score))
    graph.add_node("post_review_comment", wrap_node(post_review_comment))

    # Entry point
    graph.set_entry_point("fetch_pr_data")

    # Edges
    graph.add_edge("fetch_pr_data", "security_scan")
    graph.add_edge("fetch_pr_data", "retrieve_conventions")

    # Both security_scan and retrieve_conventions feed into analyze_code
    # LangGraph handles fan-in automatically when both edges point to same node
    graph.add_edge("security_scan", "analyze_code")
    graph.add_edge("retrieve_conventions", "analyze_code")

    graph.add_edge("analyze_code", "calculate_risk_score")
    graph.add_edge("calculate_risk_score", "post_review_comment")
    graph.add_edge("post_review_comment", END)

    return graph.compile()


# Singleton compiled graph
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


async def run_review(owner: str, repo: str, pr_number: int) -> ReviewState:
    """
    Run the full review pipeline for a PR.
    Returns the final state with all findings.
    """
    initial_state: ReviewState = {
        "owner": owner,
        "repo": repo,
        "pr_number": pr_number,
        "security_findings": [],
        "conventions": {},
        "llm_findings": [],
        "status": "started",
    }

    graph = get_graph()
    logger.info(f"Starting review for {owner}/{repo}#{pr_number}")

    final_state = await graph.ainvoke(initial_state)

    logger.info(
        f"Review complete: score={final_state.get('risk_score')}, "
        f"status={final_state.get('status')}"
    )
    return final_state