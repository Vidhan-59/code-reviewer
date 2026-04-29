"""
main.py — FastAPI application.

Endpoints:
  POST /webhook          — GitHub webhook receiver
  GET  /health           — Health check
  GET  /stats            — Index stats
  POST /review/manual    — Trigger a review manually (useful for testing)
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Code Review Agent starting up")
    from app.db.chroma import get_codebase_collection
    col = get_codebase_collection()
    logger.info(f"ChromaDB ready — {col.count()} chunks indexed")
    yield
    logger.info("Code Review Agent shutting down")


app = FastAPI(
    title="LLM Code Review Agent",
    description="Autonomous AI-powered code reviewer for GitHub PRs",
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────
# Background review task
# ─────────────────────────────────────────────

async def run_review_task(owner: str, repo: str, pr_number: int):
    """Run the full review pipeline as a background task."""
    from app.agent.graph import run_review
    try:
        final_state = await run_review(owner, repo, pr_number)
        logger.info(
            f"Review done for {owner}/{repo}#{pr_number} — "
            f"score: {final_state.get('risk_score', 'N/A')}"
        )
    except Exception as e:
        logger.error(f"Review failed for {owner}/{repo}#{pr_number}: {e}", exc_info=True)


# ─────────────────────────────────────────────
# Webhook endpoint
# ─────────────────────────────────────────────

@app.post("/webhook")
async def github_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Receives GitHub webhook events.
    Triggers a code review when a PR is opened or a new commit is pushed.
    """
    from app.services.github import verify_webhook_signature

    payload_bytes = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")

    # Verify webhook authenticity
    if not verify_webhook_signature(payload_bytes, signature):
        logger.warning("Webhook signature verification failed")
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    event_type = request.headers.get("X-GitHub-Event", "")
    payload = await request.json()

    logger.info(f"Received GitHub event: {event_type}")

    # Only handle pull_request events
    if event_type != "pull_request":
        return JSONResponse({"status": "ignored", "reason": f"event {event_type} not handled"})

    action = payload.get("action", "")
    # Trigger review on: opened, reopened, or new commits (synchronize)
    if action not in ("opened", "reopened", "synchronize"):
        return JSONResponse({"status": "ignored", "reason": f"action {action} not handled"})

    pr = payload.get("pull_request", {})
    repo_info = payload.get("repository", {})

    pr_number = pr.get("number")
    owner = repo_info.get("owner", {}).get("login")
    repo_name = repo_info.get("name")

    if not all([pr_number, owner, repo_name]):
        raise HTTPException(status_code=400, detail="Missing PR metadata in payload")

    logger.info(f"Queuing review for {owner}/{repo_name}#{pr_number} (action: {action})")

    # Run review in background so webhook returns fast (GitHub expects <10s response)
    background_tasks.add_task(run_review_task, owner, repo_name, pr_number)

    return JSONResponse({
        "status": "queued",
        "pr": f"{owner}/{repo_name}#{pr_number}",
        "action": action,
    })


# ─────────────────────────────────────────────
# Manual trigger (for testing)
# ─────────────────────────────────────────────

class ManualReviewRequest(BaseModel):
    owner: str
    repo: str
    pr_number: int
    wait: bool = False  # if True, runs synchronously and returns full result


@app.post("/review/manual")
async def manual_review(req: ManualReviewRequest, background_tasks: BackgroundTasks):
    """
    Manually trigger a review — useful for testing without a live webhook.

    Example:
      curl -X POST http://localhost:8000/review/manual \\
        -H "Content-Type: application/json" \\
        -d '{"owner": "your-org", "repo": "your-repo", "pr_number": 42}'
    """
    if req.wait:
        from app.agent.graph import run_review
        state = await run_review(req.owner, req.repo, req.pr_number)
        return JSONResponse({
            "status": state.get("status"),
            "risk_score": state.get("risk_score"),
            "risk_label": state.get("risk_label"),
            "issues_count": sum(
                len(f.get("issues", [])) for f in state.get("llm_findings", [])
            ) + len(state.get("security_findings", [])),
        })
    else:
        background_tasks.add_task(run_review_task, req.owner, req.repo, req.pr_number)
        return JSONResponse({
            "status": "queued",
            "pr": f"{req.owner}/{req.repo}#{req.pr_number}",
        })


# ─────────────────────────────────────────────
# Health + stats
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/stats")
async def stats():
    from app.services.embeddings import get_index_stats
    index_stats = get_index_stats()
    return {
        "codebase_index": index_stats,
        "llm_provider": os.getenv("LLM_PROVIDER"),
        "llm_model": os.getenv("LLM_MODEL"),
    }

@app.post("/calculate")
async def calculate(request:Request):
    payload=await request.json()
    x=payload.get("x")
    y=payload.get("y")
    what_to_do=payload.get("action")
    if what_to_do=="add":
        return JSONResponse({"result":x+y})
    elif what_to_do=="subtract":
        return JSONResponse({"result":x-y})
    elif what_to_do=="multiply":
        return JSONResponse({"result":x*y})
    elif what_to_do=="divide":
        return JSONResponse({"result":x/y})
    elif what_to_do=="power":
        return JSONResponse({"result":x**y})
    elif what_to_do=="modulo":
        return JSONResponse({"result":x%y})
    elif what_to_do=="square_root":
        return JSONResponse({"result":x**0.5})
    elif what_to_do=="cube_root":
        return JSONResponse({"result":x**(1/8)})
    else:
        return JSONResponse({"result":"Invalid action"})