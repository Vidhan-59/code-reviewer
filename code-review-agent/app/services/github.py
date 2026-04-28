"""
github.py — GitHub API client.

Handles:
  - Fetching PR metadata
  - Fetching PR file diffs
  - Posting review comments (inline + summary)
  - Verifying webhook signatures
"""

import hashlib
import hmac
import os
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET", "")
GITHUB_API_BASE = "https://api.github.com"


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def verify_webhook_signature(payload_bytes: bytes, signature_header: str) -> bool:
    """Verify that the webhook request came from GitHub."""
    if not GITHUB_WEBHOOK_SECRET:
        return True  # Skip verification in dev if secret not set

    if not signature_header or not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(
        GITHUB_WEBHOOK_SECRET.encode(), payload_bytes, hashlib.sha256
    ).hexdigest()
    received = signature_header.removeprefix("sha256=")
    return hmac.compare_digest(expected, received)


async def get_pull_request(owner: str, repo: str, pr_number: int) -> dict[str, Any]:
    """Fetch PR metadata."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}",
            headers=_headers(),
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()


async def get_pr_files(owner: str, repo: str, pr_number: int) -> list[dict[str, Any]]:
    """Fetch list of changed files with patches (diffs)."""
    files = []
    page = 1
    async with httpx.AsyncClient() as client:
        while True:
            resp = await client.get(
                f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/files",
                headers=_headers(),
                params={"per_page": 100, "page": page},
                timeout=15,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            files.extend(batch)
            page += 1
    return files


async def get_file_content(owner: str, repo: str, path: str, ref: str) -> str:
    """Fetch raw file content at a given ref (commit SHA or branch)."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{path}",
            headers={**_headers(), "Accept": "application/vnd.github.raw+json"},
            params={"ref": ref},
            timeout=15,
        )
        if resp.status_code == 404:
            return ""
        resp.raise_for_status()
        return resp.text


async def post_pr_review(
    owner: str,
    repo: str,
    pr_number: int,
    body: str,
    comments: list[dict[str, Any]],
    event: str = "COMMENT",
) -> dict[str, Any]:
    """
    Post a full review with inline comments.

    `comments` format:
      [{"path": "app/main.py", "line": 34, "body": "Issue description"}]
    """
    payload = {
        "body": body,
        "event": event,  # COMMENT | APPROVE | REQUEST_CHANGES
        "comments": comments,
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/reviews",
            headers=_headers(),
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()


async def post_issue_comment(
    owner: str, repo: str, issue_number: int, body: str
) -> dict[str, Any]:
    """Post a plain comment on the PR (issue comment, always visible)."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues/{issue_number}/comments",
            headers=_headers(),
            json={"body": body},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()


async def list_repo_files(
    owner: str, repo: str, ref: str = "HEAD", path: str = ""
) -> list[dict[str, Any]]:
    """
    Recursively list all files in a repo using the Git Trees API.
    Returns list of {path, type, sha, url} dicts.
    """
    async with httpx.AsyncClient() as client:
        # Resolve ref to a tree SHA
        ref_resp = await client.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/git/ref/heads/{ref}",
            headers=_headers(),
            timeout=15,
        )
        if ref_resp.status_code != 200:
            # try as a commit SHA directly
            tree_sha = ref
        else:
            tree_sha = ref_resp.json()["object"]["sha"]

        tree_resp = await client.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/git/trees/{tree_sha}",
            headers=_headers(),
            params={"recursive": "1"},
            timeout=30,
        )
        tree_resp.raise_for_status()
        data = tree_resp.json()
        return [item for item in data.get("tree", []) if item["type"] == "blob"]