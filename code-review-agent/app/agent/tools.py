"""
tools.py — Tool functions called by the LangGraph agent nodes.

Each function is a pure async function that takes the agent state
and returns a dict of state updates.
"""

import json
import logging
import os
from typing import Any

from app.agent.prompts import (
    ANALYZE_DIFF_PROMPT,
    RISK_SCORE_PROMPT,
    SYSTEM_PROMPT,
)
from app.services.cve import (
    check_package_vulnerabilities,
    extract_python_packages,
    scan_diff_for_patterns,
)
from app.services.embeddings import retrieve_context
from app.services.github import get_pr_files, get_pull_request

logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")


def get_llm():
    """Return configured LLM client."""
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL, temperature=0)
    else:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=LLM_MODEL, temperature=0)


# ─────────────────────────────────────────────
# NODE: fetch_pr_data
# ─────────────────────────────────────────────

async def fetch_pr_data(state: dict[str, Any]) -> dict[str, Any]:
    """
    Fetches PR metadata and file diffs from GitHub.
    Populates: pr_data, files
    """
    owner = state["owner"]
    repo = state["repo"]
    pr_number = state["pr_number"]

    logger.info(f"Fetching PR #{pr_number} from {owner}/{repo}")

    pr_data = await get_pull_request(owner, repo, pr_number)
    files = await get_pr_files(owner, repo, pr_number)

    # Filter to reviewable files (skip binary, lock files, etc.)
    reviewable_extensions = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".java",
        ".rb", ".rs", ".cpp", ".c", ".cs", ".php", ".swift",
        ".yml", ".yaml", ".json", ".tf", ".sh",
    }
    skip_files = {"package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock"}

    filtered_files = []
    for f in files:
        filename = f.get("filename", "")
        _, ext = os.path.splitext(filename)
        basename = os.path.basename(filename)
        if ext in reviewable_extensions and basename not in skip_files:
            filtered_files.append(f)

    logger.info(f"Found {len(filtered_files)} reviewable files")

    return {
        "pr_data": pr_data,
        "files": filtered_files,
        "status": "pr_fetched",
    }


# ─────────────────────────────────────────────
# NODE: security_scan
# ─────────────────────────────────────────────

async def security_scan(state: dict[str, Any]) -> dict[str, Any]:
    """
    Runs static security pattern matching + CVE checks.
    Populates: security_findings
    """
    files = state.get("files", [])
    all_findings = []

    for file_info in files:
        filename = file_info.get("filename", "")
        patch = file_info.get("patch", "")

        # Pattern-based scan on the diff
        pattern_findings = scan_diff_for_patterns(patch, filename)
        all_findings.extend(pattern_findings)

        # Package vulnerability check for requirements files
        if "requirements" in filename and filename.endswith(".txt"):
            raw_content = file_info.get("raw_content", "")
            if raw_content:
                packages = extract_python_packages(raw_content, filename)
                vuln_findings = await check_package_vulnerabilities(packages)
                all_findings.extend(vuln_findings)

    logger.info(f"Security scan found {len(all_findings)} findings")

    return {
        "security_findings": all_findings,
        "status": "security_scanned",
    }


# ─────────────────────────────────────────────
# NODE: retrieve_conventions
# ─────────────────────────────────────────────

async def retrieve_conventions(state: dict[str, Any]) -> dict[str, Any]:
    """
    Retrieves similar code from the ChromaDB codebase index
    to provide convention context to the LLM.
    Populates: conventions (dict keyed by filename)
    """
    files = state.get("files", [])
    conventions = {}

    for file_info in files:
        filename = file_info.get("filename", "")
        patch = file_info.get("patch", "")
        if patch:
            similar = retrieve_context(patch, filename, n_results=3)
            if similar:
                conventions[filename] = similar

    logger.info(f"Retrieved conventions for {len(conventions)} files")

    return {
        "conventions": conventions,
        "status": "conventions_retrieved",
    }


# ─────────────────────────────────────────────
# NODE: analyze_code
# ─────────────────────────────────────────────

async def analyze_code(state: dict[str, Any]) -> dict[str, Any]:
    """
    Sends each file diff to the LLM for deep analysis.
    Populates: llm_findings (list of issues per file)
    """
    files = state.get("files", [])
    pr_data = state.get("pr_data", {})
    conventions = state.get("conventions", {})
    security_findings = state.get("security_findings", [])

    pr_title = pr_data.get("title", "")
    pr_body = pr_data.get("body", "") or ""

    llm = get_llm()
    all_llm_findings = []

    for file_info in files:
        filename = file_info.get("filename", "")
        patch = file_info.get("patch", "")

        if not patch:
            continue

        # Format conventions for this file
        file_conventions = conventions.get(filename, [])
        conventions_text = ""
        if file_conventions:
            conventions_text = "\n\n---\n".join(
                f"# From {c['filepath']}:\n{c['code']}" for c in file_conventions
            )
        else:
            conventions_text = "No similar code found in codebase index."

        # Format security findings for this file
        file_security = [
            f for f in security_findings
            if f.get("file") == filename
        ]
        security_text = (
            json.dumps(file_security, indent=2) if file_security else "None detected."
        )

        prompt = ANALYZE_DIFF_PROMPT.format(
            filepath=filename,
            pr_title=pr_title,
            pr_description=pr_body[:500],
            diff=patch[:3000],  # cap to avoid token overflow
            conventions=conventions_text[:1500],
            security_findings=security_text,
        )

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            response = await llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            raw = response.content.strip()

            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            parsed = json.loads(raw)
            issues = parsed.get("issues", [])

            # Attach filename to each issue
            for issue in issues:
                issue["file"] = filename

            all_llm_findings.append({
                "file": filename,
                "issues": issues,
                "summary": parsed.get("summary", ""),
                "positive_aspects": parsed.get("positive_aspects", []),
            })

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response for {filename}: {e}")
            all_llm_findings.append({
                "file": filename,
                "issues": [],
                "summary": "Analysis failed — LLM returned non-JSON response.",
                "positive_aspects": [],
            })
        except Exception as e:
            logger.error(f"LLM call failed for {filename}: {e}")

    logger.info(f"LLM analysis complete for {len(all_llm_findings)} files")

    return {
        "llm_findings": all_llm_findings,
        "status": "code_analyzed",
    }


# ─────────────────────────────────────────────
# NODE: calculate_risk_score
# ─────────────────────────────────────────────

async def calculate_risk_score(state: dict[str, Any]) -> dict[str, Any]:
    """
    Aggregates all findings into a 0-100 risk score.
    Populates: risk_score, risk_label, risk_explanation
    """
    llm_findings = state.get("llm_findings", [])
    security_findings = state.get("security_findings", [])
    files = state.get("files", [])

    # Flatten all issues
    all_issues = list(security_findings)
    for file_result in llm_findings:
        all_issues.extend(file_result.get("issues", []))

    # Calculate stats
    files_changed = len(files)
    lines_added = sum(f.get("additions", 0) for f in files)
    lines_deleted = sum(f.get("deletions", 0) for f in files)

    # Score using rules (don't need LLM for this)
    score = 0
    severity_weights = {"CRITICAL": 40, "HIGH": 20, "MEDIUM": 10, "LOW": 3}
    for issue in all_issues:
        sev = issue.get("severity", "LOW")
        score += severity_weights.get(sev, 3)
    if lines_added > 1000:
        score += 20
    elif lines_added > 500:
        score += 10

    score = min(score, 100)

    if score >= 70:
        label = "CRITICAL"
    elif score >= 40:
        label = "HIGH"
    elif score >= 15:
        label = "MEDIUM"
    else:
        label = "LOW"

    explanation = (
        f"Found {len(all_issues)} issue(s) across {files_changed} file(s) "
        f"({lines_added} additions, {lines_deleted} deletions)."
    )

    logger.info(f"Risk score: {score}/100 ({label})")

    return {
        "risk_score": score,
        "risk_label": label,
        "risk_explanation": explanation,
        "status": "scored",
    }


# ─────────────────────────────────────────────
# NODE: post_review_comment
# ─────────────────────────────────────────────

async def post_review_comment(state: dict[str, Any]) -> dict[str, Any]:
    """
    Formats all findings and posts the review to GitHub.
    """
    from app.agent.prompts import (
        SUMMARY_COMMENT_TEMPLATE,
        format_issues_section,
        format_positives_section,
        format_risk_badge,
    )
    from app.services.github import post_issue_comment

    owner = state["owner"]
    repo = state["repo"]
    pr_number = state["pr_number"]
    files = state.get("files", [])
    llm_findings = state.get("llm_findings", [])
    security_findings = state.get("security_findings", [])
    risk_score = state.get("risk_score", 0)
    risk_label = state.get("risk_label", "LOW")
    risk_explanation = state.get("risk_explanation", "")

    # Merge all issues
    all_issues = list(security_findings)
    all_summaries = []
    all_positives = []

    for file_result in llm_findings:
        all_issues.extend(file_result.get("issues", []))
        s = file_result.get("summary", "")
        if s:
            all_summaries.append(f"**{file_result['file']}**: {s}")
        all_positives.extend(file_result.get("positive_aspects", []))

    # Build comment
    summary_text = "\n".join(all_summaries) if all_summaries else "No significant issues."
    badge = format_risk_badge(risk_score)
    issues_section = format_issues_section(all_issues)
    positives_section = format_positives_section(list(set(all_positives)))

    comment_body = SUMMARY_COMMENT_TEMPLATE.format(
        score=risk_score,
        badge=badge,
        explanation=risk_explanation,
        summary=summary_text,
        issues_section=issues_section,
        positives_section=positives_section,
        files_count=len(files),
        additions=sum(f.get("additions", 0) for f in files),
        deletions=sum(f.get("deletions", 0) for f in files),
        model=os.getenv("LLM_MODEL", "LLM"),
    )

    await post_issue_comment(owner, repo, pr_number, comment_body)

    logger.info(f"Posted review comment on PR #{pr_number}")

    return {"status": "review_posted"}