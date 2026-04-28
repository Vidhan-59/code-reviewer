"""
prompts.py — All LLM prompts used by the code review agent.
"""

SYSTEM_PROMPT = """You are an expert senior software engineer performing a thorough code review.
You have deep expertise in security, performance, architecture, and clean code practices.

Your job is to review code changes (diffs) and provide:
1. Specific, actionable feedback tied to exact line numbers
2. Clear explanations of WHY something is a problem
3. Concrete fix suggestions with example code when possible

Guidelines:
- Be precise. Only flag real issues, not style preferences unless they diverge significantly from the codebase conventions.
- Prioritize: SECURITY > LOGIC BUGS > PERFORMANCE > MAINTAINABILITY > STYLE
- If you see no issues in a category, say so briefly — don't invent problems.
- Format findings as structured JSON so they can be processed programmatically.
"""

ANALYZE_DIFF_PROMPT = """
Analyze the following code diff for issues.

## File: {filepath}
## PR Title: {pr_title}
## PR Description: {pr_description}

## Diff:
```
{diff}
```

## Existing Codebase Conventions (similar code from the repo):
```
{conventions}
```

## Security findings already detected (don't duplicate these):
{security_findings}

Analyze for:
1. LOGIC BUGS — off-by-one errors, null pointer risks, incorrect conditionals, edge cases
2. PERFORMANCE — N+1 queries, unnecessary loops, memory leaks, blocking I/O
3. MAINTAINABILITY — unclear naming, missing error handling, god functions, magic numbers
4. CONVENTION VIOLATIONS — deviations from the existing codebase patterns shown above
5. MISSING TESTS — critical paths that should have test coverage

Return ONLY a JSON object with this exact structure:
{{
  "issues": [
    {{
      "line": <line_number_in_new_file>,
      "type": "logic|performance|maintainability|convention|test",
      "severity": "HIGH|MEDIUM|LOW",
      "message": "<clear description of the problem>",
      "suggestion": "<concrete fix or example code>",
      "code_snippet": "<the problematic code line>"
    }}
  ],
  "summary": "<2-3 sentence overall assessment>",
  "positive_aspects": ["<what was done well>"]
}}

If there are no issues, return {{"issues": [], "summary": "...", "positive_aspects": [...]}}
Return ONLY the JSON. No markdown, no preamble.
"""

RISK_SCORE_PROMPT = """
Given the following code review findings, calculate a risk score for this PR.

## Findings:
{findings_json}

## PR Stats:
- Files changed: {files_changed}
- Lines added: {lines_added}
- Lines deleted: {lines_deleted}

Risk scoring rules:
- Each CRITICAL security issue: +40 points
- Each HIGH severity issue: +20 points  
- Each MEDIUM severity issue: +10 points
- Each LOW severity issue: +3 points
- Large PR (>500 lines added): +10 points
- Very large PR (>1000 lines): +20 points

Cap at 100.

Return ONLY a JSON object:
{{
  "score": <0-100>,
  "label": "LOW|MEDIUM|HIGH|CRITICAL",
  "explanation": "<one sentence explaining the score>"
}}
"""

SUMMARY_COMMENT_TEMPLATE = """## 🤖 AI Code Review

**Risk Score: {score}/100** {badge}

{explanation}

---

### 📊 Summary
{summary}

{issues_section}

{positives_section}

---
*Reviewed {files_count} file(s) · {additions} additions · {deletions} deletions*
*Powered by LangGraph + {model}*
"""

def format_risk_badge(score: int) -> str:
    if score >= 70:
        return "🔴 HIGH RISK"
    elif score >= 40:
        return "🟠 MEDIUM RISK"
    elif score >= 15:
        return "🟡 LOW RISK"
    else:
        return "🟢 LOOKS GOOD"


def format_issues_section(issues: list[dict]) -> str:
    if not issues:
        return "### ✅ No issues found\n"

    by_type = {}
    for issue in issues:
        t = issue.get("type", "other").upper()
        by_type.setdefault(t, []).append(issue)

    type_emojis = {
        "SECURITY": "🔴 Security",
        "LOGIC": "🟡 Logic",
        "PERFORMANCE": "🔵 Performance",
        "MAINTAINABILITY": "⚪ Maintainability",
        "CONVENTION": "📐 Convention",
        "TEST": "🧪 Tests",
        "DEPENDENCY_VULNERABILITY": "📦 Dependency",
    }

    lines = ["### Issues Found\n"]
    for type_key, type_issues in by_type.items():
        label = type_emojis.get(type_key, type_key)
        lines.append(f"**{label}**")
        for issue in type_issues:
            sev = issue.get("severity", "")
            file = issue.get("file", issue.get("filepath", ""))
            line = issue.get("line", "")
            msg = issue.get("message", "")
            suggestion = issue.get("suggestion", "")

            loc = f"`{file}:{line}`" if file and line else f"line {line}" if line else ""
            lines.append(f"- [{sev}] {loc} — {msg}")
            if suggestion:
                lines.append(f"  > 💡 {suggestion}")
        lines.append("")

    return "\n".join(lines)


def format_positives_section(positives: list[str]) -> str:
    if not positives:
        return ""
    items = "\n".join(f"- {p}" for p in positives)
    return f"### 👍 What's Good\n{items}\n"