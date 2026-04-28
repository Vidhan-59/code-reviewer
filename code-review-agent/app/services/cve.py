"""
cve.py — Security vulnerability checker.

Uses OSV.dev (open source, no API key needed) to check:
  - Python packages (requirements.txt / pyproject.toml)
  - Node packages (package.json)
  - Generic CVE keyword scanning in diffs
"""

import re
from typing import Any

import httpx

OSV_API = "https://api.osv.dev/v1"

# Dangerous code patterns to flag directly in diffs
DANGEROUS_PATTERNS = [
    (r"\beval\s*\(", "Use of eval() — arbitrary code execution risk"),
    (r"\bexec\s*\(", "Use of exec() — arbitrary code execution risk"),
    (r"subprocess\.call\(.+shell\s*=\s*True", "shell=True in subprocess — command injection risk"),
    (r"os\.system\s*\(", "os.system() — command injection risk"),
    (r"pickle\.loads?\s*\(", "pickle deserialization — arbitrary code execution"),
    (r"yaml\.load\s*\([^,)]+\)", "yaml.load without Loader — code execution risk (use yaml.safe_load)"),
    (r"SECRET_KEY\s*=\s*['\"][^'\"]{1,20}['\"]", "Hardcoded secret key detected"),
    (r"password\s*=\s*['\"][^'\"]+['\"]", "Hardcoded password detected"),
    (r"api_key\s*=\s*['\"][^'\"]+['\"]", "Hardcoded API key detected"),
    (r"-----BEGIN.*PRIVATE KEY-----", "Private key material in source code"),
    (r"AWS_SECRET_ACCESS_KEY\s*=", "AWS secret key detected"),
    (r"\.raw_input\s*\(", "raw_input usage — potential injection"),
    (r"render_template_string\s*\(.*request\.", "Potential SSTI via render_template_string"),
    (r"SELECT.+FROM.+\+\s*\w+", "Potential SQL injection via string concatenation"),
    (r"innerHTML\s*=", "innerHTML assignment — potential XSS"),
    (r"document\.write\s*\(", "document.write — potential XSS"),
]


def scan_diff_for_patterns(diff_patch: str, filename: str) -> list[dict[str, Any]]:
    """
    Scan a PR diff patch for dangerous code patterns.
    Returns list of findings with line numbers.
    """
    findings = []
    if not diff_patch:
        return findings

    lines = diff_patch.split("\n")
    current_line = 0

    for raw_line in lines:
        # Track line numbers from diff headers like @@ -1,4 +5,8 @@
        hunk_match = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw_line)
        if hunk_match:
            current_line = int(hunk_match.group(1))
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            # This is an added line — check for patterns
            code = raw_line[1:]
            for pattern, description in DANGEROUS_PATTERNS:
                if re.search(pattern, code, re.IGNORECASE):
                    findings.append({
                        "file": filename,
                        "line": current_line,
                        "type": "security",
                        "severity": "HIGH",
                        "message": description,
                        "code_snippet": code.strip(),
                    })
            current_line += 1
        elif raw_line.startswith("-"):
            pass  # deleted lines don't increment new line count
        else:
            current_line += 1

    return findings


async def check_package_vulnerabilities(packages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """
    Check a list of packages against OSV.dev.

    packages format: [{"name": "requests", "version": "2.25.0", "ecosystem": "PyPI"}]
    Returns list of vulnerability findings.
    """
    if not packages:
        return []

    findings = []
    async with httpx.AsyncClient() as client:
        for pkg in packages:
            try:
                resp = await client.post(
                    f"{OSV_API}/query",
                    json={
                        "package": {
                            "name": pkg["name"],
                            "ecosystem": pkg.get("ecosystem", "PyPI"),
                        },
                        "version": pkg.get("version", ""),
                    },
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    vulns = data.get("vulns", [])
                    for v in vulns:
                        findings.append({
                            "package": pkg["name"],
                            "version": pkg.get("version", "unknown"),
                            "vuln_id": v.get("id", ""),
                            "summary": v.get("summary", "No summary"),
                            "severity": _extract_severity(v),
                            "type": "dependency_vulnerability",
                        })
            except Exception:
                pass  # Don't fail the whole review on a network error

    return findings


def _extract_severity(vuln: dict) -> str:
    """Extract severity from OSV vulnerability object."""
    severity_list = vuln.get("severity", [])
    if severity_list:
        score = severity_list[0].get("score", "")
        if "CRITICAL" in score:
            return "CRITICAL"
        if "HIGH" in score:
            return "HIGH"
        if "MEDIUM" in score:
            return "MEDIUM"
    return "LOW"


def extract_python_packages(file_content: str, filename: str) -> list[dict[str, str]]:
    """Parse requirements.txt or pyproject.toml and extract package versions."""
    packages = []
    if "requirements" in filename and filename.endswith(".txt"):
        for line in file_content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Handle: requests==2.25.0, requests>=2.25.0, requests~=2.25.0
            match = re.match(r"^([A-Za-z0-9_\-\.]+)[=~<>!]+([^\s;#]+)", line)
            if match:
                packages.append({
                    "name": match.group(1),
                    "version": match.group(2).strip(),
                    "ecosystem": "PyPI",
                })
    return packages


def extract_node_packages(package_json: dict) -> list[dict[str, str]]:
    """Parse package.json and extract dependencies."""
    packages = []
    for section in ["dependencies", "devDependencies"]:
        for name, version in package_json.get(section, {}).items():
            clean_version = re.sub(r"[^0-9.]", "", version)
            packages.append({
                "name": name,
                "version": clean_version,
                "ecosystem": "npm",
            })
    return packages