"""Verificador previo a commit/push para garantizar que no se filtren secretos a GitHub."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_EXACT = {
    ".env",
    "config/ai_providers.json",
}

FORBIDDEN_PATTERNS = [
    re.compile(r"(^|/)\.env\..+$", re.IGNORECASE),
    re.compile(r"\.token$", re.IGNORECASE),
    re.compile(r"\.key$", re.IGNORECASE),
    re.compile(r"Cot(?:i)?Craft-claves.*\.env$", re.IGNORECASE),
]

ALLOWED_ENV_FILES = {".env.example"}

SECRET_REGEXES = [
    ("Google/Gemini API Key", re.compile(r"AIzaSy[0-9A-Za-z_-]{30,}")),
    ("OpenRouter API Key", re.compile(r"sk-or-v1-[0-9a-fA-F]{40,}")),
    ("Anthropic API Key", re.compile(r"sk-ant-[0-9A-Za-z_-]{20,}")),
    ("GitHub Classic Token", re.compile(r"ghp_[0-9A-Za-z]{30,}")),
    ("GitHub Fine-Grained PAT", re.compile(r"github_pat_[0-9A-Za-z_]{30,}")),
    ("OpenAI Project Key", re.compile(r"sk-proj-[0-9A-Za-z_-]{20,}")),
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
]

TEXT_EXTENSIONS = {
    ".py", ".ps1", ".bat", ".cmd", ".md", ".txt", ".json", ".toml", ".yaml", ".yml",
    ".html", ".js", ".css", ".iss", ".env", ".example", ".cfg", ".ini",
}


def _run_git(repo_root: Path, *args: str) -> list[str]:
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        return []
    return [line.rstrip("\r\n") for line in res.stdout.splitlines() if line.strip()]


def is_forbidden_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    if norm in ALLOWED_ENV_FILES:
        return False
    if norm in FORBIDDEN_EXACT:
        return True
    return any(rx.search(norm) for rx in FORBIDDEN_PATTERNS)


def scan_repository(repo_root: Path = ROOT) -> list[str]:
    findings: list[str] = []
    tracked = set(_run_git(repo_root, "ls-files"))

    # También revisar archivos staged (por si se ejecutó git add antes del commit)
    for line in _run_git(repo_root, "status", "--porcelain"):
        if len(line) >= 4:
            status_xy = line[:2]
            path_part = line[3:].strip().strip('"')
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip().strip('"')
            if status_xy[0] in ("A", "M", "R", "C"):
                tracked.add(path_part)

    for rel in sorted(tracked):
        norm = rel.replace("\\", "/")
        if is_forbidden_path(norm):
            findings.append(f"Archivo sensible rastreado o en staging: {norm}")
            continue

        if norm in {".env.example", "scripts/check_secrets.py"}:
            continue

        full = repo_root / norm
        if not full.is_file():
            continue
        if full.suffix.lower() not in TEXT_EXTENSIONS and full.name not in {"VERSION", ".gitignore"}:
            continue
        if full.stat().st_size > 2 * 1024 * 1024:
            continue

        try:
            content = full.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for label, rx in SECRET_REGEXES:
            for match in rx.finditer(content):
                snippet = match.group(0)
                if "DUMMY" in snippet.upper() or "TEST" in snippet.upper() or "EXAMPLE" in snippet.upper():
                    continue
                findings.append(f"Posible {label} en {norm} ({snippet[:10]}...)")

    return findings


def main() -> int:
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    findings = scan_repository(target)
    if findings:
        print("[ERROR] Se detectaron posibles secretos o archivos privados en Git:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("[OK] Repositorio limpio: 0 claves privadas o archivos .env rastreados por Git.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
