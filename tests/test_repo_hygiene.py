"""Repository hygiene checks: no leaked secrets, no absolute local paths, accurate requirements.txt."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = (
    re.compile(r"AAAA[A-Za-z0-9%\-_]{15,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-_]{20,}"),
)

LOCAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\DataScience", re.IGNORECASE),
    re.compile(r"C:\\Users\\", re.IGNORECASE),
)

IGNORED_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".hypothesis"}


def _iter_project_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.name == ".coverage" or path.name.startswith(".coverage."):
            continue
        if path.suffix.lower() in {".pyc", ".png", ".jpg", ".gif", ".db", ".sqlite", ".sqlite3"}:
            continue
        yield path


def test_no_secret_or_absolute_local_path_in_project_files():
    for path in _iter_project_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            assert not pat.search(text), f"Secret-like pattern {pat.pattern} found in {path}"
        # Skip this test file itself because it contains the regex patterns.
        if path.resolve() == Path(__file__).resolve():
            continue
        for pat in LOCAL_PATH_PATTERNS:
            assert not pat.search(text), f"Absolute local path {pat.pattern} found in {path}"


def test_requirements_txt_excludes_optional_ml_packages():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("transformers", "torch", "datasets", "pytest-cov", "hypothesis"):
        assert pkg not in reqs, f"Optional/dev package '{pkg}' must not be in requirements.txt"


def test_requirements_txt_covers_third_party_app_imports():
    import_to_pkg = {
        "dotenv": "python-dotenv",
        "vaderSentiment": "vaderSentiment",
        "streamlit": "streamlit",
        "tweepy": "tweepy",
        "pandas": "pandas",
        "plotly": "plotly",
        "requests": "requests",
    }
    py_files = [
        ROOT / "app.py",
        ROOT / "config.py",
        ROOT / "analyzer.py",
        ROOT / "fetcher.py",
        ROOT / "insights.py",
        ROOT / "services.py",
        ROOT / "storage.py",
        ROOT / "evaluate.py",
        ROOT / "evaluate_vader.py",
        *list((ROOT / "ui").glob("*.py")),
    ]
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    used_imports = set()
    for file_path in py_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    used_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                used_imports.add(node.module.split(".")[0])

    for imp, pkg in import_to_pkg.items():
        if imp in used_imports:
            assert pkg.lower() in reqs, f"Imported '{imp}' missing '{pkg}' in requirements.txt"
