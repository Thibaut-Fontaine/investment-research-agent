#!/usr/bin/env python
"""Scan git-tracked files and local scratch logs for exposed secrets.

The scanner never prints the matched value: reports contain only the file,
line number and detector name. Tracked findings are release blockers (exit 1);
findings in untracked local logs are reported but do not fail the run (exit 0).

Usage:
    python scripts/check_secrets.py                 # tracked files + /tmp/opencode
    python scripts/check_secrets.py --skip-logs     # pre-commit / CI
    python scripts/check_secrets.py --purge-logs    # delete flagged local logs
    python scripts/check_secrets.py --self-test     # synthetic fixtures, no network

Exit codes:
    0  no tracked secret (local-log findings may still be reported)
    1  at least one tracked secret
    2  operational error (not a git repository, unreadable path)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LOGS_DIR = Path("/tmp/opencode")
DEFAULT_MAX_BYTES = 20 * 1024 * 1024

# Lines carrying one of these markers are intentionally not reported.
IGNORE_MARKERS = (
    "pragma: allowlist secret",
    "secret-scan: ignore",
    "nosecret",
)

PLACEHOLDER_HINTS = (
    "your-",
    "your_",
    "yourkey",
    "example",
    "placeholder",
    "changeme",
    "change-me",
    "redacted",
    "dummy",
    "sample",
    "xxxx",
    "****",
    "....",
    "todo",
    "<",
    "${",
    "$(",
)

# OpenAI, DeepSeek, Anthropic and compatible providers all use sk- prefixes.
PROVIDER_KEY_RE = re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}")
OTHER_PROVIDER_KEY_RE = re.compile(
    r"(?:"
    r"gh[pousr]_[A-Za-z0-9]{36,}"          # GitHub tokens
    r"|AKIA[0-9A-Z]{16}"                   # AWS access key id
    r"|AIza[0-9A-Za-z_-]{35}"              # Google API key
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"      # Slack tokens
    r"|hf_[A-Za-z0-9]{30,}"                # Hugging Face token
    r")"
)
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
)
# Uppercase environment-style assignments only, to avoid matching code such as
# ``api_key=settings.llm_api_key`` or ``hash_api_key("...")``.
ENV_ASSIGNMENT_RE = re.compile(
    r"\b((?:[A-Z0-9]+_)*(?:API[_-]?KEY|SECRET[_-]?KEY|ACCESS[_-]?KEY|TOKEN|SECRET|PASSWORD))"
    r"\s*=\s*(['\"]?)([^\s'\"#]{16,})"
)
# Values that are attribute/variable references rather than literals.
CODE_VALUE_PREFIXES = (
    "settings.",
    "self.",
    "os.",
    "config.",
    "getenv",
    "request.",
    "payload.",
    "token.",
    "api_key.",
    "hash_api_key",
)
HIGH_ENTROPY_RE = re.compile(r"(?<![A-Za-z0-9_+/=-])([A-Za-z0-9_+/=-]{32,})(?![A-Za-z0-9_+/=-])")
UUID_RE = re.compile(r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")

# Context words that make a high-entropy token worth reporting.
SECRET_CONTEXT_WORDS = (
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "bearer",
    "credential",
)


@dataclass(frozen=True, order=True)
class Finding:
    """A secret-like match. The value is deliberately not stored."""

    path: str
    line: int
    kind: str
    tracked: bool


@dataclass
class ScanResult:
    findings: list[Finding]
    tracked_files: int
    log_files: int
    oversized: int

    @property
    def tracked_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.tracked]

    @property
    def log_findings(self) -> list[Finding]:
        return [f for f in self.findings if not f.tracked]


class ScanError(RuntimeError):
    """Raised when the scanner cannot inspect the requested paths."""


def _shannon_entropy(value: str) -> float:
    counts = Counter(value)
    length = len(value)
    return -sum(count / length * math.log2(count / length) for count in counts.values())


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(hint in lowered for hint in PLACEHOLDER_HINTS)


def _looks_high_entropy(value: str, line: str) -> bool:
    if len(value) < 32 or _is_placeholder(value):
        return False
    if UUID_RE.fullmatch(value):
        return False
    if value.startswith(("http://", "https://", "www.")):
        return False
    # Paths, dotted identifiers and URLs need an explicit key label to count.
    if "/" in value or "." in value or ":" in value:
        return False
    if not any(char.isdigit() for char in value):
        return False
    has_lower = any(char.islower() for char in value)
    has_upper = any(char.isupper() for char in value)
    if not (has_lower or has_upper):
        return False
    if _shannon_entropy(value) < 4.2:
        return False
    lowered_line = line.lower()
    return any(word in lowered_line for word in SECRET_CONTEXT_WORDS)


def _iter_lines(path: Path, max_bytes: int) -> tuple[list[str], bool]:
    """Return decoded lines, or ([], True) when the file is skipped."""
    try:
        size = path.stat().st_size
    except OSError:
        return [], False
    if size > max_bytes:
        return [], True
    try:
        data = path.read_bytes()
    except OSError:
        return [], False
    if b"\0" in data[:8192]:
        return [], False
    return data.decode("utf-8", errors="replace").splitlines(), False


def _scan_line(line: str) -> set[str]:
    lowered = line.lower()
    if any(marker in lowered for marker in IGNORE_MARKERS):
        return set()

    kinds: set[str] = set()

    for match in PROVIDER_KEY_RE.finditer(line):
        if not _is_placeholder(match.group(0)):
            kinds.add("provider-key")
            break

    if OTHER_PROVIDER_KEY_RE.search(line):
        kinds.add("provider-key")

    if JWT_RE.search(line):
        kinds.add("jwt-token")

    if PRIVATE_KEY_RE.search(line):
        kinds.add("private-key")

    if "provider-key" not in kinds:
        for match in ENV_ASSIGNMENT_RE.finditer(line):
            value = match.group(3).rstrip(",;)")
            if value.startswith(CODE_VALUE_PREFIXES) or _is_placeholder(value):
                continue
            kinds.add("api-key-assignment")
            break

    if not kinds:
        for match in HIGH_ENTROPY_RE.finditer(line):
            if _looks_high_entropy(match.group(1), line):
                kinds.add("high-entropy-token")
                break

    return kinds


def _tracked_files(root: Path) -> list[Path]:
    completed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ScanError(f"not a git repository: {root} ({message})")
    names = completed.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    return [root / name for name in names if name]


def _walk_logs(logs_dir: Path):
    for root, dirs, files in os.walk(logs_dir):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in sorted(files):
            yield Path(root) / name


def _is_inside_worktree(path: Path, logs_dir: Path) -> bool:
    """True when the file belongs to a git worktree (never purge those)."""
    current = path.parent
    while True:
        if (current / ".git").exists():
            return True
        if current == logs_dir or current.parent == current:
            return False
        current = current.parent


def scan(root: Path, logs_dir: Path | None, max_bytes: int = DEFAULT_MAX_BYTES) -> ScanResult:
    findings: list[Finding] = []
    tracked = _tracked_files(root)
    oversized = 0

    for path in tracked:
        lines, skipped = _iter_lines(path, max_bytes)
        oversized += int(skipped)
        rel = path.relative_to(root).as_posix()
        for number, line in enumerate(lines, start=1):
            for kind in sorted(_scan_line(line)):
                findings.append(Finding(rel, number, kind, tracked=True))

    log_files = 0
    if logs_dir is not None and logs_dir.exists():
        for path in _walk_logs(logs_dir):
            if not path.is_file() or path.is_symlink():
                continue
            lines, skipped = _iter_lines(path, max_bytes)
            oversized += int(skipped)
            log_files += 1
            for number, line in enumerate(lines, start=1):
                for kind in sorted(_scan_line(line)):
                    findings.append(Finding(str(path), number, kind, tracked=False))

    unique = sorted(set(findings))
    return ScanResult(unique, len(tracked), log_files, oversized)


def _render(result: ScanResult, show_logs: bool) -> str:
    lines = [
        f"Tracked files scanned: {result.tracked_files}",
        f"Local log files scanned: {result.log_files}",
    ]
    if result.oversized:
        lines.append(f"Files skipped as too large: {result.oversized}")

    for finding in result.tracked_findings:
        lines.append(f"[TRACKED] {finding.path}:{finding.line}  {finding.kind}")

    if show_logs:
        for finding in result.log_findings:
            lines.append(f"[LOCAL]   {finding.path}:{finding.line}  {finding.kind}")

    tracked_count = len(result.tracked_findings)
    log_count = len(result.log_findings)
    lines.append(
        f"Summary: {tracked_count} tracked secret(s), {log_count} local log finding(s)."
    )
    if tracked_count:
        lines.append("BLOCKED: remove tracked secrets and rotate the affected credentials.")
    elif log_count:
        lines.append("Tracked files are clean; purge the local logs listed above.")
    else:
        lines.append("No secret-like values found.")
    return "\n".join(lines)


def purge_log_findings(result: ScanResult, logs_dir: Path) -> list[str]:
    """Delete local log files containing findings. Returns paths actually removed."""
    removed: list[str] = []
    candidates = sorted({Path(f.path) for f in result.log_findings})
    for path in candidates:
        try:
            resolved = path.resolve()
            resolved.relative_to(logs_dir.resolve())
        except (OSError, ValueError):
            print(f"SKIP (outside logs dir): {path}", file=sys.stderr)
            continue
        if _is_inside_worktree(path, logs_dir):
            print(f"SKIP (source worktree, not a log): {path}", file=sys.stderr)
            continue
        try:
            path.unlink()
        except OSError as exc:
            print(f"SKIP (cannot remove): {path} ({exc.strerror})", file=sys.stderr)
            continue
        removed.append(str(path))
    return removed


def _self_test() -> int:
    """Run synthetic-fixture checks. No network, no real credentials."""
    fake_key = "sk-" + "Q7mZ9xK2" * 5
    fake_private = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"

    def _git_add(path: Path) -> None:
        subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        repo = base / "repo"
        logs = base / "logs"
        repo.mkdir()
        logs.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)

        # 1. A tracked provider key must fail and never be printed.
        (repo / "tracked.py").write_text(f'TOKEN = "{fake_key}"\n', encoding="utf-8")
        _git_add(repo)
        result = scan(repo, logs)
        output = _render(result, show_logs=True)
        assert len(result.tracked_findings) == 1, output
        assert "tracked.py:1" in output, output
        assert fake_key not in output, "secret value leaked into report"

        # 2. Safe placeholders and short examples must not fire.
        (repo / "tracked.py").write_text(
            'LLM_API_KEY=\n# docs: sk-short-example\napi_key = settings.api_key\n',
            encoding="utf-8",
        )
        _git_add(repo)
        assert not scan(repo, logs).tracked_findings

        # 3. A private-key header in a tracked file must fail.
        (repo / "id_key").write_text(f"{fake_private}\n", encoding="utf-8")
        _git_add(repo)
        assert len(scan(repo, logs).tracked_findings) == 1

        # 4. An untracked log secret is reported but exit stays 0.
        (repo / "id_key").unlink()
        _git_add(repo)
        (logs / "eval.log").write_text(f"Authorization: Bearer {fake_key}\n", encoding="utf-8")
        result = scan(repo, logs)
        output = _render(result, show_logs=True)
        assert not result.tracked_findings, output
        assert result.log_findings, output
        assert "eval.log:1" in output, output
        assert fake_key not in output, "secret value leaked into report"

        # 5. --purge-logs removes flagged logs but protects worktrees.
        worktree = logs / "some-wt"
        worktree.mkdir()
        (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
        (worktree / "keep.log").write_text(f"token={fake_key}\n", encoding="utf-8")
        result = scan(repo, logs)
        removed = purge_log_findings(result, logs)
        assert str(logs / "eval.log") in removed, removed
        assert not (logs / "eval.log").exists()
        assert (worktree / "keep.log").exists(), "source worktree file was deleted"

    print("self-test: PASS")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help=f"local scratch/log directory (default: {DEFAULT_LOGS_DIR})",
    )
    parser.add_argument("--skip-logs", action="store_true", help="only scan git-tracked files")
    parser.add_argument(
        "--purge-logs",
        action="store_true",
        help="delete local log files that contain findings (never source worktrees)",
    )
    parser.add_argument("--self-test", action="store_true", help="run synthetic fixture checks")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="skip files larger than this (default: 20 MiB)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()

    logs_dir = None if args.skip_logs else args.logs_dir
    try:
        result = scan(args.root, logs_dir, args.max_bytes)
    except ScanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(_render(result, show_logs=not args.skip_logs))

    if args.purge_logs and logs_dir is not None:
        removed = purge_log_findings(result, logs_dir)
        print(f"Purged {len(removed)} local log file(s).")
        for path in removed:
            print(f"  removed: {path}")

    return 1 if result.tracked_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
