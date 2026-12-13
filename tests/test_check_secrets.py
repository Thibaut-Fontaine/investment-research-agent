"""Targeted tests for scripts/check_secrets.py (no database, no network)."""

import subprocess

import pytest

from scripts import check_secrets

FAKE_KEY = "sk-" + "Q7mZ9xK2" * 5


def _git_repo(path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_self_test_passes():
    assert check_secrets.main(["--self-test"]) == 0


def test_tracked_secret_fails_without_leaking_value(tmp_path, capsys):
    repo = _git_repo(tmp_path / "repo")
    (repo / "config.py").write_text(f'TOKEN = "{FAKE_KEY}"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)

    code = check_secrets.main(["--root", str(repo), "--skip-logs"])
    output = capsys.readouterr().out

    assert code == 1
    assert "config.py:1" in output
    assert FAKE_KEY not in output


def test_placeholder_key_is_not_flagged(tmp_path, capsys):
    repo = _git_repo(tmp_path / "repo")
    (repo / "config.py").write_text(
        "LLM_API_KEY=\n# example only: sk-short\napi_key = settings.api_key\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)

    assert check_secrets.main(["--root", str(repo), "--skip-logs"]) == 0
    assert "No secret-like values found." in capsys.readouterr().out


# --- purge-logs safety -------------------------------------------------------


def _purge_fixture(tmp_path):
    """Repo + logs dir with one removable log holding a fake credential."""
    repo = _git_repo(tmp_path / "repo")
    (repo / "config.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "eval.log").write_text(f"Authorization: Bearer {FAKE_KEY}\n", encoding="utf-8")
    return repo, logs


def test_purge_requires_explicit_yes(tmp_path, capsys):
    repo, logs = _purge_fixture(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        check_secrets.main(["--root", str(repo), "--logs-dir", str(logs), "--purge-logs"])

    assert excinfo.value.code == 2
    assert (logs / "eval.log").exists(), "log deleted without --yes"
    assert "--yes" in capsys.readouterr().err


def test_purge_dry_run_lists_but_keeps_files(tmp_path, capsys):
    repo, logs = _purge_fixture(tmp_path)

    code = check_secrets.main(
        ["--root", str(repo), "--logs-dir", str(logs), "--purge-logs", "--dry-run"]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "would remove" in output
    assert "eval.log" in output
    assert (logs / "eval.log").exists(), "dry run deleted a file"


def test_purge_with_yes_removes_only_safe_log_files(tmp_path, capsys):
    repo, logs = _purge_fixture(tmp_path)
    (logs / "notes.md").write_text(f"token={FAKE_KEY}\n", encoding="utf-8")
    (logs / "dump.jsonl").write_text(f'{{"token": "{FAKE_KEY}"}}\n', encoding="utf-8")

    code = check_secrets.main(
        ["--root", str(repo), "--logs-dir", str(logs), "--purge-logs", "--yes"]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert not (logs / "eval.log").exists()
    assert not (logs / "dump.jsonl").exists()
    assert (logs / "notes.md").exists(), "purged a file with an unsafe extension"
    assert "notes.md" in captured.err


def test_purge_never_deletes_inside_source_tree(tmp_path, capsys):
    repo = _git_repo(tmp_path / "repo")
    scratch = repo / "scratch"
    scratch.mkdir()
    (scratch / "debug.log").write_text(f"token={FAKE_KEY}\n", encoding="utf-8")

    code = check_secrets.main(
        ["--root", str(repo), "--logs-dir", str(scratch), "--purge-logs", "--yes"]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert (scratch / "debug.log").exists(), "purged a file inside the source tree"
    assert "source tree" in captured.err


def test_purge_skips_worktrees_and_git_metadata(tmp_path, capsys):
    repo, logs = _purge_fixture(tmp_path)
    worktree = logs / "some-wt"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    (worktree / "keep.txt").write_text(f"token={FAKE_KEY}\n", encoding="utf-8")
    gitdir = logs / ".git"
    gitdir.mkdir()
    (gitdir / "config.txt").write_text(f"token={FAKE_KEY}\n", encoding="utf-8")

    check_secrets.main(["--root", str(repo), "--logs-dir", str(logs), "--purge-logs", "--yes"])
    capsys.readouterr()

    assert (worktree / "keep.txt").exists(), "purged a file inside a worktree"
    assert (gitdir / "config.txt").exists(), "purged git metadata"


# --- env-assignment detector coverage ---------------------------------------

# Built at runtime so the fixture lines are not themselves scanner findings.
_SHORT_KEY = "Q7mZ" + "9xK2"
DETECTED_LINES = [
    f"FOO_KEY={_SHORT_KEY!r}",          # short _KEY name, 8-char value
    f"db_password = {_SHORT_KEY!r}",    # lowercase name
    f"MY_TOKEN={_SHORT_KEY}",           # bare 8-char value
    f"GROQ_API_KEY=sk_live{1234567890}",  # longer provider-ish value
    f"client_secret: {_SHORT_KEY}",     # env/YAML colon style
]


@pytest.mark.parametrize("line", DETECTED_LINES)
def test_env_assignment_detects_broadened_forms(line):
    assert "api-key-assignment" in check_secrets._scan_line(line)


@pytest.mark.parametrize(
    "line",
    [
        "api_key = settings.llm_api_key",
        "api_key: str = ''",
        "max_tokens = 2000",
        'if api_key == "abc12345":',
        'hash_api_key("Q7mZ9xK2")',
        "STORAGE_KEY = 'ira_api_key'",
        "DEMO_ADMIN_KEY=admin-demo-key",
        "table_key: tuple[int, int] = {}",
        'LLM_API_KEY = "${LLM_API_KEY:-changeme}"',
        "password = os.getenv('PASSWORD')",
    ],
)
def test_env_assignment_ignores_ordinary_code(line):
    assert "api-key-assignment" not in check_secrets._scan_line(line)
