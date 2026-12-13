"""Targeted tests for scripts/check_secrets.py (no database, no network)."""

import subprocess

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
