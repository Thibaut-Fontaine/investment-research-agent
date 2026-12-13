# Security and key operations

This project uses one external model credential (DeepSeek), optional
LangSmith tracing, and local demo credentials. This runbook covers where
secrets live, how to handle them, and what to do after an exposure.

## Secret inventory

| Name | Purpose | Where it lives | Committed? |
|---|---|---|---|
| `LLM_API_KEY` | DeepSeek / OpenAI-compatible model access | repository `.env` | never |
| `LANGSMITH_API_KEY` | optional tracing | repository `.env` | never |
| `DEMO_*_KEY` | local demo users only (not external) | `.env` / `.env.example` | demo values only |
| `DATABASE_URL` | local PostgreSQL credentials | `.env` | never |

`.env` is at the repository root: `/home/thibaut/investment_agent/.env`.
It is git-ignored, mode `600`, and created by copying `.env.example`.
`.env.example` contains names and placeholders only; it must stay free of
real values.

## Key handling rules

- Never paste a real key into source, tests, docs, issues, chat, or shell
  history. Load it from `.env` / the environment at runtime.
- Never print a key while debugging. Redact with `${VAR:0:3}…` or a length
  check instead of echoing the value.
- Do not commit `.env`, PDFs, reports, logs, databases, or private keys; all
  are covered by `.gitignore`.
- Keep `.env` at mode `600` and never copy it into a container image, a
  worktree, or `/tmp`.
- Demo keys are not provider credentials, but do not reuse them outside
  demo mode.
- Rotate a key immediately if it was printed, committed, or shared.

## Incident response

1. **Stop exposing it.** Do not repeat the value in terminal output, logs, or
   chat. Close the leaking buffer.
2. **Assess.** Run the scanner in report mode and check history:
   `python scripts/check_secrets.py` and
   `git log --all -S 'sk-' --oneline`.
3. **Purge local scratch files.** Run
   `python scripts/check_secrets.py --purge-logs --dry-run` to list candidates,
   then `python scripts/check_secrets.py --purge-logs --yes` to delete them.
   The purge is limited on purpose:
   - it only looks at the scan scope — git-tracked files plus the
     `--logs-dir` tree (default `/tmp/opencode`). A key pasted into some other
     scratch file, a shell history, or another directory is **not** found; look
     for those by hand;
   - it only deletes regular files whose extension is `.log`, `.jsonl` or
     `.txt`;
   - it never deletes anything inside the source tree, inside a git worktree,
     or under a `.git` directory, and it never prints values;
   - without `--yes` (or `--dry-run`) it deletes nothing and exits `2`.
4. **Rotate first, then clean history.** Assume any printed key is
   compromised even if no committed copy is found. If a key reached a commit,
   rotate before rewriting history; history rewriting needs owner approval
   and coordination with anyone who cloned the repository.
5. **Update and verify.** Put the new value in `.env`, restart the API, and
   confirm a real model call works. Revoke the old key at the provider.
6. **Record it.** Add the date, scope, and rotation status to this file and
   to the task report. Never record the value itself.

## Incident record: DeepSeek key printed once

A local secret scan printed the real DeepSeek `LLM_API_KEY` once in agent
tool output. It was **not committed and not pushed**; `git ls-files` and a
pickaxe search over all commits found no key. A value-match sweep of
`/tmp/opencode` (the scanner's only log scope) found no persisted copy, so
there was nothing to purge there; other scratch locations were not searched.
**Rotation is still required** and is an owner action: assume the value is
compromised. This agent cannot rotate provider credentials.

## DeepSeek key rotation (exact procedure)

1. Sign in at <https://platform.deepseek.com>.
2. Open **API keys** and create a new key. Name it e.g.
   `investment-agent-YYYYMMDD`.
3. Update the local file without printing the value:
   `chmod 600 .env`, edit `LLM_API_KEY=` in `/home/thibaut/investment_agent/.env`,
   paste the new key, save.
4. Restart the API process (and any evaluation shell) so settings reload:
   stop/start `uvicorn app.main:app` or the running task.
5. Verify with a minimal request, e.g.
   `python scripts/demo.py` or an evaluation run; confirm no `401`.
6. Return to **API keys**, delete the old key, and confirm it is gone.
7. Run `python scripts/check_secrets.py` and confirm zero tracked findings.
8. Note the rotation date here (not the key): `Rotated: YYYY-MM-DD`.

If a leak is suspected but the platform shows only one key, create the
replacement first, switch over, then revoke the old one. Never leave two
active keys longer than the verification window.

## Pre-commit and manual checklist

There is no CI workflow in this repository yet: these checks are a local
pre-commit / manual checklist (optionally scripted as a git hook below).

```bash
python scripts/check_secrets.py --skip-logs   # must exit 0
git diff --check                              # whitespace / conflict markers
git ls-files | grep -Ei '\.(env|pdf|log|key|pem)$|(^|/)\.env$'   # must be empty
ruff check scripts/check_secrets.py
```

Optional local hook (not installed automatically):

```bash
printf '#!/bin/sh\nexec python scripts/check_secrets.py --skip-logs\n' \
  > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

### What the scanner detects

- Provider key formats: `sk-…` (OpenAI/DeepSeek/Anthropic style), GitHub
  `ghp_/gho_/ghu_/ghs_/ghr_`, AWS `AKIA…`, Google `AIza…`, Slack `xox?-`,
  Hugging Face `hf_…`.
- JWTs and `-----BEGIN … PRIVATE KEY-----` headers.
- Environment-style assignments (`api-key-assignment`). The name must end with
  `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD` or `CREDENTIAL(S)`, in any case
  and with any prefix (`FOO_KEY`, `db_password`). The operator may be `=`
  (any case) or `:` (env/YAML style). The value must be at least **8**
  characters (no upper bound) and contain no whitespace, quotes, `#`, `,`, `;`,
  `)`, `]`, `}`, `{`, `[`, `(`, `$`.
  Skipped on purpose: comparison operators (`==`, `!=`, `>=`, `<=`), values that
  reference code (`settings.x`, `os.getenv(...)`, `hash_api_key(...)`),
  `${VAR:-default}` interpolation, bare identifiers without digits
  (`ira_api_key`, `admin-demo-key`), placeholders (`…example…`, `changeme`,
  `<…>`, `${…`), and Python annotations (`table_key: tuple[int, int]`).
  Known gap: an alpha-only value of 8–15 characters that looks like a name
  (`correcthorse`) is not reported.
- High-entropy tokens (32+ chars, entropy ≥ 4.2, near a key/token/secret word).

It reports file/line only, never the value. It is a safety net, not a
substitute for rotation or for reviewing diffs before staging.

`python scripts/check_secrets.py --self-test` runs synthetic offline fixtures
and is part of the targeted test suite.
