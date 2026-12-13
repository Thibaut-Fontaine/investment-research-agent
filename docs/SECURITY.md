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
   `python scripts/check_secrets.py --purge-logs` to delete flagged files
   under `/tmp/opencode`. It never touches source worktrees and never prints
   values.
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
`/tmp/opencode` found no persisted copy, so there was nothing to purge.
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

## Pre-commit and CI checklist

Run these before every commit and in CI:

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

The scanner flags provider keys (`sk-…`), uppercase `*_API_KEY=` / `*_TOKEN=`
assignments, private-key headers, and high-entropy tokens. It reports
file/line only, never the value. It is a safety net, not a substitute for
rotation or for reviewing diffs before staging.

`python scripts/check_secrets.py --self-test` runs synthetic offline fixtures
and is part of the targeted test suite.
