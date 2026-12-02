# Contributing

Run `bash scripts/setup.sh`, `.venv/bin/python -m pytest -q`, and
`bash scripts/smoke.sh --mode cpu`. Upstream CPU smoke is explicitly synthetic.
Use `feat:`, `fix:`, or `chore:` commit prefixes. Work on a branch, review the diff,
and avoid rewriting shared history. Keep paths relative and local values in `.env`.
Never publish raw run artifacts without reviewing them for secrets and private paths.
Do not edit submodules silently: record SHA, patch selection and provenance.
