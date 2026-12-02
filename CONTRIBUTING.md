# Contributing

Run `bash scripts/setup.sh`, `.venv/bin/python -m pytest -q`, and
`bash scripts/smoke.sh --mode cpu`. Upstream CPU smoke is explicitly synthetic.
Use `feat:`, `fix:`, or `chore:` commit prefixes. Contributors work directly on `main`. Start clean and sync
with `git pull --rebase origin main`. Review and commit your changes, run the
same pull again, rerun affected checks if the base changed, then `git push origin main`.
If another push wins the race, repeat the rebase. Keep paths relative and local values in `.env`.
Never publish raw run artifacts without reviewing them for secrets and private paths.
Do not edit submodules silently: record SHA, patch selection and provenance.
