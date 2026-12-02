# Repository collaboration

- Follow ROADMAP.md in order. P0 is incomplete until real reset/render/step is verified.
- Keep thin adapters; reuse pinned AgenticRoboRL and RPent. Never report mock as robot results.
- Each stage updates PROGRESS.md and runs/ledger.csv; commits use feat:, fix:, or chore:.
- Never commit secrets, user identities, workstation paths, docs-local, raw logs/images or checkpoints.
- Use .venv only. Do not modify sibling repositories, system Python or shared GPU jobs.
- CPU smoke is allowed. Paid inference defaults off; obtain a concrete budget before collection.
- GPU budget: 50 GPU hours total, reserve planned usage before starting; prefer GPU index 1.
- Check git diff and staged files before pushing. No force pushes on the shared branch.
