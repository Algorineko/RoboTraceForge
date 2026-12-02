# Setup and reproducibility

```bash
git clone --recurse-submodules git@github.com:Algorineko/RoboTraceForge.git
cd RoboTraceForge
bash scripts/setup.sh
.venv/bin/python -m pytest -q
bash scripts/smoke.sh --mode cpu
```

Python 3.10 CPU dependencies are pinned in `configs/cpu-requirements.lock.txt`.
Only this repository's `.venv` is modified. Raw smoke output goes under ignored `runs/cpu-*`.
Do not commit pip editable metadata or logs: these can contain local absolute paths.
The CPU script bypasses proxies for loopback traffic; shared shell proxy settings stay unchanged.
Ports 18290 and 18291 must be free. It runs fake rollout / fake train for 2 rounds × 6 groups,
then the upstream test suite. CPU success is not a robot result.

## Local observation dashboard

```bash
bash scripts/dashboard.sh          # http://127.0.0.1:18765
```

Single static page + small FastAPI over the repo's own evidence: budget (GPU·h and
API CNY vs the authorized caps), live GPU memory, teacher status and probe results,
episode list with simulator verdicts (CPU-mock runs are excluded so mock never reads
as robot results), per-task success-rate chart, transcript/image/log viewer, and the
runs ledger. The operations panel can launch a P0 check or a recorded teacher validation run.
The server binds to loopback by default.

## Real simulator and one recorded teacher episode

Initialize the pinned submodules, then apply the two upstream patches with
`bash scripts/prepare_rpent.sh` on a fresh checkout. Configure the project-local
`.env` from `.env.example`. Set `RPENT_DIR`, `RPENT_ENV`, `PI05_CHECKPOINT` and
`SAM3_CHECKPOINT` for the Linux GPU host. The RPent environment needs the
pinned RPent extras and the LIBERO-PRO assets. Installation notes are in
`third_party/AgenticRoboRL/docs/install_known_issues.md`.

From the repo root on that host, choose the reserved GPU and verify the environment:

```bash
bash scripts/p0_env_check.sh --gpu 1
```

The checker exercises reset, RGB-D rendering, step, action chunks, fixed
initial states and service readiness. Read the verdict in
`runs/p0-real-*/p0_env_check.json`. Skipping checks yields a partial result.

For one paid pilot validation run, set `QINIU_API_KEY` locally,
enable `RTF_ALLOW_PAID_API=1` and set `RTF_API_BUDGET_CNY` within the approved
cap. The default teacher is `qwen/qwen3.8-flash-next`. Use a validation initial
state from `configs/harness/tasks_pilot.jsonl`, for example:

```bash
.venv/bin/roboforge episode --gpu 1 --init-id 45
```

The command prints the local run directory. Its `gateway/session.jsonl` links
each model request, response and image. The simulator transcript and
`eval/live/report.json` carry the task verdict. Check `valid` and
`success_rate` alongside the number of recorded turns. A valid failed task
is still an observed episode. The CLI and dashboard use the same single-episode
launcher. Choose one per GPU at a time. Raw data stays in ignored `runs/`.
