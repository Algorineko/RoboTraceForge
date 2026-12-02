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

The validation pilot uses a 10 CNY cumulative teacher API budget. The launcher
and gateway check prior spend in this checkout's `reports/api_ledger.json` plus
the estimated cost of the next operation. Starting a new run or episode uses
the same ledger. The project authorization in `configs/teacher.yaml` is 50 CNY.

For a paid pilot validation run, set `QINIU_API_KEY` locally and enable
`RTF_ALLOW_PAID_API=1` for the run. Existing installations can set
`RTF_API_BUDGET_CNY=10` in their project-local `.env`. The default teacher is
`qwen/qwen3.8-flash-next`. Use a validation initial
state from `configs/harness/tasks_pilot.jsonl`, for example:

```bash
.venv/bin/roboforge episode --gpu 1 --init-id 45
```

### Collection records

The CLI and dashboard launch one episode at a time. The CLI prints its directory.
Use the same `--run-id` across invocations to group a batch. Omitting it creates a
new run. Each invocation creates a fresh episode, even for the same task and init.
The current launcher accepts tasks and validation inits from the configured pilot.

```bash
.venv/bin/roboforge episode --run-id pilot-a --task-id libero_spatial_task/0 --init-id 45 --gpu 1
```

```text
runs/pilot-a/run.json
  tasks/libero_spatial_task/task_00/task.json
    episodes/<episode_id>/
      episode.json          # run, task, episode, init, split, requested model
      gateway/              # session.jsonl, raw request/response pairs, images/
      turns/turn_000.json   # one assistant decision, including zero or more tool calls
      attempts/             # failed requests, individual provider retries, local rejections
      eval/live/            # RPent transcript and evaluation report
      episode_result.json   # end reason, simulator verdict, reward and recording coverage
```

In a turn, `request_path` resolves to the teacher's full input history, tool schemas
and sampling settings. `observation_image_refs` lists frames since the previous
assistant message. `image_refs` includes frames repeated in the prompt history.
`assistant_content`, tool names, IDs and original arguments preserve what the
teacher returned. The complete response, including any provider-supplied reasoning
field, is at `response_path`. Turn file references are relative to the episode.
In the dashboard, select the episode, then choose a turn to inspect its frames and calls.

As soon as the gateway receives a decision it writes the turn. On episode close,
the launcher joins each call to its RPent receipt by ID. A tool may return an
error; its exact feedback is preserved. If a transcript is incomplete, an
identifiable receipt already present in a later planner request can supply the
feedback. A call without evidence of execution has status `unknown`.
`recording_complete` and `recording_issues` report capture quality independently
of the task outcome.

For a completed, scored episode, `final_reward` is the LIBERO binary task verdict
(1 solved, 0 unsolved). The teacher's `finish` is stored separately. A budget
cutoff, provider error, or missing reliable verdict leaves the reward null.
A transient HTTP 429 can be followed by a successful turn. These files are
collection records; the current pilot uses the validation split. Raw recordings
stay under ignored `runs/`. Older flat gateway runs remain readable in the dashboard.
