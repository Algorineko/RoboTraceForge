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

## Real simulator: pending

Read pinned `third_party/AgenticRoboRL/README.md`, its
`docs/install_known_issues.md`, and `harnesses/rpent_libero/harness.yaml` first.
RPent and AgenticRoboRL are both Apache-2.0; other dependencies/models/assets retain their terms.
The upstream environment recommendations include transformers 4.57.6,
pydantic-ai-slim 2.49.0 and a separate vLLM 0.28.0 environment. These are **not yet installed or tested here**.

Run `bash scripts/prepare_rpent.sh` once on a clean pinned checkout to apply the compatibility
patch followed by the concurrency fix. This intentionally makes the RPent checkout dirty;
record both patches with every real run. Patch applicability was validated during initialization,
then reverted so fresh submodules remain clean. Do not reset somebody else's submodule edits.
The concurrency fix changes behavior relative to the published paper configuration.

Create separate RPENT_ENV, PLANNER_ENV and TRAIN_ENV locally; set RPENT_DIR to the resolved
checkout path only in local configuration, plus PI05_CHECKPOINT and SAM3_CHECKPOINT.
No checkpoint is present yet. Review SAM3's missing BPE file and robosuite's NullMount
installation fixes from the upstream known-issues document within the isolated RPent environment.

Before unlocking P1: verify EGL render/reset/step, fixed initial states, frozen executor,
independent success verdict, and text/image/tool-call/multi-turn planner compatibility.
Reserve GPU hours before starting; use device 1 initially. Do not start collection just because
CPU smoke passes. `--mode real` is intentionally unavailable until that integration is implemented.
