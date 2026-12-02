# Progress

## P1 — recorded Qwen validation on LIBERO-PRO (2026-12-02)

On spatial task 0, validation init 45, Qwen received simulated camera frames,
called segmentation and robot tools, and received feedback from move_to,
pi0_pick and a gripper command. On the retry, 16 of 18 provider requests
returned HTTP 200 and two were rate-limited. The 92 image references include
frames repeated across prompts. The cumulative 1 CNY pilot cap stopped the
run before the simulator reported success. This pilot produced no successful
training demonstration. See [the run summary](reports/teacher_harness_pilot.json).

The first attempt exposed over-reservation for base64 image data. Both trials
together cost an estimated 0.727536 CNY at the project's non-cached rates.
Including P0 diagnostics, these runs used approximately 0.228 GPU-hours.
Raw recordings remain in ignored `runs/`. The logs also show the teacher
sometimes supplied strings for numeric or array arguments; the tool reported
those errors and the original responses were preserved.

## P0 — real LIBERO-PRO environment verified (2026-12-02)

The pinned, patched RPent ran on one Linux GPU with the existing LIBERO-PRO
assets, frozen pi0.5 and SAM3. The complete check passed 13 assertions on
`libero_spatial_task/0`: reset, 1024×1024 RGB-D, one step, a five-action
chunk, fixed physical initial states (45, 45, 46) and service readiness.
Same-seed object-state difference was below 3e-14; camera pixels differed
across process restarts. The final check took 113 seconds. Including setup
attempts and diagnostics, P0 used 0.105865 GPU-hours and zero paid requests.
See [the verified report](reports/p0_real.json). Per-device memory at
readiness includes other processes on the shared machine.

## P0 — initial CPU-only milestone (historical)

Repository scaffold, isolated CPU environment, pinned submodules and public model discovery are implemented.
Both RPent patches were applicability-tested and reverted; the committed checkout is clean.
CPU mock completed 2 rounds / 72 synthetic episodes / fake weights v002.
Upstream tests: 235 passed; project tests: 13 passed. Real reset/render/step, model services and checkpoints remain unconfigured.
P1 is not unlocked for episodes. No real trajectories or trained weights exist.

GPU hours used/reserved: 0 / 0 of 50. Paid API: 20 validation requests, 0.0031 CNY cumulative (see Harness stage below).
See `reports/p0.md` for the final CPU validation record and `reports/teacher_check.json` for the teacher validation.

## Harness stage (2026-12-02) — teacher API wiring COMPLETE, real env still PENDING

Survey of the pinned upstreams delivered in `docs/harness_survey.md` (control plane,
RPent runtime, patch inventory, remote-teacher recipe with five verified mechanics,
proxy/RL constraints, gap analysis vs the reference works, risks).

Teacher validation (`scripts/teacher_check.py`, cost-gated): `qwen/qwen3.8-flash-next`
on Qiniu passed all 10 probes — text, vision (image_url; provider requires >10 px),
**native OpenAI tool_calls** (the pydantic-ai parse path), body `top_k`, `max_tokens=32768`,
sampling fields (`temperature/top_p/presence_penalty/seed`) and `reasoning_effort=low`.
Endpoint enforces RPM rate limits (429 with backoff handled). Spend 0.0031 CNY of the
authorized 50 CNY; ledger `reports/api_ledger.json`, report `reports/teacher_check.json`,
findings in `docs/teacher.md`.

Teacher-collection harness variant ready: `configs/harness/rpent_teacher_api.yaml` +
`configs/harness/tasks_pilot.jsonl` (remote model.url, no serve_cmd, eval.direct, key
passed through the controller environment; DO-NOT-TRAIN guard for the proxy 401 trap).
It parses cleanly under upstream `rl/harness_cfg.load`.

At the time of the initial API check, pending items were: disk-plan checkpoints (pi0.5, sam3, LIBERO-PRO assets),
RPENT_ENV build, patches applied, EGL reset/render/step verification (P0 completion),
training-use permission from the provider (hard gate for P2 collection).

