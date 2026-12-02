# Progress

## P0 — PARTIAL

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

Still pending before any episode: disk-plan checkpoints (pi0.5, sam3, LIBERO-PRO assets),
RPENT_ENV build, patches applied, EGL reset/render/step verification (P0 completion),
training-use permission from the provider (hard gate for P2 collection).

