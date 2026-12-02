# Harness survey — upstream mechanics and remote-teacher wiring

Date: 2026-12-02. Revisions: `third_party/AgenticRoboRL` @ `ca9eaaf` (clean),
`third_party/RPent` @ `f70d720` / `v0.1~122` (clean, unpatched by design).
Patch sha256s are recorded in `configs/environment.lock.yaml`
(`patches_state: validated_then_reverted_clean_checkout`). Nothing in this document
has been run against the real simulator; every claim below cites source at the
pinned revisions.

## 1. Control plane (AgenticRoboRL)

`rl/local_ctl.py` implements the full round loop on one machine:

- `train`: per round — rollout (episodes through the recording proxy) → build
  (`rl/build_round.py`: groups, RLOO advantages, `round_stats.json`) → train
  (`rl/train_rl.py`: dual-clip PPO, FSDP2, gate-A token-identity check per sample).
  State persists in `<run>/state.json`; `STOP` halts after the current phase.
- `eval`: one attempt per (task, init) for a named `--init-key`
  (`init_ids` | `val_init_ids` | `eval_init_ids`); `--shard I/N` with
  `--shard-by task|episode` splits work across controllers. `merge-eval`
  merges shard reports.
- Data collection protocol: run `eval --init-key init_ids --shard-by episode` on
  the training inits. That is what the `--shard-by episode` mode exists for
  (`local_ctl.py:463-464`, `tests/test_local_ctl.py:241-264`).

`Stack` (`local_ctl.py:130-168`) starts, per run: the model server (`serve_cmd`,
optional — omitted means no local server), the recording proxy
(`rl/proxy.py`, only when `proxy=True`), then every `services:` entry. Episodes
run through a thread pool; finished episodes (`episode_done.json`) are never
rerun; half-run dirs are renamed `.stale_*`.

Process environment semantics (`local_ctl.py:78`, `:194`):
`env = {**os.environ, **episode.env}` — the episode inherits the controller's
environment, and `episode.env` overrides individual keys. This is the mechanism
our remote-teacher config relies on (see §5): upstream pins
`OPENAI_API_KEY: EMPTY` in `episode.env`; we omit that key so the real key
exported from `.env` reaches the planner process.

`harness.yaml` schema (`rl/harness_cfg.py:1-43` docstring, loader `:120-199`):
`name`, `adapter` (reads episodes for build), `tasks` (path resolved relative to
the config file's directory, `:130`), `group_size` (>=2), `episodes_parallel`,
`proxy_port`, `model{url, serve_cmd?, ready_timeout_s}`, `services[{name, cmd,
ready_url?, ready_timeout_s}]`, `episode{cmd, dir, timeout_s, cwd, env}`,
`build{turns_per_episode, args}`, `eval{direct?, cmd?}`, `train{cmd?}`.
Template variables: `task_id, task_path, init_id, attempt, episode_dir,
episode_key, model_url, weights, weights0, round, run_dir, config_dir, python`,
every field of the task's `tasks.jsonl` line, and every `--var NAME=VALUE`.
`model.url` must NOT include `/v1` — readiness probes `<url>/v1/models`
(`:150`) and direct eval appends `/v1` (`:192`).

Adapter contract (`rl/adapters/rpent_libero.py`): reads RPent's own
`transcript_*.json`; verdict = `"solved"` plus error classification
(`context_overflow` / `infrastructure` / `agent` by string match, `:17-45`);
`reward = 1.0 if solved else 0.0` for valid episodes (`:87`); group key
`(suite, task, seed)` (`:91-92`). Episodes whose transcript lacks `solved` are
classified `infrastructure` (`:60-62`) — that field is added by patch 1 (§4).

`weights_arg` (`local_ctl.py:293-295`): a local directory becomes its absolute
path; anything else passes through verbatim — so `--weights qwen/qwen3.8-flash-next`
flows unchanged into `--model openai-chat:{weights}` in the episode command.

One controller per GPU with per-GPU ports is the upstream convention
(`harnesses/rpent_libero/harness.yaml:10-15`): `--var gpu=N --var model_port=181NN
--var proxy_port=182NN --var vla_port=183NN --var sam3_port=184NN`.

## 2. RPent runtime (the harness itself)

Per episode, the RPent CLI spawns its own `env_server`
(`robots/libero/env_server.py`: MuJoCo + EGL rendering, HTTP RPC) while the VLA
(`pi05_vla_server`) and perception (`sam3_server`) are shared harness services;
the agent process imports no torch/simulator. Everything crosses the wire as
numpy over HTTP `POST /call`.

- Headless rendering is EGL-only (`env_server.py:33-38`:
  `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`). The env server deliberately clears
  `CUDA_VISIBLE_DEVICES` and pins `MUJOCO_EGL_DEVICE_ID` + `torch.cuda.set_device`
  instead (`:330-356`) because robosuite asserts
  `MUJOCO_EGL_DEVICE_ID in CUDA_VISIBLE_DEVICES` at import time and crashes on
  multi-GPU boxes where the EGL order differs. The VLA/SAM3 servers do set
  `CUDA_VISIBLE_DEVICES=<n>`.
- Observations: 256x256 RGB-D from two cameras (agentview + wrist) per tool
  call, plus on-demand 1024x1024 renders with world-map depth back-projection
  (`robots/libero/tools.py:901-1129`). Privileged state (object coordinates) is
  withheld from the planner — `dump_state` exports `object_names` only (`:912-916`).
- Success verdict: the LIBERO termination predicate `terminated` from
  `env.step`/`chunk_step`, latched by `LiberoToolkit.solved()`
  (`robots/libero/toolkit.py:155,209-211`).
- Initial states: `--seed` selects a fixed init state
  (`specific_reset_id = first_id + seed % trials`, `env_server.py:120-123`).
  The 8 suites x 10 tasks split (train 11-44 / val 45-49 / test 1-10) lives in
  `harnesses/rpent_libero/tasks.jsonl`.
- `--knowledge-profile proven` (patch 1): the paper's zero-shot setting — no
  task memory, no global memory, file tools confined to guides + the episode's
  own output directory; also skips `ensure_resources` (no memory-corpus sync).

## 3. Assets the real stack needs

| Artifact | Source | Notes |
|---|---|---|
| `PI05_CHECKPOINT` | HF `RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT` | `--exclude optimizer.pt` (RPent README) |
| `SAM3_CHECKPOINT` | HF `facebook/sam3` (**gated**) / ModelScope mirror | file `sam3.pt`; pip pkg pinned `sam3==0.1.4` |
| LIBERO-PRO assets | `liberopro-download-assets --skip-existing` | from `rpent-liberopro`; HF mirror `HF_ENDPOINT=https://hf-mirror.com` documented |
| Memory corpus | HF dataset `RLinf/RPent-memory` | auto-synced by `ensure_resources`; skipped under `--knowledge-profile proven` |

Post-install fixes (`docs/install_known_issues.md` in AgenticRoboRL):
(1) sam3 0.1.4 misses `assets/bpe_simple_vocab_16e6.txt.gz` — download from
openai/CLIP into the installed package; (2) liberopro floor-mounted robots crash
robosuite 1.5.2 — patch `default_base` to return `"NullMount"`; **reinstalling
the RPent extras silently undoes fix (2)**. `mujoco==3.3.0` is pinned because
MuJoCo 3.4+ changes LIBERO settling (`RPent pyproject.toml:64-66`).

## 4. Patch inventory (`third_party/AgenticRoboRL/patches/rpent/`)

- `rpent_f70d720.patch` (8 files, +303/−9): adds `--knowledge-profile proven`
  (new `robots/libero/prompts/knowledge_eval.py` + confined file tools), the
  sampling flags (`--temperature/--top-p/--top-k/--presence-penalty/--generation-seed`),
  `--no-send-back-thinking` (openai-chat only), and writes `"solved"` +
  `"agent_error"` into the transcript (`rpent/cli/main.py` hunk). **Without this
  patch every episode is classified an infrastructure failure by the adapter.**
- `rpent_f70d720_concurrency_fix.patch` (2 files, +9/−4): backport of upstream
  PR #150; at stock f70d720 overlapping tool calls fail with
  `another tool operation is still active`. Every paper number was produced
  WITHOUT this fix (`patches/rpent/README.md:47-50`); we apply both for new
  experiments and record both hashes per run (`scripts/prepare_rpent.sh`).

Sampling-flag semantics (patch, `rpent/planner/api_loop.py` hunk):
"Only what the caller set is sent" — `temperature/top_p/presence_penalty` go in
as normal OpenAI fields, `--generation-seed` becomes `seed`, and `top_k` goes
into the request body via `extra_body` (a vLLM extension; Chat Completions has
no `top_k` field). Not passing `--top-k` means the field is never sent.

## 5. Teacher recipe via a remote OpenAI-compatible API

Teacher = `qwen/qwen3.8-flash-next` on Qiniu (`https://api.qnaigc.com/v1`,
OpenAI-compatible). Key verified 2026-12-02 via authenticated `GET /models`;
model listed available (ctx 1M, max_tokens 128K). Five mechanics make the
remote teacher work with zero upstream code changes:

| # | Mechanism | Evidence |
|---|---|---|
| 1 | `model.url: https://api.qnaigc.com` (no `/v1`); `eval.direct: true` ⇒ `model_url = <url>/v1` | `harness_cfg.py:192` |
| 2 | No `serve_cmd` ⇒ no local model server started | `Stack.__init__`, `local_ctl.py:140` (`if m.get("serve_cmd"):`) |
| 3 | Direct eval still starts pi05/sam3 services (they are always started); only the proxy is skipped (`Stack(..., proxy=not direct)`) | `local_ctl.py:488` |
| 4 | `--weights qwen/qwen3.8-flash-next` ⇒ model id on the wire | `weights_arg`, `local_ctl.py:293-295` |
| 5 | Omit `OPENAI_API_KEY` from `episode.env` ⇒ the real key exported from `.env` passes through | env merge `local_ctl.py:78`; pydantic-ai reads `OPENAI_API_KEY` (`rpent/planner/base.py:151-168`) |

Our variant: `configs/harness/rpent_teacher_api.yaml` +
`configs/harness/tasks_pilot.jsonl`. Planner call path: RPent `--planner api`
→ pydantic-ai `OpenAIChatModel` → standard chat completions with `image_url`
data URIs (BinaryContent conversion), a `tools` array per turn, and parsed
`tool_calls` replies. RPent already handles image-rejection 4xx with a clear
message (`rpent/planner/api_loop.py:691-703`).

Compatibility table — parameters upstream's eval command sends that a strict
remote API may reject (validated in isolation by `scripts/teacher_check.py`):

| Parameter | Upstream eval | Wire form | Our variant |
|---|---|---|---|
| `--top-k 20` | sent | body `top_k` via `extra_body` (vLLM-only) | **dropped** |
| `--max-tokens 32768` | sent | body `max_tokens` | 8192 (raise only if truncation observed) |
| `--reasoning-effort low` | sent | request field via pydantic-ai `Thinking` | kept, probed |
| `temperature/top_p/presence_penalty/seed` | sent | standard fields | kept |

## 6. Proxy / RL constraints

`rl/proxy.py` (training rollouts) is vLLM-bound by design
(`harnesses/README.md:36-37`): it adds `logprobs: true, return_token_ids: true`
(`:44`), reads back `prompt_token_ids` / `choices[].token_ids` / per-token
logprobs (`:171-188`), and forwards **no Authorization header** (`:128`,
`client.post(path, json=body)`). Consequences:

1. Teacher trajectory collection uses `eval` (direct, no proxy, no token-level
   recording). The SFT path is covered by RPent transcripts + upstream
   `sft/rpent/replay_build.py` (teacher requests rebuilt under the student's
   template) — exactly the ROADMAP P2 plan.
2. RL training rollouts (P4) must run a **local student on vLLM** with a
   separate harness config (local `serve_cmd`, token ids + logprobs available,
   gate-A template identity guaranteed).
3. Footgun: running `local_ctl.py train` with the teacher config sends every
   planner call through the proxy to the remote API → 401s (no auth header) →
   adapter classifies them as **agent failures (reward 0, valid)** — silently
   corrupting the round and burning GPU hours. The teacher config therefore
   carries a DO-NOT-TRAIN header comment and no `train:` section.

## 7. Gap analysis vs the reference table (`docs-local/plan.md`)

| Work | Harness | Teacher | Student | SFT→RL | Relation to this project |
|---|---|---|---|---|---|
| AgenticRoboRL/RPent (pinned) | RPent (VLA-calling planner, recording proxy) | Qwen3.8-27B (HF, local) | Qwen3.5-9B | 65.1%→71.0% (upstream, third-party) | **Primary recipe**: controller, harness schema, patches, build/train reused unchanged |
| CaPtain (arXiv 2610.40799) | CaPtain-Harness (code-as-policy primitives) | GPT-6 Astra synthetic | Qwen3.5-4B | 55.4%→73.8% | Reference only; physical-critic credit assignment out of scope |
| RoboHarness-RL (arXiv 2611.32016) | LiteHarness (layered memory) | teacher demos | Qwen3.5-9B | 57.8%→73.3% | Reference only; no-VLA route + layered memory cost reduction |
| Guava (arXiv 2606.18363) | Guava-Harness | GPT-5.4 via API (2,268 validated trajectories) | Qwen3.5-4B | 22.2%→87.1% | **Precedent for the remote-API teacher** this project relies on |

This project = AgenticRoboRL engineering skeleton + Guava-style API teacher.
Reuse unchanged: controller, harness_cfg, adapter, build/train, patches.
Adapt: own harness.yaml variant, teacher cost gate, pilot task split.
Explicitly NOT done: no new harness, no proxy rewrite, no custom RL algorithm.
Upstream success numbers are third-party results, never filled into our tables.

## 8. Budget knobs

- Teacher API published rates: 0.001 / 0.003 CNY per 1K input/output tokens
  (non-cached; unverified at runtime — see `docs/teacher.md`).
- Gate: `RTF_ALLOW_PAID_API=1` + `RTF_API_BUDGET_CNY>0` + key present +
  `configs/teacher.yaml` `paid_inference_enabled`/`api_budget_cny` +
  cumulative spend in `reports/api_ledger.json` (enforced by
  `src/roboforge/api_gate.py`).
- GPU hours: reserved per ROADMAP §3 before any GPU job
  (`used + reserved + planned <= 50`); CPU wall time recorded but not counted.

## 9. Risks

1. Tool-call format: pydantic-ai `OpenAIChatModel` parses native OpenAI
   `tool_calls` only. If the provider returns a nonstandard format, every
   planner turn errors — probed explicitly (teacher_check P3); unresolved means
   teacher-choice problem, escalated, no silent model switch.
2. Training-use permission for distillation is unverified
   (`configs/teacher.yaml: training_use_permission: unverified`). Validation
   requests only; P2 collection stays blocked until confirmed.
3. `top_k` rejection expected (dropped); `max_tokens: 32768` may exceed the
   flash model's output cap (8192 default); `reasoning_effort`/`seed`/
   `presence_penalty` acceptance probed per-field.
4. Disk: checkpoints must live on local disk — `/mnt/nas811` and `/mnt/nas_nfs`
   are root-owned and not writable (verified 2026-12-02). Never touch
   `/data/zhangjialiang/LSL-WAM` (other project, 66G).
5. GPU contention is dynamic (another user's pi0.5 server on GPU 1 is
   untouchable; our own LSL-WAM evals fluctuate). Re-check `nvidia-smi`
   immediately before any GPU launch; `episodes_parallel: 2` to start.
6. Provider serves `qwen/qwen3.8-flash-next` as an alias with no pinned
   revision; every request records the response `model` string into the ledger.
7. Network: github.com times out direct (tunnel proxy `127.0.0.1:17890` works);
   api.qnaigc.com and hf-mirror.com are reachable direct — keep proxy vars out
   of teacher runs.

## 10. Open questions for the owner

- Training-use permission from the provider (blocks P2 collection, not P1).
- Whether A40 (future) or quantized-local teacher fallback should be evaluated
  if the remote teacher proves weak — decision deferred until P1 numbers exist.
