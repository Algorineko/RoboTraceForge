# Progress

## P1 — collection-time Run / Task / Episode / Turn records (2026-12-03)

The single-episode launcher now accepts a batch run ID. The gateway writes each
teacher decision as it happens, and records failed requests and internal retries
separately. On close, the harness adapter joins tool receipts by call ID and
records the simulator's binary verdict and its source when the episode is
scorable. The dashboard can inspect one turn's observations and execution
feedback. See [collection records](docs/setup.md#collection-records).

Offline verification fed the 18 archived requests from
`teacher_live_20261202T132038964415Z` through the new gateway with their recorded
provider responses and the original RPent transcript. The result matched all
16 teacher decisions and 21 tool receipts (8 returned an error), including the
last call. All 92 image references matched their original bytes (82 in
successful requests, 10 in two rate-limited requests, 21 distinct image hashes).
The transcript reports a budget cutoff; the new record keeps `solved=false`,
`end_reason=api_budget` and `final_reward=null`. This verification replayed an
existing validation episode with zero new paid requests and zero GPU hours.

## P1 — first recorded teacher episode SOLVED (2026-12-02, main GPU host)

`runs/teacher_live_20261202T142745Z/`: teacher `qwen/qwen3.8-flash-next` (via the
recording gateway) drove RPent on `libero_spatial_task/0` seed 45 (val init) and the
simulator verdict is **solved=true, success_rate 1.0** (eval report in the run dir).
**30 planner turns recorded, 30/30 OK, all with native tool_calls, 220 camera images
(94 MB), 0.89 CNY, ~27 s/turn.** A first attempt (T142504Z) failed at turn 9 on the
provider's RPM limit — the gateway now retries 429 with backoff transparently.

## P1 — recorded Qwen validation pilot (2026-12-02, validation host)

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

## P0 — real LIBERO-PRO environment verified (both hosts, 2026-12-02)

Main GPU host (`runs/p0-real-20261202T141353Z/`, `reports/p0.md`): real EGL
reset / 1024² depth render / step / chunk_step with real observations, fixed-init
determinism (same seed ⇒ privileged raw state byte-identical across processes,
30 state keys, 0.0 max diff; rendered images differ only at rasterization edges),
pi0.5 executor + SAM3 perception services ready. ≈2.5 GPU·h bring-up
(checkpoints 7.0G pi0.5 + 3.45G sam3.pt; LIBERO-PRO assets + base scene XMLs;
torch pinned 2.11.0+cu128; rpent-openpi 0.2.2; patches applied, write-tree
c2cc16ec…). Reproduce: `bash scripts/p0_env_check.sh`.

Validation host: the pinned, patched RPent ran with the existing LIBERO-PRO
assets, frozen pi0.5 and SAM3. The complete check passed 13 assertions on
`libero_spatial_task/0`: reset, 1024×1024 RGB-D, one step, a five-action
chunk, fixed physical initial states (45, 45, 46) and service readiness.
Same-seed object-state difference was below 3e-14; camera pixels differed
across process restarts. The final check took 113 seconds. Including setup
attempts and diagnostics, P0 used 0.105865 GPU-hours and zero paid requests.
See [the verified report](reports/p0_real.json). Per-device memory at
readiness includes other processes on the shared machine.

## Harness & teacher stages (2026-12-02) — COMPLETE

- Teacher validated (10/10 probes: text, vision, native tool_calls, sampling) —
  `reports/teacher_check.json`, `docs/teacher.md`; 0.0031 CNY of authorized 50 CNY.
- Collection gateway (`src/roboforge/gateway`) records every planner call
  (messages/image refs/tools/usage/cost) into `requests/ + images/ + session.jsonl`
  with per-request cost gate (402 on exhaustion); verified end-to-end on both hosts.
- Observation dashboard `bash scripts/dashboard.sh` (127.0.0.1:18765): budget/GPU/
  teacher status, episode browser + simulation frame player, interactive ops
  (P0 env check; one recorded teacher episode; stop), ledger table.
- Pilot harness variant `configs/harness/rpent_teacher_api.yaml` +
  `tasks_pilot.jsonl` (libero_spatial_task/0; train 11-13, val 45-49; no eval split
  until P5).

This closes the loop: real teacher → real harness → real verdict → recorded
trajectory. P1 pilot scale-up (val 45-49, paired runs, ~50% target) is now
unblocked; P2 collection still requires the owner's confirmation of the provider's
training-use permission (hard gate).

## Next: P1 unlock conditions

P1 pilot measurements per ROADMAP (teacher val measurement, paired student runs).
P2 collection remains gated on provider training-use permission (owner decision).

## Earlier CPU-only record (initial construction)

Repository scaffold, isolated CPU environment, pinned submodules and public model discovery are implemented.
CPU mock completed 2 rounds / 72 synthetic episodes / fake weights v002.
Upstream tests: 235 passed; project tests: 20 passed. CPU success is not a robot result.
Paid API: validation + gateway probe requests only, cumulative spend in `reports/api_ledger.json`.
