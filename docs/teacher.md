# Teacher provider investigation — 2026-12-02

Provider: `https://api.qnaigc.com/v1`, OpenAI-compatible API.
An unauthenticated GET `/models` returned these exact Qwen3.8 IDs:

- `qwen/qwen3.8-max`
- `qwen/qwen3.8-flash-next`
- `qwen/qwen3.8-omni-flash`

No Qwen3.8-27B ID was found in this public catalog. This does not rule out a private endpoint.
Use `qwen/qwen3.8-flash-next` as the initial **candidate**, preserving its distinct model lineage.
The official model catalog describes Qwen3.8 Flash as multimodal and tool-capable. Published
non-cached input/output rates observed were 0.001 / 0.003 CNY per 1K tokens; verify at execution time.
A GET directory listing proves neither account access nor successful vision/tool interaction.
No inference request was made; API spend is zero. Credentials are not needed for public discovery
and have not been written into project files.

Before collecting: confirm provider training-use permission, approved budget, image + tool schema,
assistant/tool multi-turn compatibility, usage accounting and provider revision metadata. Do not
forward simulator privileged state or private data. No fallback to another teacher without recording it.
There is currently no inference client; `RTF_ALLOW_PAID_API` is a reserved local setting, not an
implemented spending gate. Add a real request/cost gate when implementing P1.

Sources:
- [Official model directory endpoint](https://apidocs.qnaigc.com/397274067e0)
- [Official model catalog](https://www.qiniu.com/ai/models)
- [Official integration documentation](https://developer-doc.qiniu.com/products/aitokenapi/inference-api/1-real-time-ai-interface-api)

### Inference validation — 2026-12-02 (scripts/teacher_check.py, gate-armed, 50 CNY budget)

Model `qwen/qwen3.8-flash-next` at `https://api.qnaigc.com/v1`, authenticated key: all
10 probes passed; total probe spend **0.0031 CNY** (cumulative ledger:
`reports/api_ledger.json`).

| Probe | Result | Note |
|---|---|---|
| text chat completion | OK | baseline |
| `image_url` multimodal input | OK | requires image height/width > 10 px (first probe with an 8x8 PNG got 400 "The image length and width do not meet the model restrictions"); RPent sends 256x256 camera frames, far above the floor |
| `tools` array → **native OpenAI `tool_calls`** | OK | the only format pydantic-ai `OpenAIChatModel` can parse — the critical path for driving RPent's toolkit |
| body `top_k: 20` | accepted | tolerated (not a vLLM-only reject as feared); our harness variant keeps it dropped anyway — fewer nonstandard fields, no functional need |
| `max_tokens: 32768` | accepted | upstream's value works; our variant stays at 8192 until truncation is observed |
| `temperature` / `top_p` / `presence_penalty` / `seed` | accepted individually | every sampling flag in our eval cmd is safe |
| `reasoning_effort: "low"` | accepted | upstream `--reasoning-effort low` is safe |

Operational findings:

- The endpoint enforces **RPM rate limits** (HTTP 429 `rate_limit_rpm_exceeded` after
  ~6 rapid requests). `scripts/teacher_check.py` retries with backoff; the harness
  variant starts at `episodes_parallel: 2` — keep pacing in mind if raising it.
- Served model id echoes `qwen/qwen3.8-flash-next` (no deeper revision string is
  exposed); every request in `reports/api_ledger.json` records it.
- `training_use_permission` remains **unverified** — this validation covers interface
  compatibility only. P2 trajectory collection stays blocked until the owner confirms
  the provider's terms allow distillation/training use of outputs.
- Reproduce: `. scripts/env.sh teacher && .venv/bin/python scripts/teacher_check.py`
  (paid; gated by `RTF_ALLOW_PAID_API=1` + budget checks).
