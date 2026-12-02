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
