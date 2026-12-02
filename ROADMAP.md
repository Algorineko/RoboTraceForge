# RoboTraceForge — 执行 Agent Roadmap

> Forge Compact Robot Agents from Expert Trajectories.
> 项目定位：面向具身智能算法岗的独立开源作品；不以论文创新、SOTA 或完整复现论文为目标。
> 版本：2026-12-02 / v0.1 规划。以下规模、预算及验收阈值是建议值，不是实测结果。

## 0. 执行总则（直接交给 Coding / Execution Agent）

你的任务是在独立仓库 `RoboTraceForge` 中实现一个真实可运行的 Teacher–Student Robot-Use Agent 项目：用开源大参数 Qwen VLM 在 RPent 中采集闭环交互轨迹；蒸馏至小参数 Qwen VLM；用仿真器真实成功判据进行多轮在线 RL；最后部署、评测、展示。只训练高层 planner；VLA、感知和仿真环境全部冻结。不得将第三方实现、已有 checkpoint 或论文数字冒充本项目成果。

执行顺序严格为 P0 → P1 → P2 → P3 → P4 → P5 → P6；P7 是可选增强。优先打通最短真实闭环，不重写 Harness、训练框架或模拟器，不引入无必要的防御性工程、通用插件框架、复杂微服务、前端或自定义 RL 算法。不要把本项目和 LSL-WAM 混为一个仓库或修改其环境、数据及作业。每完成一个阶段提交独立 commit，并更新 `PROGRESS.md`、`runs/ledger.csv`。如果不能满足验收条件，定位最小阻塞点、记录可复现命令与日志，再决定是否继续；不得自动扩大算力。禁止擅自启动收费 API、上传内部数据、公开凭据、提交真实机器人动作或修改共享环境。

首轮 50 GPU·h 硬上限，覆盖 P0–P6 的最小探索；CPU 不计入 GPU·h，但记录耗时。若真实吞吐量不足，缩小任务/轨迹数并优先交付真实 SFT 或基线复现，不把 mock 当真实结果。所有新付费 API 请求默认禁用（预算 0 元，需所有者显式授权才可启用）。达到上限或发现依赖、资源或许可障碍时，停止相关作业并报告实际状态。不要为了完成数字门槛反复刷测试集。项目周期建议 4–6 周（业余推进），阶段按验收而非日期解锁。

## 1. 范围与技术选型

| 模块          | 默认方案                                | 约束 / fallback                                              |
| ------------- | --------------------------------------- | ------------------------------------------------------------ |
| Robot Harness | RPent                                   | 优先使用 AgenticRoboRL 兼容的 RPent `f70d720` 与官方 patch；记录双方完整 SHA |
| Teacher       | Qwen/Qwen3.8-27B，冻结                  | 本地 BF16 2×48GB 优先；量化单卡仅在能力和兼容性测试通过后用；API 需授权及训练用途许可 |
| Student       | Qwen/Qwen3.5-9B                         | 与发布基线一致；4B 作为资源不足时的独立替代实验，不混用 9B 权重或比较结果 |
| 已训练基线    | AgenticRoboRL 官方 SFT 与 RL checkpoint | 清楚标注 upstream；可先复用其 SFT 做 RL 工程烟测             |
| 环境          | LIBERO-PRO                              | 先 1 个任务，后 3–5 个任务；不必完整 800 episodes；保留 LIBERO-Plus/留出任务为可选泛化评估 |
| 执行器        | RLinf π0.5 LIBERO checkpoint            | 使用官方 harness 指定版本，冻结；FastWAM 仅 P7               |
| 感知          | RPent 官方所需 SAM3、RGB-D 等           | 不给 planner 仿真器特权状态、成功标签或人工答案              |
| 推理          | vLLM + OpenAI-compatible API            | 兼容图像、工具 schema、返回格式；版本和 parser 按模型卡/上游配置实测 |
| SFT           | AgenticRoboRL 数据模板 + LoRA 优先      | 上游原生训练器为 FSDP；LoRA 属于本项目适配项，不假设现成支持。必要时使用原生 FSDP 小规模路径 |
| RL            | AgenticRoboRL 原生多轮 PPO/LOO          | 不默认重写 veRL/GRPO；先跑通 token/logprob/权重同步，之后才考虑 LoRA RL 适配 |
| 日志          | JSONL、CSV、TensorBoard 或本地报告      | 不要求云服务；原始日志与可发布数据分开                       |
| 部署          | 本地 vLLM + RPent + CLI demo            | 推理不依赖教师 API；记录 planner 和全系统 GPU 使用量         |

为何用 9B 而非直接 4B：现有 RPent 蒸馏/RL 发布权重是 9B，可以建立同架构的可复现基线。若 9B 无法在预算内完成训练，4B 是合理的工程备选，而不是无证据地认为更小一定能成功。优先冻结视觉编码器，保留原生多模态处理；不强行重新训练视觉编码器或 VLA。

## 2. 数据流与组件边界

```mermaid
flowchart TD
    T[Qwen 27B Teacher / frozen] --> H[RPent Harness]
    H <--> E[LIBERO-PRO + frozen pi0.5 + perception]
    H --> L[Model-call recorder + episode logs]
    E --> V[Independent simulator verdict]
    V --> L
    L --> F[Trajectory filtering + split + render]
    F --> S[SFT small VLM]
    S --> P[Student planner via vLLM]
    P <--> H
    L --> R[Multi-turn online RL trainer]
    V --> R
    R --> P
    P --> B[Paired evaluation + local demo]
```

训练与部署阶段不改变真实环境状态转移；重放文本仅用于重建 SFT 输入及调试，不可替代 RL 中的真实工具执行。Teacher 与 Student 初期共享相同工具、prompt、观测和记忆配置；优先关闭 teacher-only 外部记忆，减少不可见信息蒸馏问题。如果教师表现太差才考虑使用上游记忆并通过上游 rewrite 流程去除/校验依赖；这类数据必须单独标记。成功判据只在 evaluator/trainer 侧可见。

## 3. Roadmap 与预算

| 阶段                | 建议周次 | GPU·h 上限 | 主要交付                                |
| ------------------- | -------- | ---------: | --------------------------------------- |
| P0 环境与 CPU smoke | W1       |          2 | 版本锁、真实环境启动、mock 流程测试     |
| P1 基线与教师       | W1–2     |          8 | 真实 episode、配对基线、吞吐和显存测量  |
| P2 轨迹采集与数据   | W2       |         10 | 自采集多模态轨迹、转换与检查、数据卡    |
| P3 SFT              | W3       |         10 | 自训 adapter/ckpt、闭环评测             |
| P4 在线 RL          | W4       |         15 | 至少一次真实 rollout→update→reload→eval |
| P5 评测与部署       | W5       |          4 | 配对指标、失败案例、离线本地 demo       |
| P6 发布             | W6       |          1 | README、报告、视频和版本发布            |
| 合计                |          |         50 | 仅首轮探索，不保证所有目标规模均可实现  |

GPU·h = 每个作业实际占用的 GPU 数 × 墙钟小时，包括等待模型加载、rollout、感知、评测及训练；并行作业分别累加。同样计入预留额度：开始下一作业之前确认 `used + reserved + planned <= 50`，不得超限。P1 测量总 GPU·h/episode 和有效成功轨迹率，据此估算后续：`预计采集 GPU·h = 目标成功轨迹数 × 每次尝试 GPU·h / 成功率`；对失败/成功耗时不等时使用分组测量。P2/P4 用实际数据量和显存决定规模，而不是照抄论文配置。如果申请扩容，单独汇报预算、收益与必要性，由用户批准。

### P0 — 环境、依赖、最小 smoke

1. 建独立 git 仓库和 Python 环境，记录 OS、driver、CUDA、GPU、Python、torch、transformers、vLLM、模型 revision、数据集版本、RPent SHA、AgenticRoboRL SHA 及补丁。记录许可证与 NOTICE。不要修改系统 Python 或其他项目环境；模型缓存可复用只读文件。
2. 先安装 AgenticRoboRL 的 CPU 最小测试依赖，执行其 README 中的 smoke：

```bash
# 在 AgenticRoboRL checkout 内运行（不是本项目未来 CLI）
python rl/local_ctl.py train --config harnesses/minimal/harness.yaml \
  --run-dir runs/rtf_minimal --weights w0 --rounds 2 --groups 6
python -m pytest -q tests
```

3. 参照 `harnesses/rpent_libero/harness.yaml` 建立 RPENT_ENV / PLANNER_ENV / TRAIN_ENV，设置 RPENT_DIR、PI05_CHECKPOINT、SAM3_CHECKPOINT；以官方 `docs/install_known_issues.md` 检查 SAM3 / robosuite 已知安装问题。上游兼容补丁与并发修复分别记录，不混用结果。
4. 启动一个真实 LIBERO-PRO 环境，验证渲染、reset、固定初始状态、执行器调用和成功判据；准备 planner 服务，验证普通文本、图像请求、工具调用和 tool response 多轮往返；检查 GPU 显存和端口释放。

验收：CPU smoke 通过（明确 mock）；真实仿真 reset/render/step 至少一次成功；提供 `docs/setup.md`、`configs/environment.lock.yaml`、日志和启动命令。禁止在只有 mock 成功的情况下宣布真实系统已完成。失败则停在环境定位，不进入数据采集。

### P1 — 教师与 baseline（先测能力再采集）

1. 部署 27B teacher：本地 2×A40 BF16 优先，记录吞吐、上下文长度、峰值显存、输入输出 token。若资源不足，在 48GB 单卡测试兼容的量化版本；在相同状态比较教师行为，量化失效则退回 BF16。A40 不具有原生 FP8 计算，不要直接认定 FP8 会更快。
2. 启动 9B base 和 upstream SFT（可选 upstream RL），在相同任务、初始状态、预算、工具和执行器配置下运行。先 1 个任务×3 个初始状态，之后 3–5 个任务×5 个初始状态（按预算逐步扩大）。评估原始学生、教师、上游 checkpoint；可对照纯 π0.5（无 planner）。不要把上游 65.1% / 71.0% 填入本项目实测表。
3. 按任务难度选择 3–5 个候选任务，含简单抓放、空间关系或多步任务；从实际 benchmark 配置确定任务 ID。固定最大 planner turns、动作步数、单次/episode timeout、推理采样设置。设定三类互斥初始状态 split；如沿用上游协议可选 train 11–44、val 45–49、test 1–10，但必须验证真实可用 ID，且 P1 选择任务只能看 train/val。最终 test 留到 P5。
4. 统计成功率、错误类别、每轮时延、真实系统总 GPU·h、成功/失败平均成本、每条有效轨迹 turns 和 token 数。教师目标：小规模 val 至少有约 50% 成功且可稳定采集，建议选有成败混合的任务作为 RL pool；若 0 成功，先修工具/模型接口，不进行盲目训练。样本少时只视为 smoke，不做显著性结论。

验收：至少 1 条真正成功的 teacher episode、1 条真实 student episode、独立 simulator verdict、可回看日志；输出 `reports/pilot.md`，含任务表、配对结果、吞吐、硬件峰值、预算预估及 P2 是否继续的判断。

### P2 — 自采集轨迹与 SFT 数据构造（主要独立贡献之一）

1. 在 planner 请求层记录实际请求及响应，不只记最终自然语言或 VLA 动作。尽量复用上游 proxy / replay_build；为 teacher API 不提供 token id 时记录原始文本/工具调用/请求并按学生模板重建。记录原始图片文件、内容哈希和相对路径，不将 base64、绝对私有路径或密钥写进 Git。
2. 每个 episode 记录 `episode_id, task_id, init_id, seed, split, model_id, model_revision, harness_sha, tool_schema_hash, prompt_version, executor_revision, start/end, success, termination_reason, infrastructure_error, turns[], resource_usage`。每 turn 记录输入 messages、image refs、tool schema、assistant output、tool args、tool response、前后观测、时间、token usage；如果是 RL 还需真实采样 token ids、logprobs、policy revision。工具返回内容保留真实值，不伪造成功标签。
3. 原始数据采用 `episodes/<episode_id>/episode.json + turns.jsonl + images/`；转换后用 `train.jsonl / val.jsonl` 和图像引用；最终训练样本采用上游训练器所需结构。schema 示例（非 RPent 原生格式）：

```json
{"episode_id":"ep-000001","task_id":"<actual-id>","init_id":11,"split":"train","success":true,"turns":[{"request_path":"turns/000.json","response_path":"turns/000_response.json","image_refs":["images/000.png"],"tool_status":"ok"}]}
```

4. 采集先 10–20 条成功轨迹，检查可用后再争取 50–100 条；100–300 是扩展目标，不是硬要求。保留所有真实失败轨迹做分析；SFT v1 用独立判据成功、可重建、工具语义合法的轨迹（包含成功前真实失败恢复）。不要把失败轨迹全部作为正确答案直接监督。可剔除无法复现的 assistant turn、教师独有记忆依赖以及成功后冗余轮次，须记录原因；不要随意截断影响后续状态的中间操作。
5. 按 episode/初始状态分组划分 train/val/test，禁止同一 episode 的 turns 跨 split，禁止测试轨迹进入训练、筛选或 prompt 优化。核对图像和工具响应关联、无缺失、无孤立工具返回；渲染学生 chat template 后，只对 student assistant 生成 token（包括所需工具调用）计算监督损失，system/user/tool/image/padding 为 ignore。抽查 5–10 条完整轨迹及实际 token mask；保留模型可见信息与 evaluator 特权信息的边界。

验收：至少 10 条有效自采集成功轨迹（若 10 GPU·h 无法完成，报告实际数量及成本，进入最小 SFT smoke 或暂停扩展）；数据转换可重复、split 无泄漏、至少一个完整 trace 可视化回放；输出 `dataset_card.md`、`reports/data_stats.json`、过滤日志、脱敏/许可检查。不得宣称合成/mock 数据为真实轨迹。

### P3 — 学生 SFT（主要独立贡献之二）

1. 优先 Qwen3.5-9B，冻结视觉编码器；先用单个样本和极小 batch 做 forward/backward，验证梯度实际流入语言模型 adapter、loss mask 正确、图片仍能被模型读取、梯度有限。LoRA 初始候选 r=16、alpha=32、lr=1e-5~5e-5、1–2 epochs、micro-batch=1、梯度累积、gradient checkpointing；这不是上游默认超参，按模块结构与显存测试选定一个配置，避免网格搜索。若使用原生 FSDP 训练器，遵循上游配置缩小规模；4B/QLoRA 仅在兼容性验证后启用。
2. 实现/复用数据加载与 `sft` 脚本，能保存/恢复 adapter、optimizer、随机状态、配置及 checkpoint revision。先 5–20 steps smoke；随后在自采集数据上做一次完整小训练。记录 loss、valid supervised tokens、显存、吞吐、GPU·h；确认权重实际变化。
3. 将自训 checkpoint 或合并权重重新部署到 vLLM；检查 multimodal + tool calling 以及同任务闭环评估；比较 base 与 own-SFT，使用相同 val 状态与预算。若性能恶化，排查 tool 格式、上下文/模板、视觉输入、数据污染或长度、过拟合；不要盲目增加 epochs。上游 SFT 作为第三方对照，不冒充 own-SFT。

验收：自己的数据产生自己的训练权重；新进程加载后真实环境完成至少一次闭环；报告 base vs own-SFT 配对结果、损失与资源。建议期望 val 有正向变化，但小样本不要求达到论文成功率；若无收益，记录负结果，P4 可从官方 SFT 进行独立 RL 工程验证，并标注两条 lineage。

### P4 — 多轮在线 RL（主要独立贡献之三）

1. 优先原生 AgenticRoboRL 路径：`rl/proxy.py → rl/build_round.py → rl/train_rl.py → local_ctl/multi_node_ctl`。其算法是组内 leave-one-out advantage + dual-clip PPO，而非 GRPO。第一版不要重新实现 PPO/GRPO。LoRA RL 如非上游支持，先验证 adapter 权重与 rollout engine 同步；若预算/实现不允许，使用原生小规模训练或官方 checkpoint 做 smoke 并如实注明。
2. 选择 val 成功率非全 0/全 1 的任务。每组相同任务、相同初始状态，采样不同 stochastic trajectories，G=2–4 或上游支持的最小值；每轮先 2–4 groups；真实闭环 smoke 8–16 episodes 后，再视吞吐扩大到 32–64、最多 1–3 小轮。采样必须符合原生 proxy 的 temperature/logprob 策略，不替换为不一致的离线采样。
3. 奖励先用 simulator binary success（1/0）；仅基础设施故障单独记录并按预定义规则排除/重试，不删除正常模型失败、超时或 invalid tool 以美化奖励。组内相同奖励时优势为零，记录 mixed-outcome group rate；若持续全 0/1，换训练难度或改 SFT，而非重复烧卡。可选工具成本惩罚仅在成功率已有收益后，不属 MVP。
4. 每一轮真实记录所有 planner call 的 prompt/output token ids、old logprobs、模型版本与对应 episode reward；复用 Gate A 或等价检查训练模板 token ids 与 rollout 一致，验证 loss 只覆盖 assistant 生成 token，不混入 observation/tool output；检查 NaN、重要性比率、梯度、有效更新样本数、KL 或策略漂移监测。禁止假造 logprobs 或从不同 checkpoint 重算当作原采样概率。组内有效样本和权重按上游实现。
5. 完成一次真实 `rollout → grouped reward → policy update → save → reload → next rollout / eval`；确认新权重实际加载并且对应 revision 变化，冻结 executor。若从 own-SFT 出发是理想闭环；若从 upstream-SFT 出发，单独展示 upstream-SFT→own-RL，不能声称完成了 own-SFT→own-RL。

验收：至少一次真实 rollout 驱动的非零有效更新，保存可复现 checkpoint、训练曲线、版本与评估结果；没有真实 RL 改善不能写成成功率提升。若只能通过 CPU mock 或无法更新，明确标记 RL 未完成，提交日志和原因。不要为求职演示伪造完整训练。

### P5 — 固定评估与低成本部署

1. 选择 val 最优 checkpoint 后锁定配置，首次使用固定 test manifests（建议 3–5 tasks × 5–10 states，按预算）。同样的 state IDs、环境/工具/执行器、图像分辨率和 step/turn limit 评估 Teacher、Base、Upstream SFT/RL（按预算）、Own SFT、Own SFT+RL；可选直接 π0.5。测试不足时公布实际 N，不填空值为 0。每组实际成功数/N、差值、配对结果；可报告 Wilson CI，配对 bootstrap 仅在样本合理时使用。不宣称小样本统计显著性。
2. 输出成功率、平均/中位 episode latency、planner turns、input/output tokens、invalid-tool rate、基础设施故障率、GPU·h 和峰值显存；分别报告成功与失败时延；区分 planner 与完整系统成本。用固定评测记录生成图表和表格，不手写数字。正常超时按失败；故障排除规则在评估前固定并报告数目。
3. 失败分析至少 3 类（视觉定位错误、动作执行失败、过度调用/错误规划等，按实际日志分类）；选 2–3 个真实演示，包括失败恢复或失败案例。用同一初始状态展示不同模型行为，不挑视频冒充总体成功率。
4. 在本地 48GB GPU 优先测试 student vLLM，必要时将感知/VLA 服务放在另一 GPU；确认 teacher 服务停止，API key 不存在，仍能通过真实仿真完成至少一例。可选量化部署要额外比较成功率和延迟，不能只报模型权重大小。可展示只需要局域网推理的系统，但不可把多卡全系统称为单卡部署。

验收：`reports/final_eval.csv`, `reports/final_report.md`, `assets/demo.mp4`（真实录屏）、至少一份完整可重放日志、部署说明、明确模型 provenance。若 GPU·h 不足，缩小配对 eval，保留诚实的 N；不得调用教师作为学生隐式 fallback。

### P6 — GitHub 发布与求职包装

1. README 顶部用一段英文简介、一张架构图和一段 30–90 秒实际演示；清楚说明基于 RPent + AgenticRoboRL，自己实现哪些模块（数据采集/清洗、LoRA 适配、训练闭环、评测与部署，以实际 commit 为准）。列出复现命令、硬件、已知限制、数据和 checkpoint 的来源。提供中文简版 README 可选。
2. 发布 `v0.1.0` 候选 release，包含小型可公开样例、训练配置、metrics、模型卡或 adapter 下载说明、README。模型/图片/数据是否能公开须核查各自许可证及 API 蒸馏条款；不得上传巨型权重、私有日志、token 或凭据。必要时只发布下载脚本和数据 schema。
3. 整理 1 页项目技术报告和面试问答，说明 multi-turn RL 与 VLA RL 区别、如何处理 token masks、教师数据与学生分布偏移、reward 来源、如何同步 rollout 权重、瓶颈与取舍。简历只引用实际指标和自有贡献，不写未实现的模块。

验收：干净新环境的最小流程可按 README 重现（至少 CPU smoke + 有 GPU 的真实命令/结果记录），代码与配置对应 release commit；用户批准后再公开 release/模型。无论文、无 SOTA 要求。

### P7 — 可选增强（必须先完成 P0–P6，另行授权预算）

仅挑一个增强项：FastWAM 作为第二执行器（与上游 pinned 版本兼容性需单独确认）、4B 与 9B 的性能/成本对比、失败恢复蒸馏，或 teacher cascade。优先选择有利于求职展示的 FastWAM 接入，但不把它作为核心交付，不混入 LSL-WAM 私有代码。不要同时开启四个方向。RoboTwin、真机、GRPO 自研、复杂前端、持续学习、分布式大规模训练和完整论文复现均不属于 v0.1。

## 4. 建议仓库结构（保持薄封装）

```text
RoboTraceForge/
├── README.md
├── ROADMAP.md
├── PROGRESS.md
├── AGENTS.md
├── LICENSE / NOTICE
├── .gitignore / .env.example
├── configs/             # model, harness, task split, budget, training
├── scripts/             # setup, smoke, collect, prepare, sft, rl, eval, demo
├── roboforge/           # 薄 adapter: recorder, schema, data, eval
├── third_party/         # pinned checkout/submodule 或 bootstrap；保留许可
├── tests/               # schema, masks, split, reward, logprob/reload
├── docs/                # setup, architecture, limitations
├── reports/             # 可公开汇总结果、图表
├── assets/              # 真实演示视频/架构图
└── runs/                # 大文件 ignore; ledger 可单独跟踪
```

不要先把所有目录与接口实现完再验证。P0 只建最小文件，随着真实需求新增。建议脚本接口如下，均为待实现的本项目接口，不是可直接执行的上游命令：

```bash
bash scripts/setup.sh
bash scripts/smoke.sh --mode cpu
bash scripts/smoke.sh --mode real
bash scripts/eval.sh --model teacher --split val
bash scripts/collect.sh --split train --target-success 20
bash scripts/prepare.sh
bash scripts/sft.sh --config configs/sft.yaml
bash scripts/rl.sh --config configs/rl.yaml
bash scripts/eval.sh --model own-rl --split test
bash scripts/demo.sh --model own-rl --task <actual-task-id>
```

## 5. 计算资源与作业规则

- 4090 48GB：优先 CPU/单卡 smoke、仿真、9B 推理、数据检查、LoRA 小训练；全系统同时占用显存需实测。
- A40 48GB：27B BF16 教师可先尝试 TP=2；需要为仿真、SAM3、π0.5 保留额外资源。SFT/RL 先 1–2 卡能否完成，再考虑 4–8 卡；初期不申请 16 卡。所有 Slurm 作业记录 job ID、实际卡数、峰值显存与耗时；禁止未经许可占用共享 GPU 或调整其他作业。
- 海光 64GB：仅在环境兼容时考虑离线数据处理或 SFT，不作为 v0.1 关键依赖；不用于仿真。
- 预算异常：连续 2 次真实 episode 因基础设施失败时先排障；教师长时间无成功或 RL 优势长期为零时停止扩展；预计突破预算时取消未开始的可选作业，保存已有 checkpoint 并汇报。不要主动购买 API 或将私有数据发送给第三方。

## 6. 实验台账与阶段汇报模板

`runs/ledger.csv` 每行：`run_id,phase,git_sha,config_hash,model_revision,task_split,seed,job_id,gpus,wall_hours,gpu_hours,api_cost,episodes,successes,infra_failures,artifact_path,status`。生成阶段报告而不是手工维护大量重复表格。

```markdown
## Pn — 状态：PASS / PARTIAL / BLOCKED
- Commit / 配置 / 复现命令：
- 已完成真实实验与证据（日志、结果路径）：
- 结果（成功数/N、失败数、资源消耗）：
- 累计 GPU·h / 已预留 / 剩余额度：
- 主要发现、限制与上游依赖：
- 下一阶段是否满足进入条件：
- 是否需要用户决策或授权：
```

## 7. Definition of Done 与简历

最低可展示：真实 teacher/student 推理、自己采集轨迹与转换、自己训练的 SFT 权重、固定小规模配对评测、可运行 demo、清楚归属。目标完整交付：从自己的 SFT checkpoint 完成真实 online RL 更新并评估，学生不依赖教师完成任务。若 RL 只有上游 checkpoint 续训，必须标注；若 RL 未完成，发布 SFT MVP，不声称三阶段全部完成。

简历模板（完成后填实测，未完成部分删除）：

**RoboTraceForge | Teacher–Student Robot-Use Agent 后训练系统**

- 基于 RPent、LIBERO-PRO 和冻结的 π0.5，构建 Qwen 27B 教师到 9B 学生的多模态闭环交互数据采集与轨迹蒸馏流程，实现 [N] 条有效真实仿真轨迹、工具调用监督与 LoRA SFT。
- 复用并适配 AgenticRoboRL 的多轮 PPO，完成 [N] 次真实在线 rollout 与 [R] 轮更新；在 [N] 个配对留出状态上将任务成功率从 [A]% 提升至 [B]%（仅在实际成立时写提升）。
- 实现本地 vLLM 部署、独立任务成功判据、轨迹回放与端到端复现，记录 planner 与完整系统的显存、时延及资源成本。

## 8. 上游参考与已知限制

- RPent: https://github.com/RLinf/RPent ; https://rpent.readthedocs.io/en/latest/
- AgenticRoboRL: https://github.com/xinxinliu-ai/AgenticRoboRL ; https://github.com/xinxinliu-ai/AgenticRoboRL/blob/main/harnesses/rpent_libero/harness.yaml
- Teacher: https://huggingface.co/Qwen/Qwen3.8-27B ; Student: https://huggingface.co/Qwen/Qwen3.5-9B
- AgenticRoboRL 上游 README（2026-12-02 检查）报告 RPent/LIBERO-PRO 的 9B base 18.1%、SFT 65.1%、RL 71.0%，teacher 74.0% 使用外部记忆；上游评测规模 800 episodes。其教师原始训练轨迹不公开，SFT/RL 权重公开；这些不是本项目结果。其原生训练路径使用 FSDP 与多轮 PPO，LoRA 和预算缩减需要实际工程验证。
- 上游文档要求旧 RPent commit 及 patches，不能假设最新 RPent、FastWAM、LoRA、量化或所有 GPU 能直接兼容。执行前以实际 checkout 与模型卡为准。
- 本规划尚未运行服务器代码，50 GPU·h 是探索预算，4–6 周为建议日程，不是可保证的训练耗时。候选名称经公开检索未发现明显同名，但不保证全球唯一，创建仓库之前再确认。