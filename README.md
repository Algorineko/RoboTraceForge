# RoboTraceForge

Forge Compact Robot Agents from Expert Trajectories.

面向具身智能算法岗的 Teacher–Student Robot-Use Agent 项目：复用 RPent / LIBERO-PRO，
采集教师轨迹，蒸馏 Qwen3.5-9B 高层 planner，再接入 AgenticRoboRL 原生多轮 PPO。
执行器、感知与模拟器冻结；目标是可复现闭环，不宣称论文创新或上游成绩。

**已在真实 LIBERO-PRO 仿真中跑通 Qwen 教师看图、调用工具、接收动作反馈和保存轨迹。** 验证主机的一次试跑在预算门控处结束，主 GPU 主机另记录了一次仿真器判定成功的尝试。[环境验收](reports/p0_real.json) · [预算中止试跑](reports/teacher_harness_pilot.json) · [成功回合记录](PROGRESS.md)

```bash
bash scripts/setup.sh
.venv/bin/python -m pytest -q
bash scripts/smoke.sh --mode cpu
.venv/bin/roboforge models  # 公开模型目录查询，不发推理请求
```

参考 SeGo-WAM 的 src / configs / scripts / tests / third_party 目录分工，独立管理环境。
详细说明见 [setup](docs/setup.md)、[路线](ROADMAP.md)、[进展](PROGRESS.md)、
[教师选型](docs/teacher.md)、[第三方归属](NOTICE)。原始日志只留本地 runs，公开台账单独跟踪。

默认不调用收费 API，不下载大权重，不启动 GPU 作业。学生部署最终应独立于教师 API。

在已配置的 Linux GPU 主机上，`roboforge episode --run-id pilot-a --gpu 1 --init-id 45` 启动一次收费教师验证。复用同一个 Run ID 可以把多次尝试放进同一实验。网关逐轮记录模型看到的输入和给出的决策，RPent 提供工具执行回执与仿真判定。可在 Dashboard 选择 Episode 和 Turn 查看观测图像、调用参数和反馈。[采集目录与结果字段](docs/setup.md#collection-records)
