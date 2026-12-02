# RoboTraceForge

Forge Compact Robot Agents from Expert Trajectories.

面向具身智能算法岗的 Teacher–Student Robot-Use Agent 项目：复用 RPent / LIBERO-PRO，
采集教师轨迹，蒸馏 Qwen3.5-9B 高层 planner，再接入 AgenticRoboRL 原生多轮 PPO。
执行器、感知与模拟器冻结；目标是可复现闭环，不宣称论文创新或上游成绩。

**已在真实 LIBERO-PRO 仿真中跑通 Qwen 教师看图、调用工具、接收动作反馈和保存轨迹。** 单场景试跑在预算门控处结束，未获得成功示范。[环境验收](reports/p0_real.json) · [试跑数据](reports/teacher_harness_pilot.json)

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

单回合真实验证使用 `roboforge episode --gpu 1 --init-id 45`。该入口在配置好的 Linux GPU 主机上运行，调用收费教师并保存模型交互和仿真判定。环境验收与用量设置见 [setup](docs/setup.md)。
