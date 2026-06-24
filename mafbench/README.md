# MALHTB — MAFBench & Official Harness Repos

本目录包含 [CoDS-GCS/MAFBench](https://github.com/CoDS-GCS/MAFBench) 评测封装，以及 **6 个官方 agent harness / benchmark** 的 vendored 仓库。

## 官方 Harness 仓库

| Harness | 目录 | 上游 |
|---------|------|------|
| Claw-Eval | `repos/claw-eval` | [claw-eval/claw-eval](https://github.com/claw-eval/claw-eval) |
| Claw-SWE-Bench | `repos/claw-swe-bench` | [opensquilla/claw-swe-bench](https://github.com/opensquilla/claw-swe-bench) |
| WildClawBench | `repos/WildClawBench` | [InternLM/WildClawBench](https://github.com/InternLM/WildClawBench) |
| HarnessAudit | `repos/everything-claude-code` | [affaan-m/everything-claude-code](https://github.com/affaan-m/everything-claude-code) |
| Harness-Bench | `repos/harness-bench` | [Qihoo360/harness-bench](https://github.com/Qihoo360/harness-bench) |
| HAL Harness | `repos/hal-harness` | [princeton-pli/hal-harness](https://github.com/princeton-pli/hal-harness) |

元数据与官方入口命令见 `configs/harnesses.yaml`。

### 克隆 / 更新 Harness 仓库

```bash
cd /home/test/test12/songzijun/MALHTB/mafbench
chmod +x scripts/setup_harness_repos.sh scripts/setup_repos.sh
bash scripts/setup_harness_repos.sh   # harness 官方实现
bash scripts/setup_repos.sh           # MAFBench benchmark
```

### 各 Harness 快速入口（在上游仓库内执行）

```bash
# Claw-Eval
cd repos/claw-eval && uv sync

# Claw-SWE-Bench
cd repos/claw-swe-bench && python3 run_infer.py --help

# WildClawBench
cd repos/WildClawBench && bash script/run.sh openclaw --category all --help

# HarnessAudit
cd repos/everything-claude-code && node scripts/harness-audit.js repo --format text

# Harness-Bench (Qihoo360)
cd repos/harness-bench && pip install -e . && clawbench --help

# HAL Harness
cd repos/hal-harness && pip install -e . && hal-eval --help
```

> 已移除旧版 LangGraph / AgentScope / AutoGen harness 适配器；MALHTB 矩阵评测通过 `harnesses/shared_adapter.py` 复用统一拓扑执行器，官方完整评测请进入对应 `repos/` 目录按上游 README 运行。

## MAFBench 评测

一键入口仅运行 **Multi-Agent Topology** 子集：

| 维度 | 上游入口 |
|------|----------|
| Coordination / topology | `multi_agent.topology.run_all_experiments` |

```bash
cd /home/test/test12/songzijun/MALHTB/mafbench
./run_mafbench_full_eval.sh
```

可选 GPU：`CUDA_VISIBLE_DEVICES=2 ./run_mafbench_full_eval.sh`

## 环境

- Conda 环境：`malhtb-mafbench`（Python 3.12.3）
- 本地模型：`/home/test/test12/models/Qwen3-4B-Thinking-2507`（vLLM 端口 8320）
- 配置：`configs/qwen3_4b_thinking.env`

## 结果

MAFBench 结果：`repos/MAFBench/results/`；会话日志：`logs/nohup_mafbench_*.log`。
