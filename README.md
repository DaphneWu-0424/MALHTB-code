# MALHTB Harness Evaluation

在多个 benchmark 上对比 **6 个官方 harness**（vendored 于 `mafbench/repos/`）的可用性、trace 质量与 multi-agent 指标。

默认 smoke 矩阵：`4 benchmarks × 6 harnesses × 2 topologies × 2 tasks`

## 官方 Harness

| Harness | 上游仓库 |
|---------|----------|
| claw-eval | [claw-eval/claw-eval](https://github.com/claw-eval/claw-eval) |
| claw-swe-bench | [opensquilla/claw-swe-bench](https://github.com/opensquilla/claw-swe-bench) |
| wildclawbench | [InternLM/WildClawBench](https://github.com/InternLM/WildClawBench) |
| harness-audit | [affaan-m/everything-claude-code](https://github.com/affaan-m/everything-claude-code) |
| harness-bench | [Qihoo360/harness-bench](https://github.com/Qihoo360/harness-bench) |
| hal-harness | [princeton-pli/hal-harness](https://github.com/princeton-pli/hal-harness) |

克隆仓库：`bash mafbench/scripts/setup_harness_repos.sh`

## 环境准备

**依赖**

- Conda 环境 `malhtb-mafbench`
- AppWorld 评测另需 `malhtb-appworld`
- 模型：`/home/test/test12/models/Qwen3-4B-Thinking-2507`
- GPU：Plan B 并行需多卡空闲（各 harness 独立 vLLM）

**安装**

```bash
bash setup/create_harness_conda_env.sh
conda activate malhtb-appworld   # 可选，跑 appworld 时需要
```

**配置文件**

- `configs/harness_eval_smoke.yaml` — 测评矩阵
- `configs/harness_resources.yaml` — GPU / vLLM 端口映射
- `mafbench/configs/harnesses.yaml` — 官方仓库元数据

## 运行实验

```bash
cd /home/test/test12/songzijun/MALHTB

bash scripts/harness/stop_vllm_servers.sh --all   # 可选

TS=$(date +%Y%m%d_%H%M%S)
mkdir -p logs/harness_eval
nohup bash scripts/run_harness_eval_parallel.sh \
  > logs/harness_eval/nohup_coordinator_${TS}.log 2>&1 &
tail -f logs/harness_eval/nohup_coordinator_${TS}.log
```

**常用调试**

```bash
python scripts/run_harness_eval.py --dry-run
python scripts/run_harness_eval.py --benchmarks appworld --harnesses claw-eval \
  --topologies single_agent --max_tasks_per_benchmark 1 --sequential --skip-vllm
```

**输出目录**：`results/harness_eval/`

## 说明

- 已移除 LangGraph / AgentScope / AutoGen 适配器。
- MALHTB 矩阵评测通过 `harnesses/shared_adapter.py` 执行统一拓扑；各 harness 的完整官方评测请在 `mafbench/repos/<name>/` 按上游 README 运行。
