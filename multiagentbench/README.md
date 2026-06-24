# MALHTB MultiAgentBench 测评

本地 vLLM + 官方 [MARBLE / MultiAgentBench](https://github.com/ulab-uiuc/MARBLE) 评测套件。默认模型：`/home/test/test12/models/Qwen3-4B-Thinking-2507`。

完整测评覆盖 5 个官方场景、各 100 题，共 **500** 个 task：

| 场景 | 协调协议 | 迭代次数 |
|------|----------|----------|
| research | graph | 5 |
| coding | graph | 5 |
| bargaining | tree | 3 |
| database | graph | 5 |
| minecraft | graph | 20（无 MC 服务时自动跳过） |

## 环境配置

**要求**：Linux + NVIDIA GPU（Qwen3-4B 单卡约 80GB 显存足够）、Miniforge3 路径 `/home/test/test12/miniforge3`。

本测评使用 **两个** conda 环境：

| 环境 | 用途 |
|------|------|
| `malhtb-multiagentbench` | MARBLE 引擎与测评脚本 |
| `malhtb-taubench` | vLLM 推理服务（与 τ-Bench 共用） |

### 首次安装

```bash
cd /home/test/test12/songzijun/MALHTB/multiagentbench

# 克隆官方 MARBLE 仓库
bash scripts/setup_repos.sh

# 创建测评环境（含 MARBLE 依赖与本地补丁）
bash setup/create_conda_env.sh
```

若尚未安装 vLLM 环境，需先执行：

```bash
bash /home/test/test12/songzijun/MALHTB/taubench/setup/create_conda_env.sh
```

激活测评环境（手动调试时）：

```bash
source /home/test/test12/miniforge3/etc/profile.d/conda.sh
conda activate malhtb-multiagentbench
```

### 主要配置

默认参数在 `configs/qwen3_4b_thinking.env`：

| 变量 | 说明 | 默认 |
|------|------|------|
| `MODEL_PATH` | 模型路径 | Qwen3-4B-Thinking-2507 |
| `CUDA_VISIBLE_DEVICES` | GPU 编号 | 0 |
| `VLLM_PORT` | vLLM 端口 | **8310**（避免与 mafbench/taubench 冲突） |
| `VLLM_CONDA_ENV` | vLLM 所在环境 | malhtb-taubench |
| `MAX_MODEL_LEN` | 上下文长度 | 16384 |
| `GPU_MEMORY_UTILIZATION` | vLLM 显存占用比例 | 0.92 |
| `SCENARIOS` | 要跑的场景（空格分隔） | research coding bargaining database minecraft |

更完整的变量见 `scripts/lib/common.sh`。

**端口约定**（同机多 benchmark 并行时）：taubench=8200，mafbench=8300/8320，multiagentbench=8310。

## 运行测评

### 一键完整测评（推荐）

```bash
cd /home/test/test12/songzijun/MALHTB/multiagentbench

# 指定 GPU（命令行优先于配置文件）
CUDA_VISIBLE_DEVICES=2 ./run_multiagentbench_full_eval.sh
```

后台运行示例（如在 g66 上）：

```bash
cd /home/test/test12/songzijun/MALHTB/multiagentbench

# 确保 GPU2 无残留 vLLM 进程
nvidia-smi -i 2

nohup env CUDA_VISIBLE_DEVICES=2 ./run_multiagentbench_full_eval.sh \
  > logs/nohup_GPU2_multiagentbench_Qwen3_4B_Thinking.log 2>&1 &
```

查看日志与进度：

```bash
tail -f logs/nohup_GPU2_multiagentbench_Qwen3_4B_Thinking.log

# 查看各 task 起止
grep -E '^\[.*\] (START|DONE|FAIL)' logs/nohup_GPU2_multiagentbench_Qwen3_4B_Thinking.log | tail -20
```

成功标志：日志出现 `vLLM ready at http://127.0.0.1:8310/v1`，随后按场景依次 `START research task_*.yaml`。

### 单场景测评

```bash
conda activate malhtb-multiagentbench
cd /home/test/test12/songzijun/MALHTB/multiagentbench

bash scripts/start_vllm_server.sh          # 若 vLLM 未启动
bash scripts/generate_all_configs.sh       # 若配置未生成
bash scripts/run_scenario_eval.sh research # 替换为 coding / bargaining / database / minecraft
```

## 输出位置

| 类型 | 路径 |
|------|------|
| 主日志 | `logs/nohup_GPU2_multiagentbench_Qwen3_4B_Thinking.log` |
| 场景日志 | `logs/nohup_<scenario>_Qwen3-4B-Thinking-2507_*.log` |
| vLLM 日志 | `logs/vllm_Qwen3-4B-Thinking-2507_*.log` |
| 生成配置 | `configs_generated/<scenario>/task_*.yaml` |
| 结果 | `results/<scenario>/Qwen3-4B-Thinking-2507/` |
| 汇总 | `results/summary_Qwen3-4B-Thinking-2507.txt` |

## 注意事项

- **GPU 独占**：启动前确认目标 GPU 显存空闲；残留 vLLM 孤儿进程会导致 OOM。脚本会在启动前尝试自动清理。
- **单 task 失败不终止全流程**：某题 `FAIL` 后脚本会继续下一题；只有 vLLM 启动失败等顶层错误才会中断。
- **database 场景**：需要本机 Docker 可用（脚本已去掉 `sudo docker`）。
- **minecraft 场景**：默认 `SKIP_MINECRAFT_IF_UNAVAILABLE=1`，无 MC 服务器时自动跳过。
- **运行时间**：500 题全流程耗时很长，建议 `nohup` 后台跑并定期查看日志。
