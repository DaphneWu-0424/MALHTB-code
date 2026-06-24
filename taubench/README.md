# MALHTB τ-Bench 测评

本地 vLLM + 官方 [tau2-bench](https://github.com/sierra-research/tau2-bench)（τ²/τ³）评测套件。默认模型：`/home/test/test12/models/Qwen3-4B-Thinking-2507`。

## 环境配置

**要求**：Linux + NVIDIA GPU（单卡约 80GB 显存较稳妥）、Miniforge3 路径 `/home/test/test12/miniforge3`。

### 首次安装

```bash
cd /home/test/test12/songzijun/MALHTB/taubench

# 克隆官方仓库（若尚未克隆）
bash scripts/setup_repos.sh

# 创建 conda 环境 malhtb-taubench（含 vLLM 0.8.5、tau2 等，耗时较长）
bash setup/create_conda_env.sh
```

激活环境：

```bash
source /home/test/test12/miniforge3/etc/profile.d/conda.sh
conda activate malhtb-taubench
```

### 主要配置

默认参数在 `configs/qwen3_4b_thinking.env`，常用项：

| 变量 | 说明 | 默认 |
|------|------|------|
| `MODEL_PATH` | 模型路径 | Qwen3-4B-Thinking-2507 |
| `CUDA_VISIBLE_DEVICES` | GPU 编号 | 0 |
| `VLLM_PORT` | vLLM 端口 | 8200 |
| `MAX_MODEL_LEN` | 上下文长度 | 65536 |
| `GPU_MEMORY_UTILIZATION` | vLLM 显存占用比例 | 0.78 |
| `NUM_TRIALS` | 每任务重复次数 | 4 |
| `MAX_CONCURRENCY` | 并发任务数 | 2 |

更完整的变量见 `scripts/lib/common.sh`。

## 运行测评

### 一键 τ³ 完整测评（推荐）

覆盖四个文本域：`retail`、`airline`、`telecom`、`banking_knowledge`。

```bash
cd /home/test/test12/songzijun/MALHTB/taubench

# 指定 GPU（命令行 GPU 优先于配置文件）
CUDA_VISIBLE_DEVICES=2 ./run_tau3_full_eval.sh
```

后台运行示例（如在 g65 上）：

```bash
cd /home/test/test12/songzijun/MALHTB/taubench
rm -f logs/vllm_Qwen3-4B-Thinking-2507.pid

nohup env CUDA_VISIBLE_DEVICES=2 ./run_tau3_full_eval.sh \
  > logs/nohup_GPU2_tau3_Qwen3_4B_Thinking.log 2>&1 &
```

查看日志：

```bash
tail -f logs/nohup_GPU2_tau3_Qwen3_4B_Thinking.log
```

成功标志：日志出现 `vLLM ready at http://127.0.0.1:8200/v1`，随后有 `Status: X/456 complete`。

### 接续上次进度

使用相同的 `RUN_TAG` 并开启自动续跑（脚本默认 `AUTO_RESUME=1`）：

```bash
nohup env CUDA_VISIBLE_DEVICES=2 RUN_TAG=qwen3_4b_thinking_tau3_20260613_164005 \
  ./run_tau3_full_eval.sh \
  > logs/nohup_GPU2_tau3_Qwen3_4B_Thinking.log 2>&1 &
```

### 分阶段测评

```bash
bash scripts/run_tau1_eval.sh   # τ¹：retail + airline
bash scripts/run_tau2_eval.sh   # τ²：retail + airline + telecom
bash scripts/run_tau3_eval.sh   # τ³：上述 + banking_knowledge
```

### 仅启动 / 停止 vLLM

```bash
CUDA_VISIBLE_DEVICES=2 bash scripts/start_vllm_server.sh
bash scripts/stop_vllm_server.sh
```

## 结果位置

| 内容 | 路径 |
|------|------|
| 汇总 JSON | `results/tau3/<run_tag>/summary.json` |
| 详细轨迹 | `repos/tau2-bench/data/simulations/<run_tag>_<domain>/` |
| 运行日志 | `logs/` |

交互查看：

```bash
conda activate malhtb-taubench
tau2 view --dir repos/tau2-bench/data/simulations/
```

## 日志中可忽略的信息

运行正常时，日志里常会反复出现下列 **ERROR / WARNING**，**不影响推理与记分**，复现时无需处理：

| 日志片段 | 含义 |
|----------|------|
| `get_response_cost` + `This model isn't mapped yet` + `model=Qwen3-4B-Thinking-2507` | LiteLLM 价格表里没有本地模型，无法估算费用；**推理已成功**，仅费用显示为 `$0.0000` |
| `Failed to get git hash` + `Not a git repository` | 工作目录不是 git 仓库，tau2 无法记录 commit；**不影响评测** |
| `Give Feedback / Get Help: https://github.com/BerriAI/litellm/issues/new` | LiteLLM 在部分失败重试时的提示横幅；若随后任务能 `FINISHED SIMULATION` 可忽略 |
| `evaluator_env:calculate_reward` + `Error in golden actions`（如 `Product not found`） | 评测器用 golden 动作校验轨迹时的提示；**最终以 `Simulation Overview` 里的 Reward / Action Checks 为准** |
| 某任务 `Reward: ❌ 0.0000` | 模型未完成任务，属于**正常评测结果**，不是环境或脚本故障 |
| `nl: {'note': 'No nl_assertions to evaluate'}` | 该任务没有 NL 断言项，**不是报错** |

**说明**：τ²/τ³ 评测通过 `scripts/tau2_with_local_config.py` 启动（勿直接 `tau2 run`），以免 NL 断言等子模块仍请求官方默认模型。

### 正常运行标志

- 出现 `vLLM ready at http://127.0.0.1:8200/v1`
- 周期性出现 `Status: X/456 complete`
- 出现 `FINISHED SIMULATION` 与 `Simulation Overview`（含 ✅/❌ Reward）
- 日志中**不应**再出现：`gpt-4.1-2025-04-14 does not exist`、`Missing credentials`、`ContextWindowExceeded`

## 常见问题（需处理）

- **日志里 `gpt-4.1-2025-04-14 does not exist`**：未走包装脚本；请用 `./run_tau3_full_eval.sh` 或 `scripts/run_tau3_eval.sh`，不要直接 `tau2 run`。
- **`Missing credentials`**：检查 `OPENAI_API_KEY=EMPTY` 是否生效。
- **`ContextWindowExceeded`**：脚本已去掉 agent/user 的 `max_tokens=4096`（恢复 tau2 默认），并将 `MAX_MODEL_LEN=65536`、`GPU_MEMORY_UTILIZATION=0.78` 以容纳更长对话；若仍偶发可再略降 `GPU_MEMORY_UTILIZATION` 或提高 `MAX_MODEL_LEN`（需更多 KV cache）。
- **`JSONDecodeError`（NL 断言）**：Thinking 模型输出含思考链；`scripts/malhtb_tau2_patches.py` 会自动剥离并解析 JSON。
- **显存不足**：换空闲 GPU，或调低 `MAX_MODEL_LEN`、`GPU_MEMORY_UTILIZATION`（见 `common.sh`）。
- **端口占用**：修改 `configs/qwen3_4b_thinking.env` 中的 `VLLM_PORT`，或先 `stop_vllm_server.sh`。

## 目录结构

```
taubench/
├── run_tau3_full_eval.sh       # 一键 τ³ 入口
├── configs/                    # 模型与运行参数
├── setup/create_conda_env.sh   # 环境安装
├── scripts/                    # 各阶段评测与 vLLM 脚本
├── repos/tau-bench/            # 官方 τ¹
├── repos/tau2-bench/           # 官方 τ²/τ³
├── results/                    # 汇总结果
└── logs/                       # 日志
```
