# MALHTB AppWorld 测评

本地复现 [AppWorld](https://appworld.dev/) 官方 Benchmark，默认模型为 **Qwen3-4B-Thinking-2507**。

- Agent：`simplified_react_code_agent`（官方 ReAct Code Agent）
- 测试集：默认 `test_normal`（可通过 `DATASETS` 覆盖）
- 评估：官方 `appworld evaluate`（TGC / SGC）

## 环境说明

AppWorld 与 vLLM 依赖冲突（pydantic v1 vs v2），需使用两个 conda 环境：

| 环境 | 用途 |
|------|------|
| `malhtb-appworld` | AppWorld Agent 与评估 |
| `malhtb-taubench` | vLLM 推理服务 |

本地 vLLM 不需要真实 API Key，脚本会自动设置占位值 `EMPTY`。

## 安装

```bash
cd /home/test/test12/songzijun/MALHTB/appworld

# 若尚未创建 vLLM 环境
bash ../taubench/setup/create_conda_env.sh

# 安装 AppWorld 环境并下载数据
bash scripts/setup_env.sh
```

## 运行

```bash
# 前台运行（默认 GPU 4,5,6,7 四卡 TP=4，端口 8123，仅 test_normal）
bash run_full_eval.sh

# 后台运行（推荐）
cd /home/test/test12/songzijun/MALHTB/appworld
nohup env \
  GPU=4,5,6,7 \
  VLLM_PORT=8123 \
  MAX_MODEL_LEN=65536 \
  GPU_MEMORY_UTILIZATION=0.75 \
  DATASETS=test_normal \
  bash run_full_eval.sh \
  > logs/nohup_GPU4567_appworld_test_normal.log 2>&1 &
echo $! > logs/nohup_GPU4567_appworld.pid

# 指定 GPU / 端口 / 数据集
GPU=4,5,6,7 VLLM_PORT=8123 DATASETS="test_normal" bash run_full_eval.sh
```

## 结果

- 日志：`logs/`
- 评估报告：`appworld_root/experiments/outputs/simplified_react_code_agent/alibaba/qwen3-4b-thinking-2507/`

## 常用变量

| 变量 | 默认值 |
|------|--------|
| `GPU` | `4,5,6,7` |
| `TENSOR_PARALLEL_SIZE` | `4`（自动与 GPU 数量一致） |
| `VLLM_PORT` | `8123` |
| `MODEL_PATH` | `/home/test/test12/models/Qwen3-4B-Thinking-2507` |
| `MAX_MODEL_LEN` | `65536` |
| `GPU_MEMORY_UTILIZATION` | `0.75` |
| `DATASETS` | `test_normal` |
| `VLLM_REASONING_PARSER` | `deepseek_r1` |

更多配置见 `scripts/lib/common.sh`。
