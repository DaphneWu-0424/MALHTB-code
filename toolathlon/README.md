# MALHTB Toolathlon 官方测评套件

对齐官方 [hkust-nlp/Toolathlon](https://github.com/hkust-nlp/Toolathlon)（ICLR 2026 Tool Decathlon，108 可验证任务）。

## 两种官方评测路径

| 模式 | 环境变量 | 官方入口 | 说明 |
|------|----------|----------|------|
| **public**（默认） | `TOOLATHLON_EVAL_MODE=public` | `eval_client.py run --mode private` | 官方公共评测服务 + 本地 vLLM |
| **local** | `TOOLATHLON_EVAL_MODE=local` | `scripts/run_parallel.sh` | 本机 Docker + MCP 全量环境 |

## 快速开始（单卡 Qwen3-4B-Thinking-2507）

```bash
cd /home/test/test12/songzijun/MALHTB/toolathlon

# 官方公共评测服务（推荐，无需本地 MCP/Docker 账号配置）
CUDA_VISIBLE_DEVICES=0 ./run_toolathlon_full_eval.sh

# 本机全量官方评测（需 Docker + global_preparation 配置）
TOOLATHLON_EVAL_MODE=local CUDA_VISIBLE_DEVICES=0 ./run_toolathlon_full_eval.sh

# 后台
nohup env CUDA_VISIBLE_DEVICES=0 ./run_toolathlon_full_eval.sh \
  > logs/nohup_GPU0_toolathlon_Qwen3_4B_Thinking.log 2>&1 &
```

## 官方对齐说明

- Agent 通过 `TOOLATHLON_OPENAI_BASE_URL` 路由到本地 vLLM（OpenAI 兼容）
- 默认 `unified` provider，与官方 `scripts/run_parallel.sh` 一致
- 公共服务模式对齐 `EVAL_SERVICE_README.md` 的 **Private Mode**
- 评测脚本输出 `eval_stats.json`（官方汇总格式）

## 环境变量

- `VLLM_PORT`：默认 8335
- `TOOLATHLON_WORKERS`：并行 worker 数（默认 4）
- `TOOLATHLON_SERVER_HOST`：官方公共评测服务地址（默认 47.253.6.47）

## 输出

`results/qwen3_4b_thinking_toolathlon_<timestamp>/`

## 参考

- [Toolathlon 官网](https://toolathlon.xyz)
- [EVAL_SERVICE_README.md](https://github.com/hkust-nlp/Toolathlon/blob/main/EVAL_SERVICE_README.md)
