# MALHTB ClawEval 官方测评套件

对齐官方 [claw-eval/claw-eval](https://github.com/claw-eval/claw-eval)：`claw-eval batch --sandbox --trials 3`，覆盖 `general` / `multimodal` / `multi_turn` 三个 split（Pass^3 主指标）。

## 目录结构

```
claweval/
├── run_claweval_full_eval.sh      # 一键完整测评
├── configs/
│   ├── qwen3_4b_thinking.env      # 本地 vLLM + GPU 默认
│   ├── claweval.env.example       # 官方 grader API key 模板
│   └── model_qwen3_4b_thinking_*.yaml
├── scripts/
│   ├── run_full_eval.sh           # 官方三 split 串联
│   └── ...
└── repos/claw-eval/               # 官方仓库
```

## 快速开始

```bash
cd /home/test/test12/songzijun/MALHTB/claweval

# 1) 配置官方 grader（必需）
cp configs/claweval.env.example configs/claweval.env
# 编辑 JUDGE_API_KEY / OPENROUTER_API_KEY

# 2) 单卡 Qwen3-4B-Thinking-2507 完整测评
CUDA_VISIBLE_DEVICES=0 ./run_claweval_full_eval.sh

# 后台运行
nohup env CUDA_VISIBLE_DEVICES=0 ./run_claweval_full_eval.sh \
  > logs/nohup_GPU0_claweval_Qwen3_4B_Thinking.log 2>&1 &
```

## 官方对齐说明

| 项目 | 官方默认 | MALHTB 封装 |
|------|----------|-------------|
| Agent 模型 | 外部 API | 本地 vLLM `Qwen3-4B-Thinking-2507` |
| 评测命令 | `claw-eval batch` | `scripts/run_split_eval.sh` |
| Sandbox | `--sandbox` | `CLAWEVAL_USE_SANDBOX=1`（默认） |
| 主指标 | Pass^3 (`--trials 3`) | `CLAWEVAL_TRIALS=3` |
| Grader | gemini-3-flash | `JUDGE_MODEL_ID`（需外部 API） |
| multi_turn user-agent | claude opus 4.6 | `configs/model_qwen3_4b_thinking_user_agent.yaml` |

## 环境变量

- `CUDA_VISIBLE_DEVICES`：vLLM 使用的 GPU（默认 0）
- `VLLM_PORT`：默认 8330
- `CLAWEVAL_PARALLEL`：batch 并行度（默认 4）
- `CLAWEVAL_SKIP_SANDBOX_TEST=1`：跳过官方 `scripts/test_sandbox.sh`

## 输出

结果目录：`results/qwen3_4b_thinking_claweval_<timestamp>/`，含各 split 的 `batch_results.json` / `batch_summary.json`。

## 参考

- [ClawEval 官网](https://claw-eval.github.io)
- [论文 arXiv:2604.06132](https://arxiv.org/abs/2604.06132)
