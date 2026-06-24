# MALHTB DataSciBench 官方测评套件

对齐官方 [THUDM/DataSciBench](https://github.com/THUDM/DataSciBench)（ACL 2026 Findings，TFC 评测框架）。

## 官方评测流程

1. **生成**：`python -m experiments.run_examples`（MetaGPT SciDataInterpreter agent）
2. **评测**：`python -m experiments.evaluate --task_id all --model_id <model_id>`
3. **GT 数据**：从 [HuggingFace zd21/DataSciBench](https://huggingface.co/datasets/zd21/DataSciBench) 下载

## 快速开始（双卡 Qwen3-4B-Thinking-2507，GPU 2+3 TP=2）

```bash
cd /home/test/test12/songzijun/MALHTB/datascibench

# 前台
./run_all_nohup.sh 2,3

# 后台 nohup（覆盖固定日志）
nohup bash run_all_nohup.sh 2,3 > logs/nohup_GPU23_datascibench.log 2>&1 &
```

评测明细日志固定写入 `logs/nohup_datascibench_Qwen3-4B-Thinking-2507.log`（每次运行覆盖）。

启动前请确认 GPU 2、3 显存空闲（各卡约需 ≥16 GiB 可用）；vLLM 端口 **8342**。

## 官方对齐说明

| 项目 | 官方命令 | MALHTB 封装 |
|------|----------|-------------|
| Agent 配置 | `~/.metagpt/config2.yaml` | `scripts/apply_model_config.py` |
| 生成 | `experiments.run_examples` | `scripts/run_generation.sh` |
| 评测 | `experiments.evaluate` | `scripts/run_official_eval.sh` |
| BCB 子集 | `experiments.evaluate_tmc` | 自动检测 `data/bcb*` 后运行 |
| 模型路由 | OpenAI API | 本地 vLLM `:8342/v1`（GPU2+3，TP=2） |

## 环境变量

- `VLLM_PORT`：默认 8342（GPU2 主卡时 8340+2）
- `DATASCIBENCH_MAX_RUNS`：每任务重复次数（默认 3，对齐官方）
- `DATASCIBENCH_MODEL_ID`：评测用的 model_id（默认 `Qwen3-4B-Thinking-2507`）

## 输出

- 生成日志：`logs/generation_*.log`
- 评测结果：`repos/DataSciBench/evaluation_results/<model_id>_results.csv`
- 汇总：`results/<run_tag>/summary.json`

## 参考

- [DataSciBench 官网](https://datascibench.github.io)
- [论文 arXiv:2502.13897](https://arxiv.org/abs/2502.13897)
