# AReno 巴什取石子强化学习实验

> 使用 [AReno](https://github.com/inclusionAI/AReno) 框架，以 **GSPO** 强化学习算法训练小模型求解巴什博弈（取石子）问题。
>
> 在 **Apple M4 + MLX 后端**上完成（未使用云 GPU），全程免费。

## 结果速览

| 指标 | 训练前 | 训练后 | 变化 |
|---|---|---|---|
| 训练 reward（首10步 → 末10步） | 0.346 | 0.624 | — |
| 训练 reward（前20步 → 后20步） | 0.422 | 0.607 | **+43.9%** |
| Held-out 测试集 reward | 0.3955 | 0.6448 | **+63.0%** |
| 答对率 solved_frac | 0.2708 | 0.3333 | +23.1% |
| 非法出招率 | 6.25% | 0% | 归零 |

训练曲线与完整对比见 [`reports/training_report_final.html`](reports/training_report_final.html)（浏览器打开）。

## 核心发现

任务书原配置 `batch-size 1` 会导致 GSPO 组内优势为 0、梯度消失——首次按原样跑满 400 步，reward 停在 0.22 无提升。改为 `batch-size 8 + lr 1e-5` 后，120 步即见显著收敛。这是本实验最关键的调参结论。

## 环境

| 项目 | 说明 |
|---|---|
| 硬件 | Apple M4，24GB 统一内存 |
| 后端 | MLX（AReno 在 macOS arm64 自动选择） |
| Python | 3.12.8（原生 arm64 venv） |
| 框架 | AReno |
| 模型 | Qwen3-0.6B + LoRA rank 16 |
| 算法 | GSPO |

与任务书原方案的差异及原因（QLoRA 在 MLX 上不支持 RL、Qwen3.5-4B 为 MoE 架构等）详见 [`实验记录.md`](实验记录.md)。

## 仓库内容

```
.
├── 实验记录.md                       # 完整实验记录：环境差异、参数调整、结果、结论
├── reports/
│   └── training_report_final.html    # 一页式结果报告（奖励曲线 + 训练前后对比）
├── eval/
│   ├── eval_base.json                # 训练前基线评估结果
│   └── eval_trained.json             # 训练后评估结果（step 120 LoRA）
├── data/
│   ├── bash-game-train.jsonl         # 128 个训练局面
│   └── bash-game-test.jsonl          # 48 个 held-out 测试局面（seed 7）
├── logs/
│   ├── train-v1-batch1-400steps.log  # 第一次：原配置，梯度消失，无提升
│   ├── train-v2-final.log            # 第二次：修正配置，120 步收敛
│   └── smoke-test.log                # 3 步冒烟测试
└── scripts/
    └── extract_results.py            # 从训练日志提取 reward 并生成 HTML 曲线报告
```

## 复现

完整可复现命令（环境搭建、数据生成、训练、评估）见 [`实验记录.md`](实验记录.md) 第三节。

核心训练命令：

```bash
PYTHONPATH=. ARENO_USAGE_STATS=0 .venv/bin/python -m areno.cli.main train \
  --ckpt Qwen/Qwen3-0.6B --model-hub modelscope \
  --algo gspo --world-size 1 --tp-size 1 \
  --dataset-path bash-game-train.jsonl \
  --dataset-loader-fn examples/agentic/bash_game/dataset_loader.py \
  --agent-fn examples/agentic/bash_game/run_agent.py \
  --reward-fn-path examples/agentic/bash_game/reward.py \
  --lora-rank 16 --lr 1e-5 --min-lr 1e-6 --lr-decay-style cosine \
  --batch-size 8 --n-samples 8 --mini-bs 1 --max-running-prompts 8 \
  --temperature 1.0 --max-new-tokens 48 --max-prompt-tokens 2048 \
  --disable-thinking \
  --max-steps 120 --save-path bash-game-ckpt --save-interval 40 \
  --metrics-log-dir bash-game-metrics-v2
```

> 注：checkpoint（约 116MB）与 TensorBoard 中间文件未纳入本仓库，仅保留文档、数据、结果与日志。
