# Thinking-Selector 训练流程示意图

```mermaid
flowchart TD
    A[训练集元数据 train.json<br/>+ 68点 GT] --> B[离线构造候选视图池<br/>all12: pad x prompt_style x flip]
    B --> C[固定聚合执行器评估组合<br/>median_distance_weighted_mean<br/>+ blend_smooth_jawbrow]
    C --> D[Teacher 标注生成<br/>target_select / target_rank]
    D --> E[selector 数据集 JSON<br/>state_examples]

    E --> F[SFT 训练 Qwen3-VL Selector]
    F --> G[LoRA Adapter Checkpoint]

    H[eval.json 测试图像] --> I[Selector 推理<br/>输入: 原图 + Available views文本]
    G --> I
    I --> J[输出 SELECT: k1,k2,...]
    J --> K[仅对被选视图调用真实 base landmark 模型]
    K --> L[固定聚合器融合 68 点]
    L --> M[计算 NME/耗时]

    M --> N[与单次 68 点 baseline 对比<br/>目标: NME < 3.6% 继续逼近 3.1%]
```

## I/O（训练监督）

- 输入：`original image + selector prompt(带每个view的明确语义描述)`
- 输出监督：
  - `SELECT: p025_b_f0, p030_c_f1, ...`
  - 可选 `RANK: p025_b_f0 > p030_c_f1 > ...`

## I/O（评估）

- 输入：`eval 原图`
- Selector输出：`top-k view keys`
- 执行器：`真实 base 模型` 对 top-k 逐视图预测，再聚合
- 指标：`NME`、`每图耗时`、`总耗时`

