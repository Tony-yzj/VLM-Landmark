# 结果表

> 2026-06-11 更新：CariFace 结果包含两条互补路线。official train->test 的 residual / stable-Qwen OOF blend 在 K100/K200 达到 `7.424 / 7.101`；direct aug_r32 LoRA 提供 labels-only scaling，K400 + p025 flip2 official full 达到 `6.819`。在 K400 direct LoRA + p025 flip2 上叠加既有 residual calibrator 后，official full shared coverage 达到 `6.590`（alpha 0.25）/ `6.522`（alpha 0.50）。K100/K200 direct-LoRA 目前完成 fixed test40 pilot，official full-test cache 尚未补齐。

前期比较中 base 选择有误：旧 `model_output_qwen3_68` 与新 aug_r32 不是同一个训练 / 评估 split，新模型虽然在当前 300W 689 口径下能通过后处理降到 `3.300`，但原始不聚合结果为 `3.834`，高于旧 base 的 `3.688`。主要问题在于新训练后 iBUG 困难样本没有被充分学到，Challenging split 仍为 `5.104`，明显弱于 SOTA 表中的 `4.x` 区间；这属于前期 base 选择和结果解读中的错误疏忽。

## 表 1. 新旧 base 与结果

| 记录 | split / 口径 | n / valid | 原始不聚合 Mean NME | 原始不聚合 Median NME | 聚合 / 路由后 Mean NME | 聚合 / 路由后 Median NME | 变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| 旧 base | 旧 realperson eval | 1008 / 1006 | 3.688 | 3.431 | 3.177 | 3.009 | - |
| 新 aug_r32 / 当前 latest | 当前 300W 689 eval | 689 / 688 | 3.834 | 3.446 | 3.300 | 2.964 | +0.146 vs 旧 base 原始 |

## 表 2. 最新方法

![最新方法流程](../cariface_helpnet_style_report_20260529/image.png)

| 模块 | 训练方法 / 数据来源 | 流程变动 |
|---|---|---|
| Landmark base | Qwen3-VL coordinate LoRA；300W train split + aug_r32 增强 | 从旧 base 切到 aug_r32 checkpoint；该选择带来 iBUG/Challenging 学习不足的问题 |
| VLM diagnosis | GPT 标注支持的 jaw/brow visual diagnosis SFT；3732 samples；200 steps；不训练视觉塔 | VLM 不直接输出坐标，只输出 pose / crop / boundary / symmetry / hard regions |
| 执行器 | 无训练，规则执行 | 根据 VLM 诊断选择 view / 聚合策略；避免让 VLM 直接选最终 landmark |
| 后处理 | 300W train split 形状先验 + synthetic Gaussian noise denoiser | 在聚合后加 jaw/brow prior 和 safe denoiser；跨域表中 CariFace 改用 strict flipmedian2 |

| 数据集 / Split | 最好方法 | n | r91 + base aug_r32 Mean NME | 训练后 v9 / latest Mean NME | Delta | latest Median NME |
|---|---|---:|---:|---:|---:|---:|
| 300W Full | current latest | 689 | 3.351 | 3.300 | -0.051 | 2.964 |
| 300W Common | current latest | 554 | 2.896 | 2.860 | -0.036 | 2.744 |
| 300W iBUG | current latest | 135 | 5.214 | 5.104 | -0.111 | 4.830 |
| ArtFace | safe flip2_median | 160 | 4.373 | 4.363 | -0.011 | 3.926 |
| CariFace | strict flipmedian2 | 785 | 8.227 | 8.227 | 0.000 | 7.292 |

全量变化上，r91 未训练结果是存在的：旧 `model_output_qwen3_68` + base Qwen3-VL selector 的 full1008 结果为 `3.177`，median 为 `3.009`，但它属于旧 split / 旧 base，不能直接和当前 300W 689 口径混比。当前 300W split 下，旧 base 的 r91 未训练结果为 Common `3.174`、iBUG `6.246`；`aug_r32 checkpoint-39000` 口径下目前只找到 r91 未训练的 iBUG135 全量结果 `6.047`，没有找到对应 Common554 全量，因此这里不再拼一个正式 Full。训练后的 v9 selector standalone 在 Common 为 `3.378`、iBUG 为 `6.258`、ArtFace 为 `4.472`，说明直接让 selector 接管 view / 聚合没有形成最终收益。当前最终流程改为让 VLM 只输出 visual diagnosis，由 deterministic executor、jaw/brow prior 和 safe denoiser 接管聚合与修正；在同一最终口径下，300W Full 从 `3.351` 降到 `3.300`，Common 从 `2.896` 降到 `2.860`，iBUG 从 `5.214` 降到 `5.104`；ArtFace 从 `4.373` 降到 `4.363`，跨域没有退步。

## 表 3. 300W SOTA 对比

| 类型 | 方法 | Full NME | Common NME | Challenging NME |
|---|---|---:|---:|---:|
| **Heatmap Regression** |  |  |  |  |
|  | LAB | 3.49 | 2.98 | 5.19 |
|  | DeCaFA | 3.39 | 2.93 | 5.26 |
|  | AWing | 3.07 | 2.72 | 4.52 |
|  | LUVLi | 3.23 | 2.76 | 5.16 |
|  | SDL | 3.04 | 2.62 | 4.77 |
|  | HIH | 3.09 | 2.65 | 4.89 |
|  | ADNet | 2.93 | 2.53 | 4.58 |
|  | FRA | 2.91 | 2.60 | 4.46 |
|  | STAR | 2.87 | 2.52 | 4.32 |
| **Coordinate Regression** |  |  |  |  |
|  | Wing | 3.38 | 2.93 | 5.23 |
|  | SDFL | 3.28 | 2.88 | 4.93 |
|  | RePFormer | 3.01 | - | - |
|  | DTLD | 2.96 | 2.59 | 4.50 |
|  | GlomFace | 3.13 | 2.72 | 4.79 |
|  | SLPT | 3.17 | 2.75 | 4.90 |
|  | DSLPT | 2.98 | 2.57 | 4.69 |
|  | HeLPNet | 2.93 | 2.54 | 4.54 |
|  | 当前 latest | 3.300 | 2.860 | 5.104 |

## 表 4. ArtFace / CariFace 跨域资源分层对比

旧表中 `4.64 / 5.54` 这一行不应标为 HeLPNet。该结果来自 diffusion synthetic 方法：它使用少量 ArtFace / CariFace 标注，并生成大规模 synthetic landmark-image pairs 训练 detector。真正的 HeLPNet 是 2025 年通用 face-alignment 架构，主要报告 WFLW / 300W / COFW，不是 ArtFace / CariFace 跨域适配方法。

CariFace 的评估口径统一为 official test split。`dataset/CariFace_dataset/train_list.txt` 有 7000 张训练图，`test_list.txt` 有 800 张测试图；当前 zero-shot 和 official few-shot 结果都按这个 train/test 协议解释。ArtFace 和 CariFace 没有参与 zero-shot 模型训练。

| 方法 | 资源层级 | 目标域标注 | 目标域未标注 | Synthetic / extra data | ArtFace NME | CariFace NME | 结论 |
|---|---|---:|---:|---|---:|---:|---|
| STAR | source-only | 0 | 0 | 无目标域合成 | 6.20 | 7.16 | 强 source-only baseline |
| FoA | style augmentation | 0 landmark labels | 0 target face labels | 约 84k WikiArt / non-portrait style images | 4.69 | 8.26 | ArtFace 较强，但不能解决 CariFace 夸张形变 |
| ArtFacePoints | artwork supervised | ArtFace train labels | 0 | 局部 region refinement | 6.50 | 12.04 | 面向 artwork，不适合极端 caricature |
| CFW / DA | target-unlabeled adaptation | 0 | 3372 CariFace | 3148 labeled 300W + conditional face warping / pseudo labels | - | 7.70 | 使用大量未标注 CariFace，不是 pure zero-shot |
| Diffusion synthetic | few-shot + synthetic | 112 ArtFace + 100 CariFace inside small multi-domain set | - | FFHQ first stage + 984 small multi-domain + 10k generated samples | 4.64 | 5.54 | 当前最强 few-shot+synthesis 对手 |
| CariFace supervised | full supervision | 6240 CariFace train | 0 | 无 | - | 4.54 | full-supervised 上界 |
| Ours zero-shot | pure zero-shot | 0 | 0 | 300W shape prior + synthetic noise denoiser；无 ArtFace/CariFace 训练样本 | 4.363 | 8.227 | ArtFace 是强结果；CariFace 是失败诊断 |
| Ours K100 stable/Qwen OOF | labels-only few-shot | 100 CariFace train | 0 | 无图像生成；Qwen3-VL 只提供 coarse features | - | 7.424 | official few-shot labels-only result |
| Ours K200 stable/Qwen OOF | labels-only few-shot | 200 CariFace train | 0 | 无图像生成；Qwen3-VL 只提供 coarse features | - | 7.101 | official few-shot labels-only result |
| Ours K400 stable/Qwen OOF | labels-only scaling | 约 400 CariFace train | 0 | 无图像生成；source model 固定 | - | 7.025 | supplementary scaling |
| Ours K400 direct aug_r32 LoRA + executor | labels-only scaling | 约 400 CariFace train | 0 | 无图像生成；继续训练 aug_r32 coordinate LoRA；p025 flip2 executor | - | 6.819 | 当前最强 labels-only scaling 点 |
| Ours K400 direct aug_r32 LoRA + executor + residual calibrator | labels-only scaling | 约 400 CariFace train | 0 | 无图像生成；coordinate LoRA + p025 flip2 executor + 既有 train-CV residual calibrator fixed blend | - | 6.590 / 6.522 | fixed alpha 0.25 / 0.50；shared coverage n=784 |

ArtFace zero-shot 达到 `4.363`，低于 diffusion synthetic 表中的 `4.64`。CariFace zero-shot 为 `8.227`，主要暴露 jaw / mouth / brow 形状域偏差；少量 official train labels 能显著降低 CariFace 误差，K100/K200 stable-Qwen OOF blend 达到 `7.424 / 7.101`。K400 direct aug_r32 LoRA + p025 flip2 达到 `6.819`，叠加既有 train-CV residual calibrator 后达到 `6.590 / 6.522`。该结果与 STAR、CFW、diffusion synthetic 的资源使用不同：STAR 为 source-only，CFW 使用 target unlabeled CariFace，diffusion synthetic 使用生成样本。

区域指标也支持这个解释。K=100/200 的最大收益不在 eyes，而在 jaw / mouth / brow 这些 caricature 形变最重的区域：

| Split | Region | Raw mean | Adapted mean | Delta | Raw FR10 | Adapted FR10 |
|---|---|---:|---:|---:|---:|---:|
| K=100 | jaw | 12.931 | 11.004 | -1.927 | 56.65 | 44.06 |
| K=100 | brow | 8.143 | 7.032 | -1.111 | 25.32 | 13.88 |
| K=100 | nose | 6.275 | 5.047 | -1.228 | 9.59 | 6.01 |
| K=100 | eyes | 3.857 | 3.550 | -0.308 | 1.57 | 1.14 |
| K=100 | mouth | 8.208 | 6.985 | -1.224 | 23.46 | 15.02 |
| K=200 | jaw | 13.098 | 10.551 | -2.547 | 56.59 | 40.90 |
| K=200 | brow | 8.195 | 6.982 | -1.214 | 24.87 | 14.02 |
| K=200 | nose | 6.249 | 5.086 | -1.164 | 9.02 | 6.51 |
| K=200 | eyes | 3.823 | 3.463 | -0.360 | 1.34 | 1.34 |
| K=200 | mouth | 8.227 | 6.917 | -1.310 | 22.70 | 14.52 |

后续 direct aug_r32 LoRA 的定性结果更直接展示了这种 few-shot scaling。下图按列展示 `Raw / K100 / K200 / K400 / K1000`，green 为 GT，red 为当前预测；Raw 来自 source aug_r32 的 fixed test40 直接评估，K100-K1000 使用对应 checkpoint 的 p025 flip2 median cache。随着 CariFace train labels 增加，jaw contour、mouth shape 和 brow alignment 在部分样本上逐步贴近目标形状。

![CariFace direct LoRA raw-to-K scaling cases](cariface_direct_lora_raw_k_scaling.png)

仍然困难的样本集中在极端 exaggeration、强遮挡或局部语义不稳定处；即使增加到 K1000，模型仍可能在 jaw extent、脸部长宽比例和局部五官语义上停在错误形状附近。

![CariFace direct LoRA limited cases](cariface_direct_lora_qualitative_limited.png)

## 近期 direct aug_r32 LoRA 修正实验

当前有效配置从 `model/model_output_qwen3_aug_r32/output/checkpoint-39000` 初始化，使用 target-only gentle augmentation、LR `1e-6`，并用固定小集快速筛选 checkpoint。这个配置下，direct aug_r32 LoRA 出现了稳定的 labels-only scaling 信号。

固定 test40 只用于快速筛选，不是 official full-test benchmark：

| 方法 | CariFace train labels | Rehearsal | Checkpoint | Eval subset | Executor | n | Mean | Median | Jaw mean | Mouth mean | 说明 |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| aug_r32 raw | 0 | 0 | source | test40 fixed | single view | 40 | 9.547 | 7.666 | - | - | 未做 CariFace adaptation |
| direct aug_r32 LoRA | 100 | 0 | checkpoint-500 | test40 fixed | single view | 40 | 8.447 | 7.251 | 14.382 | 7.743 | K100 corrected pilot |
| direct aug_r32 LoRA | 200 | 0 | checkpoint-1000 | test40 fixed | single view | 40 | 7.953 | 6.759 | 13.198 | 7.409 | K200 corrected pilot |
| direct aug_r32 LoRA | 400 | 0 | checkpoint-1000 | test40 fixed | single view | 40 | 7.857 | 6.591 | 13.117 | 7.346 | K400 corrected pilot |
| direct aug_r32 LoRA | 100 | 0 | checkpoint-500 | test40 fixed | p025 flip2 median | 40 | 7.674 | 6.535 | - | - | executor 继续带来收益 |
| direct aug_r32 LoRA | 200 | 0 | checkpoint-1000 | test40 fixed | p025 flip2 median | 40 | 7.232 | 6.308 | - | - | executor 继续带来收益 |
| direct aug_r32 LoRA | 400 | 0 | checkpoint-1000 | test40 fixed | p025 flip2 median | 40 | 7.306 | 6.103 | - | - | executor 继续带来收益 |
| direct aug_r32 LoRA | 1000 | 0 | checkpoint-2000 | test40 fixed | p025 flip2 median | 40 | 6.781 | 5.796 | - | - | high-label scaling diagnostic |

![Direct aug_r32 LoRA K-scaling curve](direct_lora_k_curve.png)

K100 的 checkpoint 选择使用 balanced12 快速评估：

| K | Checkpoint | Eval subset | n | Mean | Median | Jaw mean | 决策 |
|---:|---|---|---:|---:|---:|---:|---|
| 100 | checkpoint-500 | balanced12 | 12 | 9.626 | 7.808 | 16.500 | 按 mean 选择 |
| 100 | checkpoint-1000 | balanced12 | 12 | 9.962 | 7.528 | 17.689 | mean 和 jaw tail 更差 |

目前完成 official full-test 的 direct-LoRA 只有 K400：

| 方法 | CariFace train labels | Checkpoint | Official eval | Coverage | Mean | Median | P90 | P95 | FR10 | 说明 |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| direct aug_r32 LoRA + p025 flip2 | 约 400 | checkpoint-1000 | official test_list | strict two-view n=785/800 | 6.819 | 5.879 | 9.978 | 11.842 | 9.94 | 当前最强 labels-only scaling 点 |

在 direct LoRA + p025 flip2 后继续叠加既有 residual calibrator，可以进一步降低 K400 official full 误差。这里 residual calibrator 沿用此前 official train-only CV 选择出的 stablegrid / stable-Qwen 模块；本表只做固定 alpha blend，不重新用 test GT 选择 residual 内部配置。

| Direct base | Residual calibrator | Region | Alpha | Official eval | Coverage | Base mean | Blend mean | Delta | Median | P95 | FR10 | Improved / Worsened |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K400 direct LoRA + p025 flip2 | stablegrid K400 | full | 0.25 | official test_list | 784 | 6.812 | 6.590 | -0.223 | 5.751 | 11.582 | 9.18 | 619 / 165 |
| K400 direct LoRA + p025 flip2 | stable-Qwen K400 | full | 0.25 | official test_list | 784 | 6.812 | 6.591 | -0.221 | 5.751 | 11.549 | 9.18 | 621 / 163 |
| K400 direct LoRA + p025 flip2 | stable-Qwen K400 | full | 0.50 | official test_list | 784 | 6.812 | 6.522 | -0.290 | 5.786 | 11.610 | 9.57 | 532 / 252 |
| K400 direct LoRA + p025 flip2 | stablegrid K400 | full | 0.50 | official test_list | 784 | 6.812 | 6.524 | -0.288 | 5.788 | 11.661 | 9.44 | 528 / 256 |

fixed test40 上，p025 flip2 对 K100/K200 也有明显帮助：K100 从 `8.447` 降到 `7.674`，K200 从 `7.953` 降到 `7.232`。叠加 fixed residual calibrator 后，K100/K200/K400/K1000 的 test40 mean 分别进一步降到 `7.349 / 7.011 / 7.034 / 6.649`（alpha<=0.25 conservative setting）。K100/K200 direct-LoRA 的 official full p025 flip2 cache 尚未补齐；当前 official full direct-LoRA 结果只有 K400。后续扩展主要包括 K100/K200 official full cache、image/shape paired expansion，以及 jaw/mouth/brow local refinement。

| 方法 | 简介 | 来源 |
|---|---|---|
| STAR | Self-adapTive Ambiguity Reduction loss；用预测 heatmap 分布的各向异性度量标注语义歧义，降低 landmark 边界点不稳定 | [STAR](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_STAR_Loss_Reducing_Semantic_Ambiguity_in_Facial_Landmark_Detection_CVPR_2023_paper.html) |
| FoA | The Face of Art；把自然人脸做艺术化增强，并加 feature-based landmark correction，用于艺术肖像 landmark 检测 | [FoA](https://faculty.runi.ac.il/arik/site/foa/The_Face_of_Art.pdf) |
| ArtFacePoints | artwork-domain landmark 方法；先全局粗定位，再用眼 / 鼻 / 嘴等局部 region networks 做精修 | [ArtFacePoints](https://arxiv.org/abs/2210.09204) |
| CFW / DA | 使用 3148 labeled 300W + 3372 unlabeled CariFace，通过 conditional face warping 产生 pseudo landmarks | [CFW CVPR2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_Generalizable_Face_Landmarking_Guided_by_Conditional_Face_Warping_CVPR_2024_paper.pdf) |
| Diffusion synthetic | 使用少量 ArtFace / CariFace 标注和 diffusion 生成的 10k synthetic landmark-image pairs 训练 detector | [Diffusion synthetic](https://arxiv.org/pdf/2401.13191) |
| HeLPNet | heatmap-guided local patch + landmark query coordinate regression；主要报告 WFLW / 300W / COFW，不作为本表 ArtFace / CariFace 结果来源 | [HeLPNet](https://www.sciencedirect.com/science/article/pii/S0925231225015322) |
| 当前 latest NME-best | 300W 训练出的 coordinate base + GPT 标注 diagnosis adapter + 规则执行 / flipmedian；未见 ArtFace / CariFace 训练样本 | 本报告 |
