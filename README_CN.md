# msloc — 风险感知 DA-OGF 城市道路鲁棒定位研究项目

[English](README.md) | 中文

研究型独立项目，附技术报告和可复现实验代码：
**面向城市道路退化场景的 LiDAR-OXTS/IMU 风险感知融合定位**

> 建议先看：[PROJECT_REVIEW_GUIDE.md](PROJECT_REVIEW_GUIDE.md)。该文件按“技术报告、代码、实验结果、复现入口”的顺序整理了审查路径。
>
> 公开仓库保留源代码、测试、配置、技术报告材料与紧凑的实验结果；KITTI 原始数据、Hilti bag、模型缓存和本地环境不随仓库分发。数据目录与下载要求见 [DATA_LAYOUT.md](DATA_LAYOUT.md) 和 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

本仓库记录一个独立研究项目。其结果是可复现实验发现，不是同行评审论文或可直接部署的生产级 SLAM 系统。

本项目研究一个实际部署问题：城市道路定位中，OXTS/GNSS-IMU 导航先验、
KISS-ICP LiDAR 几何前端和学习型融合模型都会在特定场景下失效。核心方法为
**KISS-DAOGF**（KISS-ICP + Degradation-Aware OOD-Guarded Fusion）：分布内正常帧使用学习融合；
已知、可观测的 GPS/OXTS 速度中断交给退化增强 MLP；LiDAR 几何退化时降低几何
分支权重；持续角速度零偏由滚动旋转创新触发 gyro-bias guard 和轻量 gyro-bias state；
融合权重拆分为旋转/平移两部分；未知分布外帧由 Mahalanobis OOD 检测触发可解释回退，
并在 KISS-ICP 质量可靠时回退到几何分支。

当前最合适的论文定位是：**强 KISS-ICP 前端之上的轻量风险保护层**。短段平均结果有提升，
但收益主要来自场景迁移压力记录和可控退化条件；在 KISS-ICP 已经很强的部分干净短段上，
DA-OGF 并不总是优于单独几何前端。因此项目不应被包装成完整 LIO/SLAM 或全场景 SOTA 替代方案。

## 项目亮点

- **主方法明确**：DA-OGF 将“已知导航退化”和“未知 OOD”分开处理，避免朴素
  Robust+OOD 把速度中断误回退到解析规则；新增风险路由可说明何时用 MLP、
  何时回退解析/EKF/几何分支。
- **场景叙事明确**：KITTI 记录按长距离城市环线、城市转弯/交叉口、场景迁移
  压力记录和低速城市短路段解释，而不是只堆序列编号。
- **退化主题更完整**：支持 OXTS 速度噪声、角速度零偏、速度中断，以及 LiDAR
  随机点丢失、径向噪声、平面化和走廊式横向压缩等人为退化。
- **实验链条完整**：主线统一使用 KISS-ICP 作为点云前端，比较 KISS-ICP LiDAR、
  Analytical、SE(3)-EKF、Clean/Robust MLP、OOD-Guarded MLP 和 KISS-DAOGF。
- **边界分析充分**：不仅报告有效结果，也明确指出 full protocol 长时一致性、
  部分短段不优于 KISS-ICP、轻量 gyro-bias state 的状态建模边界、Hilti 非道路场景回退策略不足
  和当前 KISS-derived 质量字段仍不能替代 KISS-ICP 内部协方差/退化日志。
- **可复现入口清晰**：主要实验脚本、输出 JSON、LaTeX 表格和技术报告 PDF 均保留。

## 核心结论

| 问题 | 结论 | 证据 |
|------|------|------|
| KISS-DAOGF 是否有效 | 短段四段平均 ATE 为 0.49m，优于 KISS-ICP LiDAR 的 0.64m；但收益主要来自场景迁移压力记录 | `outputs/kiss_daogf_results_short.json` |
| 场景迁移压力如何处理 | 场景迁移压力记录中 KISS-DAOGF 将 KISS-ICP LiDAR 的 1.72m 降至 0.45m | `outputs/tables/short/table_kiss_daogf_main.tex` |
| 学习型融合何时使用 | Clean/Robust MLP 在部分条件下有效，但 OOD、gyro bias 和固定回退会失效，需要风险路由选择分支 | `outputs/kiss_daogf_results_short.json` |
| 退化场景是否稳定 | 速度噪声、GPS/OXTS dropout 和中强 gyro bias 下 KISS-DAOGF 保持稳定 | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| 风险保护是否有效 | 退化网格下 KISS-DAOGF 最坏 ATE 为 1.72m、失效率 0.0%；Robust MLP 最坏 ATE 为 17.44m、失效率 18.8% | `outputs/risk_protection_summary_short.json` |
| 路由质量如何量化 | 路由标签 F1/混淆矩阵用于诊断分支选择；dropout F1 为 100.0%，gyro bias F1 为 64.5%，不等同于完整通用退化检测器 | `outputs/tables/short/table_kiss_daogf_detection_f1.tex` |
| 失败边界在哪里 | full protocol 平均 2.82m，仍略高于 KISS-ICP 的 2.76m，长时一致性仍需状态建模 | `outputs/kiss_daogf_results_full.json` |
| 外部分布表现如何 | Hilti 非道路场景被 100% 判为 OOD；几何质量好时应回退到 LiDAR 几何分支 | `outputs/hilti_external_results_short.json` |
| 道路记录如何描述 | 500 帧前缀 OXTS 质量字段均为 nominal；道路角色是评估组织方式，不是实测退化标签 | `outputs/scene_profiles_short.json` |
| KISS-ICP 能否作为主线 | 可以；主评估已统一使用 KISS-ICP + DA-OGF | `scripts/run_kiss_daogf_evaluation.py` |
| FAST-LIO2/LIO-SAM 如何补 | 先提供同协议接入表，不伪造结果；运行外部方法后填入 `outputs/external_baselines/strong_baselines_short.json` | `configs/external_baselines_template.json`, `scripts/build_external_baseline_table.py` |

## 关键结果（旧四段 500-frame 统一评估，固定 LORO）

| 方法 | 长距离城市环线 | 城市转弯/交叉口 | 场景迁移压力 | 低速城市短路段 |
|------|:-----------:|:-----------:|:-----------:|:-----------:|
| OXTS/IMU Only (组合导航) | 1.01 | 0.79 | 1.44 | 0.86 |
| KISS-ICP LiDAR | 0.45 | 0.22 | 1.72 | 0.16 |
| KISS-DAOGF/Analytical | 0.56 | 0.42 | 1.26 | 0.44 |
| KISS-DAOGF/EKF | 1.00 | 0.76 | 1.46 | 0.85 |
| KISS-DAOGF/Clean MLP | 0.48 | 0.36 | 1.12 | 0.51 |
| KISS-DAOGF/Robust MLP | 0.46 | 0.36 | 1.38 | 0.30 |
| KISS-DAOGF/OOD-Guarded MLP | 0.45 | 0.36 | 2.17 | 0.33 |
| KISS-DAOGF | 0.64 | 0.64 | 0.45 | 0.24 |

这张表的正确读法不是“DA-OGF 每段都赢”。在 00/05/07 等 KISS-ICP 已经很强的短段上，
单独几何前端仍更低；DA-OGF 的主要价值是修复 06 场景迁移压力段，并在可控退化下避免学习分支或固定 fallback 崩溃。
下一版方法应进一步发展风险触发式少扰动策略：无明显风险时尽量保留强几何输出，有风险时再进入融合/回退。

## 方法概览

```text
OXTS (GPS/IMU) -> navigation prior --------------------.
                                                       |
Velodyne point cloud -> KISS-ICP -> LiDAR increments --+-> DA-OGF fusion head -> KITTI pose

fusion head:
  Analytical / SE(3)-EKF / MLP / Robust MLP / DA-OGF

DA-OGF:
  known velocity dropout -> Robust MLP
  LiDAR geometry degraded -> navigation/EKF guard
  persistent gyro bias    -> gyro-bias state + split rotation/translation guard
  dynamic IMU risk        -> KISS geometry guard when LiDAR is reliable
  unknown OOD frame       -> geometry fallback when reliable, otherwise Analytical/EKF fallback
  normal frame            -> learned fusion
```

点云前端：KISS-ICP 作为期刊主线 LiDAR 运动估计，输出相邻帧 LiDAR 增量。

融合策略：解析融合、SE(3) EKF、MLP、退化增强 MLP、DA-OGF。

## 可复现实验

Python 3.10+:

```bash
pip install -e ".[dev]"
```

数据要求：

- KITTI odometry: 当前本地协议已接入 00、01、02、04、05、06、07；原始数据不包含在本仓库中。技术报告现有主表仍是 00、05、06、07 的旧四段结果，新增序列需要重跑后再写入技术报告。
- 可选外部验证：Hilti 2021 `uzh_tracking_area_run2.bag`
- 默认读取项目内 `dataset/`；也可设置 `MSLOC_DATA_ROOT` 指向其他 KITTI 数据根目录
- 本地数据目录说明见：[DATA_LAYOUT.md](DATA_LAYOUT.md)

主要入口：

```bash
python scripts/run_unified_evaluation.py
python scripts/run_ood_fallback_evaluation.py
python scripts/run_degradation_experiments.py
python scripts/run_robust_training_evaluation.py
python scripts/run_hilti_external_evaluation.py
python scripts/run_kiss_icp_baseline.py
python scripts/benchmark_runtime.py
python scripts/summarize_scene_profiles.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
```

技术报告编译：

```bash
cd thesis
xelatex -interaction=nonstopmode main.tex
```

测试：

```bash
.venv/bin/pytest -q
```

## 作品集阅读路径

- 项目摘要：[docs/portfolio_summary.md](docs/portfolio_summary.md)
- 技术报告 PDF：[thesis/main.pdf](thesis/main.pdf)
- 主方法实现与实验脚本：`scripts/run_kiss_daogf_evaluation.py`
- 统一评估结果：`outputs/kiss_daogf_results_short.json`
- KISS-DAOGF 主表：`outputs/tables/short/table_kiss_daogf_main.tex`
- KISS-DAOGF 退化表：`outputs/tables/short/table_kiss_daogf_degradation.tex`
- DA-OGF 消融表：`outputs/tables/short/table_da_ogf_ablation.tex`
- 路由质量表：`outputs/tables/short/table_kiss_daogf_detection_quality.tex`
- 路由标签 F1/混淆矩阵：`outputs/tables/short/table_kiss_daogf_detection_f1.tex`, `outputs/tables/short/table_kiss_daogf_detection_confusion.tex`
- Hilti 外部验证表：`outputs/tables/short/table_hilti_external.tex`
- 道路场景画像：`outputs/tables/short/table_scene_profiles.tex`

## 限制

- 当前系统是强 LiDAR 前端之上的轻量风险融合研究平台，不是 LIO-SAM / FAST-LIO 的替代品。
- 主线点云前端已切换到 KISS-ICP；历史弱前端代码仅作为消融/兼容入口保留。
- 短段平均收益主要来自场景迁移压力记录；在 KISS-ICP 很强的干净短段上，DA-OGF 可能扰动几何前端。
- MLP 使用每段道路记录约 500 帧、6 维手工特征，泛化依赖场景覆盖。
- KITTI OXTS 不提供原始 GNSS 伪距或多路径标签；多路径应作为导航先验退化动机和可控模拟项，而不是直接按记录编号断言。
- 00/01/02/04/05/06/07 的 500 帧前缀抽样 OXTS 质量字段均为 nominal，真实导航退化仍主要依靠可控注入验证。
- DA-OGF 对速度噪声、GPS/OXTS 速度中断和角速度零偏稳定，但 full protocol 长时一致性仍需要显式状态建模。
- Hilti 外部验证显示，非道路场景下 fallback policy 需要感知几何质量。
- KISS-ICP 质量路由已接入：短协议缓存会导出 KISS-derived `registration_rmse`、`fitness`、`inlier_ratio` 等字段，DA-OGF 会优先用这些质量量阻断不可靠的直通/几何回退；若缓存只有 poses，则使用 LiDAR-导航不一致代理量。真正的 KISS-ICP 内部协方差/局部地图退化日志仍属于后续增强。

## 许可证

MIT
