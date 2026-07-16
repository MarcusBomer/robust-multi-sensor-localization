# 可复现性补充说明

稿件题名：面向城市道路退化场景的风险感知LiDAR-OXTS/IMU融合定位方法

本说明用于随稿提交或作为匿名代码仓库的 `REPRODUCIBILITY.md`。其目标是说明数据、脚本、指标和结果表格之间的对应关系，使审稿人能够复核主要实验结论。为保护匿名审稿，若采用匿名仓库，请移除作者姓名、单位、个人路径和非必要论文成稿文件。

## 1 数据协议

主实验使用 KITTI odometry 中 00、01、02、04、05、06、07 七段道路记录的短协议，采用固定 leave-one-record-out（LORO）划分。短协议使用每条记录前 500 帧；对于 KITTI 04，因真值长度较短，使用其可用 271 帧。论文分析按道路场景组织：长距离城市环线、高速/稀疏结构压力、长距离城市/郊区路线、短低速城市路段、城市转弯/交叉口、场景迁移压力记录和低速城市短路段；这些角色是评估组织方式，不是实测退化标签。full protocol 目前仍作为 00/05/06/07 四段长序列边界实验，对长记录使用 2000 帧前缀，对短记录使用可用真值长度；01/02/04 的 full protocol 将在后续扩展。外部验证使用 Hilti 2021 `uzh_tracking_area_run2.bag` 的 300 帧前缀，仅作为困难非道路场景压力测试。

KITTI OXTS 不提供原始 GNSS 伪距或多路径标签，因此本文不直接将某个道路记录标注为“确定多路径”。代码读取 OXTS 的位置精度、速度精度、卫星数和导航状态字段，用于生成道路场景画像；当前七段 500 帧前缀抽样的 OXTS 字段均为 nominal，因此这些字段只用于描述数据条件。多路径、遮挡和组合导航不稳定被作为导航先验退化动机，并通过速度噪声、角速度零偏和 GPS/OXTS dropout 进行可控验证。LiDAR 退化可通过新增的随机点丢失、径向噪声、平面化和横向压缩接口人为注入，用于补充雨雾、走廊、重复结构和大面积平面等场景压力。

数据不随匿名仓库分发。审稿人需从公开数据源下载 KITTI odometry 和 Hilti SLAM Challenge 数据，并将环境变量 `MSLOC_DATA_ROOT` 指向 KITTI 数据根目录。Hilti rosbag 可按脚本参数或数据适配器说明放置在本地数据目录。

## 2 软件环境

推荐环境如下：

```bash
python >= 3.10
pip install -e ".[dev]"
```

核心依赖由 `pyproject.toml` 声明，包括 `numpy`、`scipy`、`pyyaml`；测试依赖包括 `pytest`。若运行 KISS-ICP 强基线，需要在本地安装对应的 KISS-ICP 命令行工具或按脚本说明提供结果缓存。

## 3 主要复现实验入口

| 实验内容 | 入口脚本 | 主要输出 |
|---|---|---|
| KITTI 短段统一评估 | `scripts/run_unified_evaluation.py` | `outputs/unified_results_short.json` |
| OOD 回退实验 | `scripts/run_ood_fallback_evaluation.py` | `outputs/ood_fallback_results_short.json` |
| OXTS 退化实验 | `scripts/run_degradation_experiments.py` | `outputs/degradation_results_short.json` |
| DA-OGF 与容错基线 | `scripts/run_robust_training_evaluation.py` | `outputs/robust_training_results_short.json` |
| KISS-ICP 同协议基线 | `scripts/run_kiss_icp_baseline.py` | `outputs/kiss_icp_results_short.json` |
| KISS-ICP 接入 DA-OGF 缓存 | `scripts/build_kiss_daogf_cache.py` | `outputs/cache/kiss_daogf/short/manifest.json` |
| KISS-ICP + DA-OGF 主线评估 | `scripts/run_kiss_daogf_evaluation.py` | `outputs/kiss_daogf_results_short.json`, `outputs/kiss_daogf_results_full.json`；short 主线启用低风险 `kiss_passthrough` 少扰动分支 |
| KISS-ICP + DA-OGF seed 稳定性 | `scripts/run_kiss_daogf_statistical_stability.py` | `outputs/kiss_daogf_seed_stability_short.json`（当前补充输出仍为 00/05/06/07 四段） |
| 可控 LiDAR 点云退化 | `scripts/run_kiss_lidar_degradation_evaluation.py` | `outputs/kiss_lidar_degradation_results_short.json`（当前补充输出仍为 00/05/06/07 四段） |
| 外部强基线轨迹导入与评价 | `scripts/import_external_baseline_results.py` | `outputs/external_baselines/strong_baselines_short.json`, `outputs/tables/short/table_external_strong_baselines.tex` |
| 风险保护指标汇总 | `scripts/summarize_risk_protection.py` | `outputs/risk_protection_summary_short.json`, `outputs/tables/short/table_risk_protection_summary.tex`, `outputs/tables/short/table_dropout_episode_guard.tex` |
| 外部强基线接入协议 | `scripts/build_external_baseline_table.py` | `outputs/tables/short/table_external_strong_baselines.tex` |
| Hilti 外部验证 | `scripts/run_hilti_external_evaluation.py` | `outputs/hilti_external_results_short.json` |
| 精度-效率 Pareto | `scripts/benchmark_runtime.py` | `outputs/runtime_pareto_short.json` |
| 道路场景画像 | `scripts/summarize_scene_profiles.py` | `outputs/scene_profiles_short.json` |
| 无 pandoc/LaTeX 时导出稿件 | `journal/build_manuscript_artifacts.py` | `journal/daogf_npts_manuscript.docx`, `journal/daogf_npts_manuscript.pdf` |

建议按以下顺序复现：

```bash
python scripts/run_unified_evaluation.py
python scripts/run_ood_fallback_evaluation.py
python scripts/run_degradation_experiments.py
python scripts/run_robust_training_evaluation.py
python scripts/run_kiss_icp_baseline.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
PROTOCOL=full KISS_DAOGF_DEGRADATIONS=0 python scripts/run_kiss_daogf_evaluation.py
python scripts/run_kiss_daogf_statistical_stability.py  # heavier sweep; rerun before claiming seven-record seed statistics
python scripts/run_kiss_lidar_degradation_evaluation.py  # heavier sweep; rerun before claiming seven-record LiDAR degradation statistics
# after replacing example paths with real FAST-LIO2/LIO-SAM exports:
# python scripts/import_external_baseline_results.py --manifest configs/external_baseline_import_manifest.example.json
python scripts/summarize_risk_protection.py --protocol short
python scripts/build_external_baseline_table.py --protocol short
python scripts/run_hilti_external_evaluation.py
python scripts/benchmark_runtime.py
python scripts/summarize_scene_profiles.py
.venv/bin/pytest -q
```

## 4 表格与图件对应关系

| 稿件内容 | 复现文件 |
|---|---|
| 表 1 KISS-ICP + DA-OGF 短段主结果 | `outputs/tables/short/table_kiss_daogf_main.tex` |
| 表 2 KISS-ICP + DA-OGF 平均 SE3/RPE 指标 | `outputs/tables/short/table_kiss_daogf_metric_summary.tex` |
| 表 3 KISS-ICP + DA-OGF full protocol | `outputs/tables/full/table_kiss_daogf_main.tex` |
| 表 4 KISS-ICP + DA-OGF OXTS 退化结果 | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| 表 5 可控 LiDAR 点云退化 | `outputs/tables/short/table_kiss_lidar_degradation.tex`, `outputs/tables/short/table_kiss_lidar_degradation_routes.tex` |
| 表 6 KISS-DAOGF 路由质量诊断 | `outputs/tables/short/table_kiss_daogf_detection_quality.tex` |
| 表 7 GPS/OXTS dropout episode 保护诊断 | `outputs/tables/short/table_dropout_episode_guard.tex`, `outputs/risk_protection_summary_short.json` |
| 表 8 路由标签 precision/recall/F1 | `outputs/tables/short/table_kiss_daogf_detection_f1.tex` |
| 表 9 路由标签混淆矩阵 | `outputs/tables/short/table_kiss_daogf_detection_confusion.tex` |
| 风险保护摘要补充表 | `outputs/risk_protection_summary_short.json`, `outputs/tables/short/table_risk_protection_summary.tex`, `outputs/tables/short/table_risk_route_summary.tex`, `outputs/tables/short/table_dropout_episode_guard.tex` |
| IEEE 强基线接入协议表 | `configs/external_baseline_import_manifest.example.json`, `configs/external_baselines_template.json`, `outputs/tables/short/table_external_strong_baselines.tex` |
| Seed stability 补充表 | `outputs/tables/short/table_kiss_daogf_seed_stability.tex` |
| Hilti 外部验证 | `outputs/tables/short/table_hilti_external.tex` |
| 历史主结果/消融补充 | `outputs/tables/short/table_main_results.tex`, `table_da_ogf_ablation.tex` |
| 场景画像补充表 | `outputs/tables/short/table_scene_profiles.tex` |
| 图 1 OOD 诊断 | `journal/assets/fig_ood_seq06-1.png` |
| 图 2 KISS-DAOGF 退化实验 | `journal/assets/fig_kiss_daogf_degradation-1.png`, `scripts/plot_journal_figures.py` |
| Pareto 补充输出 | `outputs/tables/short/table_runtime_pareto.tex`, `outputs/runtime_pareto_short.json` |

## 5 指标说明

KITTI 主实验以 ATE(Sim3) 作为主表指标，用于比较不同方法在短段轨迹上的整体位置误差；同时补充 ATE(SE3)、KITTI 平移/旋转 RPE 和 Sim(3) 尺度，避免只依赖尺度对齐后的单一 ATE。外部强基线不在本仓库内运行；FAST-LIO2、LIO-SAM 或其它方法需独立导出 KITTI 12 列位姿或 TUM 位姿文件，再通过 `scripts/import_external_baseline_results.py` 导入并使用同一 `compute_metrics` 路径计算 mean/worst ATE、ATE(SE3) 和 RPE。风险保护摘要进一步报告最坏 ATE、ATE(Sim3)>2.0 m 的失效率、已知 dropout 召回率、保护路由比例，以及连续 GPS/OXTS dropout episode 的 frame recall、episode recall、误回退率和最大连续误路由帧数，用于支撑“失效保护”而不是单纯平均误差的论文主张。主线 KISS-DAOGF 还在结果 JSON 中记录 `minimal_intervention_rate` 和 `kiss_passthrough` 路由计数，用于说明低风险帧保持 KISS-ICP 的比例。Hilti 外部验证采用 ATE(SE3, 无尺度对齐)，避免跨平台外部场景中尺度对齐掩盖真实误差。已报告退化实验以 OXTS/GPS-IMU 导航先验退化为主，不改变 LiDAR 点云，因此 KISS-ICP LiDAR 分支可作为退化无关锚点。LiDAR 人为退化实验应单独报告，并注明退化参数和 KISS-ICP 前端质量指标。当前短协议 KISS-ICP 缓存由 `scripts/run_kiss_icp_baseline.py` 导出 KISS-derived `registration_rmse`、`fitness`、`inlier_ratio`、`condition_number` 和 `covariance_trace` 等字段，`src/msloc/imu_lidar/kiss_frontend.py` 会保存这些字段，`src/msloc/imu_lidar/robust_training.py` 会将其传入 DA-OGF 路由，用于阻断不可靠的直通或几何回退；若缓存只有 poses，则退回到 LiDAR-导航平移不一致代理量。路由标签的 precision/recall/F1 只用于诊断 DA-OGF 是否按预期选择分支；由于可控退化网格没有独立 unknown OOD 和 navigation dynamic 正样本，它不构成完整通用退化检测器评测。

## 6 匿名仓库准备建议

建议匿名仓库保留：

```text
src/
scripts/
tests/
outputs/*.json
outputs/tables/short/
outputs/tables/full/
journal/assets/
pyproject.toml
README.md
REPRODUCIBILITY.md
```

建议匿名仓库排除：

```text
.git/
data/
thesis/
journal/*.docx
journal/*.pdf
journal/cover_letter.*
个人路径、作者身份信息或学校内部材料
```

匿名仓库 `README.md` 可使用 `journal/anonymous_repository_readme.md` 的内容替换原 README。若期刊采用单盲审稿，可在投稿系统中同时上传含作者信息的 cover letter；若采用双盲审稿，匿名仓库和补充材料中不应出现作者姓名、单位和邮箱。

## 7 已知限制

Hilti 外部验证仅使用单条 300 帧前缀，不构成完整跨数据集泛化证明；short protocol 的 DA-OGF 平均收益主要来自高速稀疏结构和部分场景压力记录，在 KISS-ICP 已经很强的干净短段上并非统一优于几何前端；低风险 `kiss_passthrough` 分支减少了一部分正常帧的扰动，但在场景迁移压力记录上仍暴露阈值标定边界；强 GPS/OXTS dropout（30s/20s）在高速稀疏结构记录上仍会造成 22.02 m 的尾部失败，不能只用平均收益掩盖；episode 级诊断显示已知 dropout 片段均被正确路由，但正确路由不等于完整长时状态估计；full protocol 显示 DA-OGF 在长序列上与 KISS-ICP LiDAR 基本持平但未形成额外平均收益，不能被包装成完整 LIO/SLAM 替代方案；gyro-bias state 仍是轻量旋转创新状态而非完整 IMU 预积分零偏估计，高动态长序列仍需更严格的状态建模；当前 KISS-ICP 缓存缺少内部残差、协方差和局部地图退化指标，论文暂用 LiDAR-导航不一致作为质量代理量。历史弱点云前端脚本仅作为消融/兼容入口保留，投稿主线以 KISS-ICP + DA-OGF 为准。
