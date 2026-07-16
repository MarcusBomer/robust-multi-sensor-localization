# 项目审查指南

这个文件是给老师快速审查项目用的入口。建议先按这里的顺序看，不容易被旧实验或数据文件带偏。

## 一句话定位

本项目研究轻量级 LiDAR-OXTS/IMU 城市道路定位融合头 DA-OGF：在 KISS-ICP 已作为强 LiDAR 前端的条件下，把“已知导航先验退化”“LiDAR 几何退化”“动态/振动型 IMU 风险”和“未知分布外场景”分开处理，重点回答何时使用 MLP、何时保持/回退到几何分支、何时使用可解释规则。论文主张应限定为“强前端之上的风险保护层”，不能包装成完整 LIO/SLAM 替代方案。

## 建议阅读顺序

1. `README.md`  
   看项目动机、方法主线、核心结论和复现实验入口。
2. `journal/daogf_npts_manuscript.md`  
   看最新 KISS-ICP/DA-OGF 风险路由版本的期刊主稿；PDF/DOCX 需投稿前重新导出。
3. `docs/project_presentation.md`  
   看口头汇报时的讲解提纲。
4. `docs/portfolio_summary.md`  
   看作品集版本的简明总结。
5. `journal/reproducibility_supplement.md`  
   看数据协议、脚本和输出文件之间的对应关系。

## 核心代码位置

| 内容 | 位置 |
|---|---|
| DA-OGF 与 LiDAR-OXTS/IMU 融合主逻辑 | `src/msloc/imu_lidar/` |
| DA-OGF 风险路由、何时使用 MLP | `src/msloc/imu_lidar/degradation_routing.py`, `src/msloc/imu_lidar/robust_training.py` |
| LiDAR/OXTS 人为退化注入 | `src/msloc/imu_lidar/degradation.py` |
| KISS-ICP 接入 DA-OGF 缓存 | `src/msloc/imu_lidar/kiss_frontend.py`, `src/msloc/imu_lidar/kiss_daogf.py`, `scripts/build_kiss_daogf_cache.py` |
| KISS-ICP + DA-OGF 主线评估 | `scripts/run_kiss_daogf_evaluation.py` |
| EKF、Fault-aware EKF、Adaptive KF 等基线 | `src/msloc/imu_lidar/ekf.py`, `src/msloc/imu_lidar/navigation_fault.py` |
| KITTI/Hilti 数据读取 | `src/msloc/datasets/`, `src/msloc/imu_lidar/oxts.py`, `src/msloc/imu_lidar/velodyne.py` |
| 历史统一协议实验 | `scripts/run_unified_evaluation.py` |
| OOD 回退实验 | `scripts/run_ood_fallback_evaluation.py` |
| 退化感知/鲁棒训练实验 | `scripts/run_robust_training_evaluation.py` |
| Hilti 外部验证 | `scripts/run_hilti_external_evaluation.py` |
| 运行效率 Pareto | `scripts/benchmark_runtime.py` |
| 道路场景画像与 OXTS 质量字段 | `scripts/summarize_scene_profiles.py`, `src/msloc/imu_lidar/scene_profile.py` |
| 自动测试 | `tests/` |

## 主要证据文件

| 论文主张 | 证据文件 |
|---|---|
| KISS-ICP + DA-OGF 主线短段平均优于单独 KISS-ICP LiDAR；收益主要来自场景迁移压力记录 | `outputs/kiss_daogf_results_short.json`, `outputs/tables/short/table_kiss_daogf_main.tex` |
| 速度噪声和 GPS/OXTS dropout 下 KISS-DAOGF 保持稳定 | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| gyro bias 由旋转创新、轻量 gyro-bias state 和分离权重共同保护 | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| 风险保护指标从平均误差扩展到最坏 ATE、失效率、保护路由比例 | `outputs/risk_protection_summary_short.json`, `outputs/tables/short/table_risk_protection_summary.tex`, `outputs/tables/short/table_risk_route_summary.tex` |
| MLP 不是总是使用，风险路由会选择 MLP/解析/EKF/几何分支；F1/混淆矩阵只是路由标签诊断，不是完整通用退化检测评测 | `src/msloc/imu_lidar/degradation_routing.py`, `tests/test_degradation_routing.py`, `outputs/tables/short/table_kiss_daogf_detection_f1.tex` |
| full protocol 说明 DA-OGF 不能替代长时状态估计 | `outputs/kiss_daogf_results_full.json`, `outputs/tables/full/table_kiss_daogf_main.tex` |
| Hilti 非道路场景揭示固定回退策略的局限，只能作为 OOD 压力测试 | `outputs/hilti_external_results_short.json`, `outputs/tables/short/table_hilti_external.tex` |
| KISS-ICP 前端比历史弱前端更适合作为期刊主线；效率/Pareto 是补充证据，不是主要创新 | `outputs/runtime_pareto_short.json`, `outputs/tables/short/table_runtime_pareto.tex` |
| IEEE 强基线对比接口已准备，FAST-LIO2/LIO-SAM 不伪造结果，待外部运行后填表 | `configs/external_baselines_template.json`, `scripts/build_external_baseline_table.py`, `outputs/tables/short/table_external_strong_baselines.tex` |
| KITTI 记录可按道路场景组织；OXTS 质量字段均为 nominal，不能把记录编号当真实退化标签 | `outputs/scene_profiles_short.json`, `outputs/tables/short/table_scene_profiles.tex` |

## 不应进入当前论文主线的材料

- 早期 stereo VO、YOLO、动态目标剔除和视觉相关图表：仅作为历史探索或作品集背景。
- legacy scan-to-scan ICP、point-to-plane ICP 和预处理消融：可放补充材料，不作为标题贡献。
- 运行效率 Pareto：用于说明 KISS-ICP 作为前端合理，不宜成为正文核心创新。
- Hilti 300 帧结果：用于说明 OOD 和回退策略边界，不构成跨数据集泛化证明。
- KITTI OXTS 场景画像：用于描述数据条件，不用于断言某条记录存在真实 GNSS 多路径或故障。

## 现场展示建议

1. 先打开 `journal/daogf_npts_manuscript.md`，用 DA-OGF 主线讲清楚创新点。
2. 再打开 `outputs/tables/short/table_kiss_daogf_main.tex` 和 `outputs/tables/short/table_kiss_daogf_degradation.tex`，说明为什么主线要放在 KISS-ICP + DA-OGF，并主动指出短段收益主要来自场景迁移压力记录。
3. 运行 `.venv/bin/pytest -q`，展示代码健康度。
4. 时间允许时运行 `python scripts/summarize_scene_profiles.py`、`python scripts/summarize_risk_protection.py --protocol short`、`python scripts/benchmark_runtime.py`、`python scripts/build_kiss_daogf_cache.py` 和 `python scripts/run_kiss_daogf_evaluation.py`，展示场景画像、风险保护指标、精度-效率分析与 KISS-ICP 主线可以复现。

## 数据目录说明

当前 KITTI 数据统一放在项目内 `dataset/`：

- `dataset/00 raw data/`, `dataset/01 raw data/`, `dataset/02 raw data/`, `dataset/04 raw data/`, `dataset/05 raw data/`, `dataset/06 raw data/`, `dataset/07 raw data/`
- `dataset/00/`, `dataset/01/`, `dataset/02/`, `dataset/04/`, `dataset/05/`, `dataset/06/`, `dataset/07/`
- `dataset/ground truth/`

代码协议已接入 00/01/02/04/05/06/07；论文主表仍需重跑后才能从旧四段结果更新为七段结果。

Hilti 外部验证数据为 `uzh_tracking_area_run2.bag`。这个文件只用于本地审查和实验，不应上传到匿名代码仓库或投稿附件。

## 本次整理内容

- 删除 macOS `.DS_Store`、Python 缓存、pytest 缓存、安装元数据和 LaTeX 编译中间文件。
- 删除内部计划/工具目录和旧 YOLO 权重文件。
- 将早期 stereo VO、YOLO、多传感器旧输出归入 `outputs/legacy/`。
- 保留当前 DA-OGF 主线所需的 JSON、表格、图件、论文、代码和测试。
- 修正 `pyproject.toml` 中容易拉低项目观感的描述。
- 补充 `DATA_LAYOUT.md`、`outputs/README.md` 和 `journal/README.md`，方便老师快速定位材料。
