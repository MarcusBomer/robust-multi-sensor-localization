# 《导航定位与授时》投稿前检查清单

## 已完成

- 新建期刊稿源文件：`journal/daogf_npts_manuscript.md`
- 已用 `journal/build_manuscript_artifacts.py` 重新导出最新 KISS-ICP/风险路由版本的 DOCX/PDF；PDF 优先走 Pandoc + XeLaTeX，fallback PDF 仅作为无 TeX 环境时的预览件；视觉 QA 仍需在有 LibreOffice/Word 的机器上复核
- 毕业论文同步到期刊主线：`thesis/main.pdf` 已按 split weight、gyro-bias state 和检测质量表重新编译覆盖
- 以单作者形式组织稿件：作者为“廖声灿”，未添加通信作者
- 强化 DA-OGF 新意：已知导航退化走 robust MLP，LiDAR 几何退化降权，持续 gyro bias 走旋转创新、轻量 gyro-bias state 和旋转/平移分离权重，动态 IMU 风险走 KISS 几何守护或低学习权重保守回退，未知 OOD 走可解释回退
- 重塑期刊主线：题目和摘要改为城市道路退化场景下的风险感知 LiDAR-OXTS/IMU 融合
- 增加道路场景画像：KITTI 记录按道路角色和 OXTS 质量字段解释，不只按编号叙述
- 强化实验可信度：加入 short/full protocol、主表 Mean 列、ATE(SE3)/RPE/Scale 补充指标表、导航容错基线、KISS 版检测质量表、precision/recall/F1、混淆矩阵、KISS 版完整消融、可控 LiDAR 点云退化、seed 稳定性、Hilti 外部验证、Pareto 分析和负结果边界
- 明确可复现性：列出数据协议、脚本入口、输出表格、JSON、测试和匿名仓库建议
- 增加 DA-OGF 风险路由伪代码，便于审稿人理解何时使用 MLP、解析/EKF 或几何回退
- 参考文献扩充至 25 篇左右，并在引言中加入更正式的相关工作综述
- 图题、表题改为中英双语；DOCX 删除自写期刊名页眉并统一字体样式
- Hilti 外部验证部分加入限制说明，明确其定位为困难非道路压力测试
- 按期刊样例改为“0 引言”起始编号，压缩中英文摘要，保留普通页码而不自行添加“导航定位与授时”页眉
- 修正 Hilti 外部验证表为窄表，ATE 与 OOD 率分列，方法名改为 Hilti Run2 / DA-OGF/Geo 等更紧凑写法，避免长词碎断
- 准备 cover letter、参考文献格式检查记录和匿名可复现性补充材料

## 投稿前必须由作者补全

1. 作者单位全称：目前稿件中为 `武汉大学测绘学院`
2. 城市与邮编：目前为 `武汉 430000`
3. 作者出生年：目前为 `2006`
4. 投稿邮箱：目前为 `2323884430@qq.com`
5. 是否有基金项目：目前写为“无”
6. 是否需要加入通信作者：当前按单作者稿件处理，未设通信作者
7. 是否公开代码仓库：建议投稿时提供匿名仓库，录用后公开正式仓库

## 推荐投稿定位

建议题目方向保持为：

> 面向城市道路退化场景的风险感知 LiDAR-OXTS/IMU 融合定位方法

不要把本文包装成新的 SOTA LIO 系统。更稳妥的定位是：

> 面向轻量级城市道路定位的学习融合安全边界与退化感知保护方法。

## 审稿人可能追问与文稿中的应对

| 可能问题 | 稿件中的应对 |
|---|---|
| 实验可信度如何保证 | 可复现性说明列出数据协议、统一脚本、输出文件、测试和负结果边界 |
| 和 LIO-SAM / FAST-LIO2 相比新意在哪里 | 讨论中明确不是替代完整 LIO，而是研究轻量级融合安全机制 |
| 为什么还要用 KISS-ICP | 文稿说明 KISS-ICP 是更强 LiDAR 前端，DA-OGF 负责在其上做风险路由 |
| 普通 EKF 容错能否做到同样效果 | 文稿保留 EKF/解析/MLP/OOD-guarded/DA-OGF 同前端对比，并在补充表中保留导航容错基线 |
| OOD/退化门控是否真的有效 | KISS 版检测质量表给出 GPS/OXTS dropout 召回率 100.0%、误回退 0.0%，并补充 F1 与混淆矩阵 |
| 是否只在 KITTI 上有效 | Hilti 非道路外部验证作为 OOD 压力测试，并承认固定解析回退不足 |
| 是否隐瞒负结果 | 文稿明确写出 full protocol 中 DA-OGF 未超越 KISS-ICP、轻量 gyro-bias state 仍不能替代完整 IMU 状态估计、Hilti 固定回退不足 |
| 是否能解释公开数据集场景 | 新增 `scripts/summarize_scene_profiles.py` 和场景画像表，避免只用编号叙述 |

## 建议随投稿附带的材料

- `journal/daogf_npts_manuscript.docx` 或 `journal/daogf_npts_manuscript.odt`
- `journal/cover_letter.docx`
- `journal/reproducibility_supplement.docx`
- `journal/artifact_build_report.json`
- `journal/reference_format_check.md`
- `journal/anonymous_repository_readme.md`
- 匿名代码仓库链接，包含 `scripts/`、`src/`、`tests/`、`outputs/tables/short/`
- 一页实验复现说明，核心命令：

```bash
python scripts/run_unified_evaluation.py
python scripts/run_ood_fallback_evaluation.py
python scripts/run_degradation_experiments.py
python scripts/run_robust_training_evaluation.py
python scripts/run_kiss_icp_baseline.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
PROTOCOL=full KISS_DAOGF_DEGRADATIONS=0 python scripts/run_kiss_daogf_evaluation.py
python scripts/run_kiss_daogf_statistical_stability.py
python scripts/run_kiss_lidar_degradation_evaluation.py
python scripts/run_hilti_external_evaluation.py
python scripts/benchmark_runtime.py
python scripts/summarize_scene_profiles.py
.venv/bin/pytest -q
```
