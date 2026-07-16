# 面向城市道路退化场景的风险感知LiDAR-OXTS/IMU融合定位方法

廖声灿  
（武汉大学测绘学院，武汉 430000）

摘要：针对城市道路定位中部分传感器退化、导航先验质量变化、LiDAR几何约束不足和学习型融合场景迁移失效并存的问题，提出风险感知的退化感知分布外（out of distribution, OOD）保护融合方法 DA-OGF（Degradation-Aware OOD-Guarded Fusion）。本文不试图替代完整 LIO/SLAM 系统，而是将问题限定为：在 KISS-ICP 已作为强 LiDAR 运动估计前端的条件下，轻量融合头如何判断何时使用学习分支、何时保持几何分支、何时回退到可解释规则。DA-OGF 将测试帧划分为分布内正常帧、已知导航先验退化帧、LiDAR几何退化帧、持续角速度零偏风险帧、高动态 IMU 风险帧和未知 OOD 帧：低风险分布内帧尽量保持 KISS-ICP，GPS/OXTS 速度中断由退化增强多层感知机（multi-layer perceptron, MLP）处理，LiDAR残差或几何退化帧降低几何分支权重，持续旋转创新触发 gyro-bias guard 和轻量 gyro-bias state，高动态 OOD 帧回退到可解释融合分支。进一步地，DA-OGF 将融合权重拆分为平移权重和旋转权重，使不同退化类型可以采用不同的几何/导航信任分配。实验按长距离城市环线、高速稀疏结构、长距离城市/郊区路线、短低速城市路段、城市转弯/交叉口、场景迁移压力和低速城市短路段组织，并补充 full protocol、可控 LiDAR 点云退化、路由质量、随机种子稳定性和完整消融。结果表明，在七段 KITTI 500 帧短段协议下，接入 KISS-derived registration quality 后，KISS-DAOGF 的平均 ATE 为 0.63 m，优于 KISS-ICP LiDAR 分支的 0.83 m 和 OXTS/IMU 先验的 1.07 m；其最坏干净短段 ATE 为 1.62 m，低于 KISS-ICP 的 2.63 m。新增高速稀疏结构记录表明，风险路由能在 KISS-ICP 几何前端失效时回退到更稳的融合分支。退化实验同时暴露方法边界：DA-OGF 对速度噪声保持稳定，在中强 gyro bias 下可避免 Robust MLP 的明显失效，但强 GPS/OXTS dropout（30s/20s）在高速稀疏结构记录上仍会产生大误差。full protocol 进一步显示当前轻量融合头不能替代完整长时状态估计。后续仍需进一步标定风险触发阈值、导出并标定更完整的 KISS-ICP 原生质量字段，以及引入更完整的 IMU 预积分或因子图状态建模。

关键词：多传感器融合；LiDAR-OXTS/IMU；鲁棒定位；分布外检测；传感器退化；自适应融合

中图分类号：P228；TP242  
文献标志码：A

基金项目：无。  
作者简介：廖声灿（2006—），男，导航工程专业，主要研究方向为多传感器融合定位、鲁棒导航与激光里程计。E-mail：2323884430@qq.com。

# Risk-Aware LiDAR-OXTS/IMU Fusion for Robust Urban Localization under Degradation

LIAO Shengcan  
(School of Surveying and Mapping, Wuhan University, Wuhan 430000, China)

Abstract: This paper studies risk-aware LiDAR-OXTS/IMU fusion for robust urban localization under partial sensor degradation, navigation-prior degradation, LiDAR geometric degradation, and learning-based scene shift. Rather than replacing a full LIO/SLAM system, the proposed DA-OGF fusion head is positioned as a lightweight risk-protection layer on top of a KISS-ICP point-cloud frontend: it decides when to preserve the geometry branch, when to use the learned branch, and when to fall back to interpretable rules. DA-OGF separates in-distribution frames, known navigation-prior degradation, LiDAR-degraded frames, persistent gyro-bias risk, high-dynamic IMU-risk frames, and unknown OOD frames. Low-risk in-distribution frames preserve KISS-ICP directly, known GPS/OXTS velocity dropout is handled by a degradation-augmented multi-layer perceptron (MLP), LiDAR-degraded frames reduce geometry-branch trust, persistent rotational innovation activates a gyro-bias guard and a lightweight gyro-bias state, and high-dynamic OOD frames fall back to an interpretable fusion branch. DA-OGF further splits the scalar fusion weight into translation and rotation weights, allowing degradation-specific trust allocation. The evaluation is organized over seven KITTI road records, covering urban long-loop driving, highway sparse-structure stress, long urban/suburban motion, short low-speed urban motion, turning/intersection motion, distribution-shift stress, and low-speed urban driving. Under the seven-record 500-frame protocol, KISS-DAOGF obtains a mean ATE of 0.63 m after adding KISS-derived registration quality, improving over the KISS-ICP LiDAR branch (0.83 m) and the OXTS/IMU prior (1.07 m). Its worst clean short-record ATE is 1.62 m, compared with 2.63 m for KISS-ICP, showing that risk routing can protect against sparse-structure and scene-shift stress. Degradation experiments also expose a boundary: DA-OGF is stable under velocity noise and avoids severe Robust-MLP failures under medium and strong gyro bias, but strong GPS/OXTS dropout on the highway sparse-structure record can still lead to large errors. The full protocol further indicates that the lightweight fusion head is a risk-protection layer rather than a replacement for long-term state estimation.

Keywords: multi-sensor fusion; LiDAR-OXTS/IMU; robust localization; out of distribution detection; sensor degradation; adaptive fusion

## 0 引言

高可靠定位是自动驾驶、移动测量、机器人巡检和智能导航系统的基础。激光雷达可提供稳定几何约束，但在开阔道路、动态目标密集或局部几何重复场景中容易出现匹配退化；惯性测量单元可提供高频运动先验，但随时间积累漂移；GNSS 或组合导航先验在遮挡、干扰和故障条件下会出现中断或偏差。因此，多传感器融合定位的关键不只是提高干净数据上的平均精度，还要明确系统在场景变化和传感器退化下的安全边界。

城市道路定位系统通常同时依赖卫星/惯性导航先验和车载 LiDAR 几何约束。开放道路中，GNSS/OXTS 先验较稳定，LiDAR 几何可用于抑制短期漂移；而在建筑遮挡、交叉口、低速转弯、结构重复或非道路空间中，导航先验可能受到多路径、遮挡或短时中断影响，LiDAR 扫描匹配也可能因几何约束不足或场景突变而失效。对于自动驾驶和移动机器人而言，问题不只是“如何在干净数据上获得更小误差”，还包括“系统何时不应相信某个传感器或学习模型”。因此，能够识别风险来源并选择可信分支的融合机制具有直接部署价值。

现有 LiDAR 或 LiDAR-IMU 里程计系统通常通过局部地图、滑动窗口、因子图优化或紧耦合滤波提高精度。例如 LOAM、LeGO-LOAM、LIO-SAM、FAST-LIO2 等方法通过地图约束和优化估计显著降低漂移[3-7]；KISS-ICP 进一步表明，设计得当的 LiDAR-only scan-to-map 前端本身即可形成强基线[16]。这些方法说明了强几何前端和局部地图的重要性，但也使本文的定位更加明确：本文不试图替代完整 LIO/SLAM 系统，而是研究在给定 LiDAR 运动估计和 OXTS/IMU 运动先验时，轻量融合头如何进行风险感知的信任分配。另一方面，导航领域的自适应卡尔曼滤波和故障检测方法可对异常量测进行降权[14-15]，但通常将不同异常统一视为低可信观测，缺少对“训练中已覆盖的已知退化”和“训练分布外的新场景”的区分。近年来的数据驱动融合方法可学习复杂场景中的权重分配[13]，但若缺少分布外（out of distribution, OOD）检测和可解释回退，跨场景失配时可能比简单规则更差。

从相关工作脉络看，经典点云配准以 ICP、point-to-plane ICP 和多视角距离图配准为代表，主要通过几何残差优化实现帧间或帧到地图的相对位姿估计[1-2,22]；LiDAR 里程计进一步将特征提取、局部地图和非线性优化结合，形成 LOAM、LeGO-LOAM、F-LOAM、LIO-SAM、FAST-LIO2 等代表性框架[3-7]。视觉/惯性和 LiDAR/惯性融合研究则从多状态约束滤波、流形预积分、因子图优化、视觉惯性 SLAM 和开放式 VIO 平台等方向提升多源信息约束能力[8-12,20,24]。公开数据集方面，KITTI、nuScenes、Waymo 等基准推动了自动驾驶多传感器感知与定位评测[17-19]；Scan Context 等场景识别方法也说明几何表征对长期定位具有重要作用[21]。近年来，面向复杂导航环境的鲁棒融合、自适应滤波和故障检测方法开始关注异常观测、模型失配和不确定性建模[13-15]，但多数方法仍以滤波协方差调节或异常量测拒止为主。与上述工作相比，本文不追求替代完整 scan-to-map LIO 系统，而是将问题收敛到轻量级融合头的安全性：在相同帧间前端和固定留一协议下，显式区分已知可观测退化与未知分布外场景，并用可复核的消融实验验证两类风险应采用不同保护路径。

本文聚焦于 KISS-ICP LiDAR 前端与 OXTS/IMU 导航先验之间的轻量风险融合，不依赖闭环检测、因子图优化或重新构建完整 LIO 系统，而是研究融合策略本身在退化和 OOD 场景下的可靠性。核心问题为：在只有部分传感器退化的条件下，系统能否先判断退化来源，再自适应分配 OXTS/IMU 与 KISS-ICP LiDAR 的权重，从而获得更小误差或避免明显失败；当 MLP 在某些道路记录上优于解析或 EKF、但在场景迁移或未覆盖退化中劣于它们时，系统如何判断何时使用 MLP、何时回退到解析、EKF 或 KISS-ICP 几何分支。本文的退化主题主要围绕 LiDAR 和 OXTS/IMU 展开；相机过曝、欠曝和快速运动模糊是多传感器定位中的典型退化，但不是本文主传感器配置的一部分，因此仅作为问题背景而不纳入主实验。

针对该问题，本文提出 DA-OGF。其核心思想是分层处理风险来源：分布内正常帧使用学习型融合；已知、可观测的 GPS/OXTS 速度中断由退化增强多层感知机（multi-layer perceptron, MLP）处理；LiDAR残差过大、几何平面化或结构重复时降低几何前端权重；未知 OOD 帧由 Mahalanobis 特征距离检测后回退到可解释融合分支。本文的主要贡献如下。

1. 提出风险感知 DA-OGF 融合策略，将已知导航先验退化、持续 gyro bias 风险与未知 OOD 明确拆分，避免朴素 Robust+OOD 将速度中断或角速度零偏误交给不合适的学习/解析分支。
2. 将原有单一融合权重扩展为旋转/平移分离权重，并引入轻量 gyro-bias state，使持续旋转创新不仅触发回退，还能对导航旋转增量进行在线修正。
3. 构建按道路场景和退化压力组织的 KISS-ICP + LiDAR-OXTS/IMU 评估协议，比较 KISS-ICP LiDAR、解析融合、SE(3) EKF、Clean MLP、Robust MLP、OOD-guarded MLP 和 DA-OGF，并明确给出 MLP 与几何回退各自适用的条件。
4. 通过跨记录留一验证、full protocol、OXTS 退化实验、可控 LiDAR 点云退化、路由质量、随机种子稳定性、KISS-ICP 主线对照和 Hilti 外部压力测试，系统刻画 DA-OGF 的有效性、适用范围和失败边界；其中 full protocol 和 Hilti 结果被用于约束结论，而不是包装成额外泛化证明。
5. 明确给出可复现性说明：数据协议、固定留一划分、退化网格、评价指标、脚本入口和输出表格均由同一流程生成，便于独立复核实验结论。

## 1 方法

### 1.1 轻量级 LiDAR-OXTS/IMU 帧间定位框架

系统输入为 Velodyne 点云和 OXTS GPS/IMU 组合导航运动信息。需要强调的是，KITTI 中的 OXTS 不是普通低成本裸 IMU，而是经过 GNSS/INS 组合解算的导航先验；因此本文研究的是 LiDAR 与 OXTS/IMU 先验之间的可信分配，而不是单纯裸惯性积分。点云运动估计统一由 KISS-ICP 完成，并将其 scan-to-map 全局位姿转换为相邻帧 LiDAR 增量；OXTS/IMU 增量提供导航运动先验。设 OXTS/IMU 提供的帧间增量为 \(T^{nav}_{k-1,k}\)，KISS-ICP LiDAR 前端提供的帧间增量为 \(T^{lidar}_{k-1,k}\)。基础融合模块输出权重 \(\alpha_k \in [0,1]\)，并通过 SE(3) 测地线插值得到融合增量：

\[
T^{fuse}_{k-1,k}=T^{nav}_{k-1,k}\mathrm{Exp}\left(\alpha_k \mathrm{Log}\left((T^{nav}_{k-1,k})^{-1}T^{lidar}_{k-1,k}\right)\right).
\]

其中 \(\alpha_k=0\) 表示完全信任 OXTS/IMU 导航先验，\(\alpha_k=1\) 表示完全信任 KISS-ICP LiDAR 几何前端。为处理“旋转退化”和“平移退化”不同步的问题，本文进一步将其扩展为分离权重形式：

\[
t^{fuse}_{k-1,k}=(1-\alpha^t_k)t^{nav}_{k-1,k}+\alpha^t_k t^{lidar}_{k-1,k},
\quad
R^{fuse}_{k-1,k}=R^{nav}_{k-1,k}\mathrm{Exp}\left(\alpha^R_k\mathrm{Log}\left((R^{nav}_{k-1,k})^T R^{lidar}_{k-1,k}\right)\right).
\]

其中 \(\alpha^t_k\) 和 \(\alpha^R_k\) 分别表示平移和旋转对 KISS-ICP 几何分支的信任。标量权重融合是 \(\alpha^t_k=\alpha^R_k\) 的特例；DA-OGF 在 gyro bias、LiDAR 几何退化和动态风险中可分别调节两者。代码中的 `kiss_frontend.py`、`kiss_daogf.py` 和 `run_kiss_daogf_evaluation.py` 构成期刊主线：点云分支不再报告弱前端的单独主结果，而是统一使用 KISS-ICP 缓存作为 \(T^{lidar}\)。若 KISS-ICP 缓存包含 registration RMSE、residual、fitness、inlier ratio、condition number 或 covariance trace 等原生或 KISS-derived 质量字段，DA-OGF 优先用这些字段判断几何可靠性；若缓存仅包含位姿，则退回到 \(||t^{kiss}_k-t^{nav}_k||\) 这一 LiDAR-导航不一致代理量。

### 1.2 基础融合策略

解析融合根据 LiDAR 前端残差和 OXTS/IMU-LiDAR 一致性计算权重。当 ICP RMSE 较低且与 OXTS/IMU 先验一致时，提高 LiDAR 权重；当 RMSE 较高或两者差异较大时，降低 LiDAR 权重。SE(3) EKF 将 OXTS/IMU 作为预测、LiDAR 前端作为观测，通过自适应测量噪声和卡尔曼增益钳制限制异常观测的影响。MLP 融合使用手工构造的 6 维特征学习 \(\alpha_k\)，特征包括 LiDAR/OXTS 运动尺度、ICP 质量、角速度、速度大小和时间间隔等。

基础 MLP 的优势是能够学习场景相关的非线性权重分配；风险是训练分布覆盖不足时可能输出错误信任分配。因此，本文将 MLP 的失败案例作为 DA-OGF 的出发点，而不是只报告其干净数据优势。

### 1.3 OOD-aware 回退

对每个留一训练折，计算训练特征的均值 \(\mu\) 和协方差 \(\Sigma\)。测试帧特征 \(x_k\) 的 Mahalanobis 距离为：

\[
d_M(x_k)=\sqrt{(x_k-\mu)^T\Sigma^{-1}(x_k-\mu)}.
\]

阈值取训练距离的 95% 分位数。若 \(d_M(x_k)\) 超过阈值，则认为该帧处于训练分布外，回退到解析融合；否则使用 MLP 输出。该机制为学习型融合提供安全阀，使其不必在未知分布上裸奔。

![](assets/fig_ood_seq06-1.png)

图1  场景迁移压力记录上的 OOD-aware fallback 诊断  
Fig.1  OOD-aware fallback diagnosis on the distribution-shift stress record

### 1.4 DA-OGF 风险路由

单纯 OOD 回退会产生一个新问题：如果 GPS/OXTS 速度中断被判定为 OOD，系统会回退到解析融合；但解析融合仍依赖被污染的速度先验，无法修复持续中断。另一方面，LiDAR 在大面积平面、长直走廊、结构重复、雨雾点云稀疏或残差异常时也不应被盲目信任；剧烈转弯、震动或高速动态运动下，单帧 6 维特征也不足以完全替代显式状态建模。因此，本文将 DA-OGF 从“是否 OOD”的二元判断扩展为风险路由：

1. 已知导航先验退化：若检测到速度中断签名，则绕过 OOD 回退，使用退化增强 MLP；同时引入 episode guard，在同一已知 dropout 片段中优先保持 robust 分支，避免逐帧在 clean MLP、几何回退和解析回退之间抖动。
2. LiDAR 几何退化：若匹配残差或 KISS-ICP 原生/KISS-derived 质量字段显示 scan matching 可靠性不足，或平面化程度过强、结构重复风险较高，则降低 LiDAR 权重，优先使用导航守护或 EKF/解析分支。
3. 持续 gyro bias 风险：利用 OXTS/IMU 旋转增量与 KISS-ICP 旋转增量之间的滚动旋转创新估计轻量零偏代理；若创新在短窗内持续偏移，则触发 gyro-bias guard 并转向 KISS-ICP 几何分支。
4. 动态/振动型 IMU 风险：若角速度或速度处于高动态区间，则不盲目依赖 MLP；当 KISS-ICP 原生/KISS-derived 质量或代理量仍可靠时转向 LiDAR 几何分支，否则标记为状态建模边界，并采用低学习权重的保守回退。完整 IMU 预积分或因子图零偏状态仍属于后续扩展。
5. 未知 OOD：若未检测到已知退化，但 Mahalanobis 距离超过阈值，则先判断 KISS-ICP 几何分支是否可靠；可靠时采用几何回退，不可靠时回退到解析或 EKF 分支。
6. 其余分布内帧使用学习型融合。

算法1给出 DA-OGF 的完整推理流程。设 \(\gamma^{nav}_k\) 为速度中断检测标志，\(\gamma^{lidar}_k\) 为 LiDAR 几何退化标志，\(\gamma^{dyn}_k\) 为高动态/振动风险标志，\(\tau_{ood}\) 为训练集 Mahalanobis 距离的 95% 分位阈值，\(\alpha^{rob}_k\)、\(\alpha^{mlp}_k\)、\(\alpha^{ana}_k\) 和 \(\alpha^{geo}_k\) 分别为退化增强 MLP、干净 MLP、解析规则和几何回退分支输出的融合权重。\(\gamma^{lidar}_k\) 优先由 KISS-ICP 原生或 KISS-derived registration RMSE、fitness、inlier ratio、condition number 和 covariance trace 等质量字段触发；这些字段缺失时，使用 LiDAR-导航不一致代理量、平面化和结构重复风险触发。为区分瞬时高动态与持续 gyro bias，本文进一步计算旋转创新

\[
e^R_k=\frac{\mathrm{Log}\left((R^{nav}_{k-1,k})^T R^{lidar}_{k-1,k}\right)}{\Delta t_k},\quad
s^g_k=\left\|\frac{1}{W}\sum_{j=k-W+1}^{k}e^R_j\right\|_2.
\]

其中 \(s^g_k\) 是滚动窗口内的 gyro-bias proxy，超过阈值 \(\tau_g\) 时触发 \(\gamma^{gyro}_k=1\)。同时，轻量 gyro-bias state 以指数滑动方式维护 \(\hat b^g_k\)，并用 \(R^{nav}_{k-1,k}\mathrm{Exp}(\hat b^g_k\Delta t_k)\) 修正导航旋转增量。该状态不是完整 IMU 预积分或因子图零偏估计，而是用于在线路由和旋转修正的轻量分支。

算法1  DA-OGF 风险路由融合流程  
Algorithm 1  Risk-routed fusion of DA-OGF

输入：帧间特征 \(x_k\)，OXTS/IMU 导航增量 \(T^{nav}_{k-1,k}\)，LiDAR 前端增量 \(T^{lidar}_{k-1,k}\)，训练特征统计量 \((\mu,\Sigma)\)，阈值 \(\tau_{ood}\)。  
输出：融合增量 \(T^{fuse}_{k-1,k}\)，门控状态 \(g_k\)。

1. 由 OXTS 速度、时间间隔和连续零速度片段计算速度中断标志 \(\gamma^{nav}_k\)。  
2. 计算 \(d_M(x_k)=\sqrt{(x_k-\mu)^T\Sigma^{-1}(x_k-\mu)}\)，并由滚动旋转创新计算 \(\gamma^{gyro}_k\)。  
3. 若 \(\gamma^{nav}_k=1\) 或当前处于已知导航退化 episode，令 \(g_k=\mathrm{known\ navigation\ degradation}\)，并取 \(\alpha_k=\alpha^{rob}_k(x_k,\gamma^{nav}_k)\)。  
4. 否则，若 \(\gamma^{lidar}_k=1\)，令 \(g_k=\mathrm{lidar\ degraded}\)，并对 \(\alpha_k\) 施加低 LiDAR 权重上限或进入 EKF/解析分支。  
5. 否则，若 \(\gamma^{gyro}_k=1\)，令 \(g_k=\mathrm{gyro\ bias\ guard}\)，更新 \(\hat b^g_k\)，并取较高旋转几何权重 \(\alpha^R_k\)；平移权重 \(\alpha^t_k\) 由几何质量和退化策略决定。  
6. 否则，若 \(\gamma^{dyn}_k=1\)，令 \(g_k=\mathrm{dynamic\ navigation\ risk}\)；若 KISS-ICP 质量可靠，取 \(\alpha_k=\alpha^{geo}_k\)，否则标记为状态建模边界，并采用低学习权重的保守回退。  
7. 否则，若 \(d_M(x_k)>\tau_{ood}\)，令 \(g_k=\mathrm{unknown\ OOD}\)；若 LiDAR 前端质量可靠，取 \(\alpha_k=\alpha^{geo}_k\)，否则取 \(\alpha_k=\alpha^{ana}_k(x_k)\)。  
8. 否则，令 \(g_k=\mathrm{in\ distribution}\)，并取 \(\alpha_k=\alpha^{mlp}_k(x_k)\)。  
9. 将 \(\alpha^t_k,\alpha^R_k\) 代入分离权重 SE(3) 插值，得到 \(T^{fuse}_{k-1,k}\)。  
10. 输出 \(T^{fuse}_{k-1,k}\) 和 \(g_k\)。

这一机制构成 DA-OGF。它的核心新意不在于简单叠加 MLP 和 OOD 检测，而在于承认不同风险来源需要不同处理路径：已知可学习退化应由训练过的鲁棒分支处理，LiDAR 几何退化应降低几何权重，持续 gyro bias 应由旋转创新、轻量 bias state 和分离权重共同处理，未知 OOD 应结合 KISS-ICP 质量选择几何或解析回退，动态/振动型 IMU 风险则优先减少对污染导航先验的依赖。

需要指出的是，当前 DA-OGF 仍是一个短窗风险路由融合头，而不是完整的长时状态估计器。为减少对强 LiDAR 前端的无谓扰动，本文加入低风险 `kiss_passthrough` 分支：当帧处于分布内、KISS-ICP 原生/KISS-derived 质量或代理量较好且 LiDAR/导航速度一致时，直接保持 KISS-ICP 增量；若 fitness、inlier ratio、condition number 或 covariance trace 指示几何不可靠，则阻断直通并进入 LiDAR 几何退化保护。只有检测到导航退化、LiDAR 几何退化、持续 gyro bias、高动态风险或未知 OOD 时才介入融合或回退。由于该分支依赖阈值判定，本文仍按记录逐项报告收益和退化，而不把它包装成所有正常片段上的统一提升。

## 2 实验设计

### 2.1 数据集与评价指标

主实验采用 KITTI odometry 中带有真值轨迹的七段道路记录[17]。KITTI 官方平台包含 Velodyne 点云、OXTS GPS/IMU 组合导航信息和 odometry 训练序列真值轨迹，因此适合研究 LiDAR 与导航先验之间的相对可信分配。为避免论文只按编号堆叠结果，本文将这些记录按道路场景和实验角色重新组织：KITTI 00 作为长距离城市环线，用于考察累计漂移和跨区域泛化；KITTI 01 作为高速稀疏结构压力记录，用于考察开阔道路和高动态条件下 KISS-ICP 几何分支的风险；KITTI 02 作为长距离城市/郊区路线，用于扩展训练和测试分布；KITTI 04 作为短低速城市记录，用于检验样本数较少时的局部一致性；KITTI 05 作为城市转弯与交叉口运动记录，用于考察运动模式变化和局部几何变化；KITTI 06 作为场景迁移压力记录；KITTI 07 作为低速城市短路段。上述角色是评估叙事和留一协议中的功能划分，不等同于真实退化标签。短段协议使用每条记录前 500 帧；对于 KITTI 04，因真值长度较短，使用其可用 271 帧。学习分支采用固定 seven-fold leave-one-record-out（LORO）训练/测试划分。full protocol 目前仍作为四段长序列边界实验，使用 KITTI 00/05 的 2000 帧前缀和 KITTI 06/07 的完整 1101 帧序列，用于检验短窗融合策略能否扩展到更长轨迹；01/02/04 的 full protocol 将作为后续扩展。外部验证采用 Hilti 2021 Run2 rosbag 的 300 帧前缀[25]，仅作为非道路 OOD 压力测试。KITTI 使用基于 Umeyama 对齐的绝对轨迹误差（absolute trajectory error, ATE）作为主要指标[23]，Hilti 外部验证使用 ATE(SE3, 无尺度对齐)，避免外部场景中尺度对齐掩盖真实误差。

导航退化主题进一步由三类证据支撑。第一，本文直接模拟速度噪声、角速度零偏和 GPS/OXTS 速度中断，用于构造可复现、可控的导航先验退化。第二，代码补充读取 KITTI OXTS 的位置精度、速度精度、卫星数和导航状态字段，并生成 `outputs/scene_profiles_short.json` 与 `outputs/tables/short/table_scene_profiles.tex`，用于描述 500 帧前缀内的导航质量；当前七段前缀抽样的 OXTS 字段均显示为 nominal，因此这些字段主要用于说明数据条件，而不是证明某一记录存在真实导航故障。第三，新增 LiDAR 人为退化接口，可通过随机点丢失模拟雨雾回波缺失，通过径向噪声模拟测距质量下降，通过点云平面化或横向压缩模拟大面积平面、长直走廊和结构约束不足。需要说明的是，KITTI OXTS 不提供原始 GNSS 伪距和多路径标签，因此本文不直接声称某条记录存在确定多路径；多路径、遮挡和组合导航不稳定被归入“导航先验质量退化”的动机，并通过可控噪声、偏置和 dropout 实验验证方法边界。

为提升实验可信度，本文采用以下约束。

1. 所有主线方法共享同一 KISS-ICP LiDAR 增量缓存、同一 OXTS/IMU 先验、同一融合接口和同一评价脚本。
2. MLP 和 DA-OGF 采用固定 LORO 协议，测试道路记录不参与训练。
3. 已报告数值表中的退化实验以 OXTS 信号退化为主，LiDAR 点云保持不变，因此 KISS-ICP LiDAR 分支可作为退化无关锚点；新增 LiDAR 人为退化接口用于扩展几何退化分析，避免在无真实雨雾/走廊标签的数据上过度声称。
4. 导航容错基线、路由质量表和 DA-OGF 消融均使用同一退化网格；LiDAR 几何退化实验单独报告，并在点云输入 KISS-ICP 前施加 dropout、range noise 和平面化退化。
5. 学习型方法补充 3 个随机初始化种子的稳定性统计，报告 mean±std，避免单一 seed 造成偶然结论。
6. 结果表格由统一脚本自动生成，并在可复现性说明中记录数据来源、参数网格和输出对应关系。

### 2.2 对比方法

对比方法包括 OXTS/IMU Only、KISS-ICP LiDAR、KISS-DAOGF/Analytical、KISS-DAOGF/EKF、KISS-DAOGF/Clean MLP、KISS-DAOGF/Robust MLP、KISS-DAOGF/OOD-Guarded MLP 和完整 KISS-DAOGF。所有使用点云的主线结果均以 KISS-ICP 作为 LiDAR 前端，区别只在于融合头如何分配 OXTS/IMU 与 KISS-ICP 的信任权重。这样设计的目的不是把 DA-OGF 与 KISS-ICP 对立起来，而是在相同传感器和更强点云前端条件下回答：KISS-ICP 已经很强时，退化感知和 OOD 保护融合是否还能带来更稳的结果，以及在哪些退化场景下应该使用 MLP 或几何回退。

## 3 结果与分析

### 3.1 KISS-ICP 主线融合结果

表 1 给出 KITTI 七段 500 帧短协议下的 KISS-ICP + DA-OGF 主结果，列名为 KITTI 序列编号，其道路角色已在 2.1 节说明。所有使用点云的行均采用 KISS-ICP 作为 LiDAR 前端，因此该表回答的是同一 LiDAR 运动估计条件下，不同融合头如何分配 OXTS/IMU 与 KISS-ICP 的权重。加入高速稀疏结构记录和长距离城市/郊区记录后，KISS-ICP LiDAR 的七段平均 ATE 为 0.83 m，OXTS/IMU Only 为 1.07 m，KISS-DAOGF 为 0.63 m。更重要的是，KISS-ICP 在高速稀疏结构记录上的 ATE 为 2.63 m，而 KISS-DAOGF 降至 1.62 m；在场景迁移压力记录上，KISS-ICP 为 1.72 m，KISS-DAOGF 降至 0.93 m。接入 KISS-derived registration RMSE、fitness 和 inlier ratio 后，旧的平移不一致代理量下可触发的低风险直通在本轮短协议中被收紧为 0；系统不再把这些帧盲目直通给 KISS，而是通过 navigation/geometry/gyro-bias guard 保护质量可疑的几何分支。该结果说明风险路由不仅改善平均误差，也降低了干净短段中的最坏误差。

因此，表 1 的研究意义不应理解为“在所有干净短段上替代 KISS-ICP”。如果目标仅是在 00、05、07 这类 KISS-ICP 已经很稳定的短段上取得最低 ATE，直接采用 KISS-ICP 更合适；这也是本文将 KISS-ICP 固定为强前端的原因。本文真正研究的问题是固定单分支方法无法回答的部署问题：当 LiDAR 几何、OXTS/IMU 导航先验和学习型融合模型的可信度随场景变化时，系统如何判断何时保持几何分支、何时引入导航/学习分支、何时进入受保护回退。换言之，DA-OGF 的价值在于风险识别、分支选择和失败保护，而不是在每个正常道路片段上强行压过强 LiDAR 前端。

表1  KISS-ICP + DA-OGF 七段主线结果（ATE(Sim3)/m）  
Tab.1  Seven-record main KISS-ICP + DA-OGF results (ATE(Sim3)/m)

```{=latex}
\begin{table}[htbp]
\centering
\caption{Primary KISS-ICP + DA-OGF evaluation over KITTI records. Road-scene roles are defined in the text; the LiDAR frontend is KISS-ICP for all rows that use point clouds. ATE(Sim3) in metres.}
\label{tab:kiss_daogf_main}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
\textbf{Method} & \textbf{00} & \textbf{01} & \textbf{02} & \textbf{04} & \textbf{05} & \textbf{06} & \textbf{07} & \textbf{Mean} \\
\midrule
  OXTS/IMU Only & 1.01 & 1.59 & 1.60 & 0.20 & 0.79 & 1.44 & 0.86 & 1.07 \\
  KISS-ICP LiDAR & 0.45 & 2.63 & 0.41 & 0.20 & 0.22 & 1.72 & 0.16 & 0.83 \\
  KISS-DAOGF/Analytical & 0.56 & 1.65 & 0.92 & 0.14 & 0.42 & 1.27 & 0.46 & 0.77 \\
  KISS-DAOGF/EKF & 1.00 & 1.49 & 1.46 & 0.21 & 0.78 & 1.46 & 0.86 & 1.04 \\
  KISS-DAOGF/Clean MLP & 0.44 & 2.62 & 0.48 & 0.17 & 0.30 & 1.17 & 0.32 & 0.79 \\
  KISS-DAOGF/Robust MLP & 0.43 & 2.63 & 0.44 & 0.17 & 0.32 & 1.50 & 0.28 & 0.82 \\
  KISS-DAOGF/OOD-Guarded MLP & 0.43 & 1.65 & 0.44 & 0.17 & 0.32 & 1.16 & 0.29 & 0.64 \\
  KISS-DAOGF & 0.54 & 1.62 & 0.45 & 0.26 & 0.36 & 0.93 & 0.27 & 0.63 \\
\bottomrule
\end{tabular}
}
\end{table}
```

从表 1 也可见，DA-OGF 并非在所有短段上都优于单独 KISS-ICP：在长距离城市环线、短低速城市、城市转弯/交叉口和低速城市短路段中，KISS-ICP LiDAR 的 ATE 仍低于 DA-OGF。这一负结果并不削弱本文的问题设定，反而给出了方法边界：当几何前端已经非常稳定时，额外融合头应尽量少扰动强几何输出；当前 DA-OGF 的主要证据应解释为“在压力段和退化条件下避免失败”，而不是“所有干净短段上统一提升”。与 OOD-guarded MLP 相比，完整 KISS-DAOGF 在高速稀疏结构记录上相近，在场景迁移压力记录上更优，但在城市转弯/交叉口短段上略差，说明只做 Mahalanobis 回退已经是强基线，而少扰动阈值仍需进一步标定。本文的研究意义在于给强前端增加可解释的风险保护层：正常几何充分时承认 KISS-ICP 是更优选择，几何、导航或学习分支出现风险时则通过路由机制避免错误信任。

由于 Sim(3) 对齐可能掩盖尺度漂移，表 2 进一步给出七段短协议下的平均 ATE(SE3)、KITTI RPE 和 Sim(3) 尺度。KISS-DAOGF 的 ATE(SE3) 为 0.73 m，低于 KISS-ICP LiDAR 的 0.99 m；其 RPE_t 为 2.01%，与 KISS-ICP LiDAR 的 1.89% 接近。Sim(3) 尺度接近 1，说明主结果并非依赖异常尺度校正得到。

表2  短段协议下的平均定位指标  
Tab.2  Mean localization metrics under the short protocol

```{=latex}
\begin{center}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.05}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\hline
方法 & ATE(Sim3)/m & ATE(SE3)/m & RPE\_t/\% & RPE\_r/(deg/100m) & Scale \\
\hline
OXTS/IMU Only & 1.07 & 1.13 & 4.20 & 1.61 & 0.999 \\
KISS-ICP LiDAR & 0.83 & 0.99 & 1.89 & 0.75 & 0.997 \\
KISS-DAOGF/Analytical & 0.77 & 0.85 & 2.85 & 1.05 & 0.998 \\
KISS-DAOGF/EKF & 1.04 & 1.10 & 4.09 & 1.60 & 0.999 \\
KISS-DAOGF/Clean MLP & 0.79 & 0.89 & 2.07 & 0.92 & 0.999 \\
KISS-DAOGF/Robust MLP & 0.82 & 0.93 & 1.92 & 0.89 & 1.000 \\
KISS-DAOGF/OOD-Guarded MLP & 0.64 & 0.71 & 2.24 & 0.96 & 1.000 \\
KISS-DAOGF & 0.63 & 0.73 & 2.01 & 0.85 & 0.998 \\
\hline
\end{tabular}%
}
\end{center}
```

为检验短段结果能否推广到更长轨迹，表 3 给出 full protocol 的干净数据结果。该结果暴露了当前方法的边界：KISS-ICP LiDAR 的四段平均 ATE 为 2.76 m，而 KISS-DAOGF 为 2.82 m，二者接近但 DA-OGF 未在长序列平均上超越强 LiDAR 前端本身。分项来看，KISS-DAOGF 在场景迁移压力记录中由 4.80 m 降至 2.50 m，但在城市转弯/交叉口长序列中升至 5.42 m，说明短窗风险路由仍缺少长时状态一致性约束。

因此，表 3 的研究意义不是把 2.82 m 包装成优于 2.76 m，而是给出 DA-OGF 的介入边界：在干净长序列且 KISS-ICP 几何约束稳定时，系统应尽量保持强 LiDAR 前端，甚至直接采用 KISS-ICP；在场景迁移压力、GPS/OXTS dropout、持续 gyro bias 或 LiDAR 几何退化导致单一分支可信度下降时，才需要 DA-OGF 判断何时融合、何时回退、何时少扰动几何输出。换言之，本文研究的是强前端之上的风险保护机制，而不是新的完整长时 SLAM 后端。这个负结果反而使方法定位更清楚：当前版本能提供短窗风险路由和退化保护；接入 KISS-derived registration quality 后，短段场景迁移压力记录降至 0.93 m，但若要覆盖长序列平均最优，仍需要进一步标定少扰动触发条件、导出更完整的 KISS-ICP 原生质量字段并进行阈值标定，以及加入更严格的长时状态约束。

表3  full protocol 下的 KISS-ICP + DA-OGF 干净数据结果（ATE(Sim3)/m）  
Tab.3  Clean full-protocol results of KISS-ICP + DA-OGF (ATE(Sim3)/m)

| 方法 | 长距离城市环线 | 城市转弯/交叉口 | 场景迁移压力 | 低速城市短路段 | 平均 |
|---|---:|---:|---:|---:|---:|
| OXTS/IMU Only | 6.21 | 5.12 | 3.08 | 1.06 | 3.87 |
| KISS-ICP LiDAR | 2.41 | 3.21 | 4.80 | 0.62 | 2.76 |
| KISS-DAOGF/Analytical | 3.73 | 3.91 | 3.08 | 0.63 | 2.84 |
| KISS-DAOGF/EKF | 6.14 | 5.45 | 3.32 | 1.10 | 4.00 |
| KISS-DAOGF/Clean MLP | 5.17 | 3.44 | 4.05 | 1.04 | 3.43 |
| KISS-DAOGF/Robust MLP | 7.43 | 3.56 | 4.38 | 0.82 | 4.05 |
| KISS-DAOGF/OOD-Guarded MLP | 5.49 | 3.59 | 3.82 | 0.92 | 3.46 |
| KISS-DAOGF | 2.58 | 5.42 | 2.50 | 0.78 | 2.82 |

### 3.2 退化场景结果

表 4 给出七段短协议下三类 OXTS/IMU 退化的平均结果。由于本表只退化导航先验、不改变点云，KISS-ICP LiDAR 的平均 ATE 保持 0.83 m，可作为同传感器 LiDAR 锚点。速度噪声下，KISS-DAOGF 稳定在 0.63--0.65 m，说明小幅速度扰动不会触发灾难性回退。角速度零偏实验给出了更细的边界：当 b=0.01 rad/s 时，KISS-DAOGF 的平均 ATE 为 3.11 m，高于 Robust MLP 的 1.74 m，说明轻量 gyro-bias guard 对轻微、短时或与高速动态混杂的偏置仍可能误判；当 b=0.05 rad/s 和 b=0.10 rad/s 时，Robust MLP 分别退化到 5.87 m 和 11.84 m，而 KISS-DAOGF 为 2.97 m 和 5.70 m，表明持续旋转创新足够明显时，几何回退和分离权重能降低学习分支的严重失效，但仍不能完全消除偏置带来的漂移。GPS/OXTS dropout 结果也不能被包装成单调优势：30s/5s、30s/10s 和 30s/20s 下 KISS-DAOGF 分别为 1.40 m、1.75 m 和 2.12 m，均高于 Robust MLP 的 0.75 m、0.67 m 和 0.71 m。这说明已知 dropout 分支并不等于 oracle；即使 dropout 帧能够被正确识别，当前短窗融合头仍缺少 episode 级状态约束和长时一致性建模。

表4  KISS-ICP + DA-OGF 退化实验（七段短协议平均 ATE(Sim3)/m）  
Tab.4  Degradation evaluation of KISS-ICP + DA-OGF (mean ATE(Sim3)/m)

| 退化类型 | 强度 | KISS-ICP LiDAR | Robust MLP | KISS-DAOGF |
|---|---|---:|---:|---:|
| Velocity Noise | Clean | 0.83 | 0.82 | 0.63 |
| Velocity Noise | $\sigma=0.01$ m/s | 0.83 | 0.82 | 0.63 |
| Velocity Noise | $\sigma=0.05$ m/s | 0.83 | 0.82 | 0.65 |
| Velocity Noise | $\sigma=0.10$ m/s | 0.83 | 0.83 | 0.64 |
| Gyro Bias | Clean | 0.83 | 0.82 | 0.63 |
| Gyro Bias | b=0.01 rad/s | 0.83 | 1.74 | 3.11 |
| Gyro Bias | b=0.05 rad/s | 0.83 | 5.87 | 2.97 |
| Gyro Bias | b=0.10 rad/s | 0.83 | 11.84 | 5.70 |
| GPS Dropout | Clean | 0.83 | 0.82 | 0.63 |
| GPS Dropout | 30s/5s | 0.83 | 0.75 | 1.40 |
| GPS Dropout | 30s/10s | 0.83 | 0.67 | 1.75 |
| GPS Dropout | 30s/20s | 0.83 | 0.71 | 2.12 |

表 4 和图 2 回答了“为什么要使用我们的方法”而不是“为什么永远不用 MLP 或 KISS-ICP”：在分布内、速度噪声和部分已训练 dropout 场景中，MLP/Robust MLP 可以是更低误差的选择；在中强 gyro bias 或高速稀疏结构压力下，单一学习分支或单一几何分支都可能失效，系统需要根据退化类型选择分支。DA-OGF 的优势因此应表述为风险保护和分支选择：它在七段干净短协议中将最坏 ATE 从 KISS-ICP 的 2.63 m 降至 1.62 m，并在退化网格中把 ATE(Sim3)>2.0 m 的失效率控制在 15.5%，低于 Robust MLP 的 29.8%，但略高于 KISS-ICP LiDAR 的 14.3%。同时，风险摘要也暴露了当前方法的严重尾部边界：KISS-DAOGF 在强 GPS/OXTS dropout 下的最坏 ATE 为 33.71 m，高于 KISS-ICP 的最坏 2.63 m。结合表 7 的 episode 级诊断可见，该尾部失败并不是因为已知 dropout 被错路由到普通 MLP 或解析回退，而是因为长时间导航中断叠加高速稀疏几何后，短窗融合头缺少更强的状态约束和几何质量判别。因此，后续重点应从“是否识别 dropout”推进到“识别后如何结合持续时长、更完整的 KISS-ICP 原生质量字段、完整 IMU 预积分或因子图状态估计来限制轨迹漂移”。

![](assets/fig_kiss_daogf_degradation-1.png)

图2  KISS-ICP + DA-OGF 在可控导航退化下的表现  
Fig.2  KISS-ICP + DA-OGF under controlled navigation degradation

### 3.3 可控 LiDAR 退化、门控质量与统计稳定性

为避免 LiDAR 退化只停留在概念描述，本文进一步在点云输入 KISS-ICP 之前施加可控退化，包括随机点丢失模拟雨雾回波缺失、径向测距噪声模拟观测质量下降，以及平面化模拟大面积平面或垂向结构不足。需要说明的是，表 5 仍作为 00/05/06/07 四段角色记录上的点云重跑补充实验，而非七段主线结论；原因是该实验需要对每个 LiDAR 退化强度重新运行 KISS-ICP，计算成本明显高于导航先验退化。表 5 显示，在 dropout 30%、dropout 60% 和 0.05 m 径向噪声下，KISS-ICP 本身已经较稳定，KISS-DAOGF 保持 0.49--0.53 m 的平均 ATE；因此这些轻中度人工退化更适合说明接口可复现和融合稳定性，而不足以证明真实雨雾条件下的完整鲁棒性。在平面化退化下，KISS-ICP 平均 ATE 从 0.64 m 增至 1.03 m，KISS-DAOGF 为 0.91 m，说明风险融合可以部分缓解几何退化，但不能替代更强的几何退化建模。由于 gyro-bias guard 会在部分帧转向几何分支，正文表 5 只报告总体 DA protected 比例；补充输出中另行记录 geometry guard 与 gyro-bias guard 的比例，以避免把所有受保护路由都解释为 LiDAR 几何退化。当前七段短协议 KISS-ICP cache 已导出 KISS-derived registration RMSE、fitness 和 inlier ratio，并用于主线 DA-OGF 路由；但表 5 的四段 LiDAR 人为退化补充尚未按该质量导出链路完整重跑，因此仍应解释为点云退化接口和边界验证，而不是最终质量阈值结论。更极端的 corridor-like lateral compression 会使 KISS 和 DA-OGF 同时严重失效，因此仅作为可选压力测试，不纳入主表。

表5  可控 LiDAR 退化实验（四段道路平均 ATE(Sim3)/m）  
Tab.5  Controlled LiDAR degradation evaluation (mean ATE(Sim3)/m)

| LiDAR 条件 | KISS-ICP | Clean MLP | Robust MLP | KISS-DAOGF | DA protected/% |
|---|---:|---:|---:|---:|---:|
| Clean | 0.64 | 0.62 | 0.63 | 0.49 | 27.2 |
| Dropout 30% | 0.64 | 0.63 | 0.63 | 0.49 | 26.9 |
| Dropout 60% | 0.63 | 0.65 | 0.67 | 0.53 | 27.1 |
| Range noise 0.05 m | 0.63 | 0.61 | 0.63 | 0.49 | 27.5 |
| Planar z 0.02 m | 1.03 | 0.83 | 0.84 | 0.91 | 33.0 |

表 6 给出七段短协议下的路由质量诊断。GPS/OXTS dropout 的已知退化召回率为 100.0%，且 dropout 帧误回退到解析分支的比例为 0.0%，说明 episode guard 能避免已知导航退化被普通 OOD fallback 错误处理。修正统计口径后，gyro-bias guard 也被计入“离开 MLP 的保护分支”，因此 Clean 和 Velocity Noise 的 non-dropout protected 比例分别为 31.7% 和 31.8%，Gyro Bias 场景升至 68.7%。该结果说明 gyro-bias guard 在角速度零偏压力下会主动接管大量帧，而不是被误计为 MLP；同时也表明当前路由较保守，后续需要用真实退化数据进一步标定阈值。

表6  KISS-DAOGF 路由质量诊断  
Tab.6  Route-quality diagnosis of KISS-DAOGF

```{=latex}
\begin{center}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrr@{}}
\toprule
\textbf{Scenario} & \textbf{Frames} & \textbf{Dropout recall \%} & \textbf{Dropout misfallback \%} & \textbf{Non-dropout protected \%} & \textbf{Overall protected \%} \\
\midrule
  Clean & 3264 & 0.0 & 0.0 & 31.7 & 31.7 \\
  Velocity Noise & 13056 & 0.0 & 0.0 & 31.8 & 31.8 \\
  Gyro Bias & 13056 & 0.0 & 0.0 & 68.7 & 68.7 \\
  GPS Dropout & 13056 & 100.0 & 0.0 & 22.6 & 19.2 \\
\bottomrule
\end{tabular}
}
\end{center}
```

表 7 进一步把帧级 dropout 召回扩展为连续片段级统计。七段短协议的 GPS/OXTS dropout 实验中共形成 328 个连续 dropout episode、1996 个 dropout 帧；所有 dropout 帧均被路由到 known-dropout 分支，episode recall 也为 100.0%，最大连续误路由帧数为 0。该结果说明 episode guard 的作用不是让学习分支在所有场景中取得最低 ATE，而是保证已知导航中断片段不会被普通 OOD fallback 或 clean MLP 错误接管。它也解释了强 dropout 尾部误差的真实来源：路由层已识别风险，但当前短窗融合和状态模型仍不足以在高速稀疏结构下完全抑制长时间中断造成的漂移。

表7  GPS/OXTS dropout episode 保护诊断  
Tab.7  GPS/OXTS dropout episode guard diagnosis

```{=latex}
\begin{table}[htbp]
\centering
\caption{Dropout episode guard summary for DA-OGF. Episodes are contiguous GPS/OXTS dropout intervals; a fully guarded episode routes every dropout frame to the known-dropout branch.}
\label{tab:dropout_episode_guard}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
\textbf{Scenario} & \textbf{Episodes} & \textbf{Dropout frames} & \textbf{Mean length} & \textbf{Frame recall \%} & \textbf{Episode recall \%} & \textbf{Misfallback \%} & \textbf{Max wrong-run} \\
\midrule
  GPS Dropout & 328 & 1996 & 6.1 & 100.0 & 100.0 & 0.0 & 0 \\
\bottomrule
\end{tabular}
}
\end{table}
```

为避免只报告最终误差，本文进一步把路由输出与可控退化标签进行对照，报告 precision、recall、F1 和混淆矩阵。该分析用于诊断分支选择是否符合预期，不应被解释为完整通用退化检测器评测。表 8 显示，GPS/OXTS dropout 的 F1 为 100.0%，gyro bias 的 F1 为 66.8%；velocity noise 的 F1 为 0.0%，原因是当前路由将小幅速度噪声视为可由分布内融合吸收的扰动，而不是需要单独回退的退化类别。因此该指标不应被解释为速度噪声失效，而是说明 DA-OGF 当前只显式检测会改变分支选择的退化。由于本组可控标签没有单独构造未知 OOD、navigation dynamic 和 LiDAR geometry degraded 正样本，表中相应类别仅作占位诊断，OOD AUROC 不强行报告；外部 Hilti 验证则作为非道路 OOD 压力测试单独讨论。

表8  DA-OGF 路由标签 precision、recall 和 F1  
Tab.8  Precision, recall, and F1 of DA-OGF route labels

```{=latex}
\begin{center}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
\textbf{Class} & \textbf{Support} & \textbf{Precision \%} & \textbf{Recall \%} & \textbf{F1 \%} \\
\midrule
  clean & 20852 & 62.0 & 66.9 & 64.4 \\
  velocity\_noise & 9792 & 0.0 & 0.0 & 0.0 \\
  gyro\_bias & 9792 & 59.6 & 76.0 & 66.8 \\
  navigation\_dropout & 1996 & 100.0 & 100.0 & 100.0 \\
  unknown\_ood & 0 & 0.0 & 0.0 & 0.0 \\
  navigation\_dynamic & 0 & 0.0 & 0.0 & 0.0 \\
  lidar\_geometry\_degraded & 0 & 0.0 & 0.0 & 0.0 \\
\bottomrule
\end{tabular}
}
\end{center}
```

表 9 给出混淆矩阵。行表示可控退化真值，列表示路由判断；为避免表格过宽，表中将 velocity noise、gyro bias、navigation dropout、unknown OOD、navigation dynamic 和 LiDAR geometry degraded 分别缩写为 vel、gyro、dropout、ood、dynamic 和 lidar-deg。clean 和 velocity noise 中部分帧被判为 gyro_bias、unknown OOD 或 navigation dynamic，反映了短窗旋转创新与高动态阈值的保守性；这为后续引入真实退化数据和更细粒度阈值标定提供了依据。由于 unknown OOD 和 navigation dynamic 在该可控退化网格中没有独立正样本，正文结论不依赖这两类的 F1 数值。

表9  DA-OGF 路由标签混淆矩阵  
Tab.9  Confusion matrix of DA-OGF route labels

```{=latex}
\begin{center}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
\textbf{Truth / Pred.} & \textbf{clean} & \textbf{vel} & \textbf{gyro} & \textbf{dropout} & \textbf{ood} & \textbf{dynamic} & \textbf{lidar-deg} \\
\midrule
  clean & 13955 & 0 & 3491 & 0 & 2855 & 500 & 51 \\
  vel & 6681 & 0 & 1557 & 0 & 1263 & 291 & 0 \\
  gyro & 1854 & 0 & 7438 & 0 & 429 & 71 & 0 \\
  dropout & 0 & 0 & 0 & 1996 & 0 & 0 & 0 \\
  ood & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
  dynamic & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
  lidar-deg & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
\bottomrule
\end{tabular}
}
\end{center}
```

随机种子稳定性实验使用 3 个 MLP 初始化种子，并保持 KISS-ICP 前端、LORO 划分和退化配置不变。当前补充表仍基于 00/05/06/07 四段角色记录：KISS-DAOGF 的 overall ATE 为 \(0.52\pm0.18\) m；其中场景迁移压力记录为 \(0.60\pm0.13\) m，说明完整 DA-OGF 相比裸 MLP 在主要场景迁移压力段上更稳定。Clean MLP 的 overall 为 \(0.51\pm0.22\) m，平均相近但缺少退化/OOD 保护；因此本文在结论中不把 DA-OGF 宣称为所有干净短段上的最低误差模型，而强调其风险可解释性和退化场景保护能力。后续若将 seed-stability 也纳入七段主线，应同步重跑 01/02/04 的补充统计。

### 3.4 前端、预处理和效率边界

预处理消融显示，场景迁移压力记录对点云预处理、运动先验和局部几何质量最敏感。虽然期刊主线已切换到 KISS-ICP，早期预处理消融仍说明一个关键事实：场景迁移压力并不是单纯的 MLP 失败，而是由几何变化、运动先验和前端稳定性共同造成。因此，本文不再把弱点云前端作为主结果，而是采用 KISS-ICP 作为统一 LiDAR 分支，再研究融合头是否能进一步识别风险并分配权重。

KISS-ICP 的作用有两层。第一，它提供更合理的同传感器 LiDAR 前端，使本文不再依赖弱点云处理链条来证明融合收益。第二，它提供可解释的几何回退分支：当 OXTS/IMU 或 MLP 处于风险状态、且 KISS-ICP 原生/KISS-derived 质量或代理量仍可靠时，DA-OGF 可将权重转向 LiDAR。运行效率日志显示，KISS-ICP 约 11 ms/frame，而 DA-OGF 融合头只增加很小的在线开销；但效率不是本文的主要创新证据，因此不将早期含 legacy ICP-only 的 Pareto 图作为正文结果。本文的工程定位是“在强 LiDAR 前端之上增加风险感知融合保护”，而不是重新提出完整实时 LIO 系统。

### 3.5 Hilti 非道路外部验证

为避免结论完全依赖 KITTI 道路场景，本文引入 Hilti Run2 作为非道路外部分布验证。表 10 显示，KITTI 训练得到的 DA-OGF 将 Hilti 帧 100% 判为 OOD，说明门控能够识别非道路场景与 KITTI 训练分布的差异。然而，固定回退到解析融合时，ATE 为 0.65 m，不如几何 LiDAR 分支的 0.38 m。若采用诊断性变体 DA-OGF/Geo，在 OOD 且几何质量可靠时回退到 LiDAR 分支，可恢复到 0.38 m。这一结果不应被理解为完整跨平台泛化已经解决，而是表明高水平系统不仅要判断“是否 OOD”，还应判断“应回退到哪个可信分支”。

需要说明的是，Hilti 结果仅作为困难非道路场景的外部压力测试，而非完整跨数据集 SOTA 比较。本文仅使用 Hilti Run2 的 300 帧前缀，未进行完整多记录统计、精细时间同步重估、全量标定优化和长轨迹闭环处理；同时，Hilti 的室内/半室内运动形态、传感器配置和参考轨迹生成方式均不同于 KITTI OXTS 道路场景。因此，表 10 的作用是检验门控是否能识别训练分布外场景，并揭示固定解析回退的局限，而不是证明方法已经具备充分的跨平台泛化能力。

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

```{=latex}
\newpage
```

表10  Hilti Run2 外部验证结果（300 帧）  
Tab.10  External validation on Hilti Run2 (300 frames)

| 方法 | ATE(SE3)/m | OOD率/% | 说明 |
|---|---:|---:|---|
| Prior | 0.57 | -- | 外部运动先验 |
| LiDAR geometry | 0.38 | -- | 仅使用几何配准 |
| Analytical | 0.65 | -- | 固定解析融合规则 |
| SE(3)-EKF | 0.57 | -- | 滤波式融合 |
| Robust MLP | 0.49 | -- | 退化增强学习融合 |
| DA-OGF | 0.65 | 100.0 | OOD 后固定回退到解析融合 |
| DA-OGF/Geo | 0.38 | 100.0 | OOD 且 ICP 质量可靠时回退几何分支 |

## 4 讨论

### 4.1 相对现有方法的新意

与 LIO-SAM、FAST-LIO2 等高性能 LIO 系统相比，本文不声称在完整 SLAM 精度上超越成熟 scan-to-map 或紧耦合系统，而是关注强 LiDAR 前端之上的轻量融合头鲁棒性和安全边界。工程级 LIO 的价值在于强前端、局部地图和紧耦合优化；本文的价值在于为这些前端之外再增加一层可解释的风险分流：当导航先验退化、LiDAR 几何退化或测试样本分布外时，系统能够说明“为什么不用 MLP”“为什么降低 LiDAR 权重”或“为什么回退到 KISS-ICP 几何分支”。与单独 KISS-ICP 相比，本文不是替代它，而是将它作为同传感器强 LiDAR 分支，并在场景迁移、dropout 和 OOD 条件下判断何时继续信任几何、何时结合导航先验或鲁棒学习分支。与自适应 KF 或故障检测方法相比，DA-OGF 的差异在于不把所有异常统一降权，而是区分已知退化、LiDAR 几何退化、动态状态风险和未知 OOD。与普通 MLP 融合相比，DA-OGF 明确加入可解释回退和路由质量诊断，使学习分支不再是不可诊断的黑箱。

### 4.2 失败边界

本文结果也明确暴露五个边界。第一，full protocol 中 KISS-DAOGF 平均误差为 2.82 m，略高于 KISS-ICP LiDAR 的 2.76 m；尤其城市转弯/交叉口长序列仍会退化，说明当前轻量融合头对长时累计一致性的建模不足，不能替代完整 LIO/SLAM 状态估计。短段少扰动分支可以减少一部分低风险帧的无谓融合；接入 KISS-derived registration quality 后，场景迁移压力记录降至 0.93 m，低于 OOD-guarded MLP 的 1.16 m，但 00/05/07 等几何稳定短段仍低于 KISS-ICP，说明单靠当前质量阈值还不足以稳定判断“何时不介入”；KISS-derived 质量字段已进入路由，但仍需要在更多真实几何退化数据上标定阈值。第二，强 GPS/OXTS dropout 是当前最明显的尾部失败来源：七段退化网格中 KISS-DAOGF 的失效率为 15.5%，低于 Robust MLP 的 29.8%，但略高于 KISS-ICP LiDAR 的 14.3%；在 30s/20s dropout 的高速稀疏结构记录上仍出现 33.71 m 的最坏 ATE，说明已知退化分支还需要持续时长、速度恢复质量和几何可靠性共同约束。第三，gyro-bias state 能缓解中强角速度零偏下的学习分支失效，但在 b=0.01 rad/s 的轻微偏置下会出现误路由或过度修正，说明它仍是轻量旋转创新状态，不等价于完整 IMU 预积分零偏估计；高动态长序列仍需要更严格的状态模型。第四，Hilti 非道路外部分布中，固定解析回退并非最优，必须根据 KISS-ICP/几何分支质量、几何结构和运动先验可信度选择回退分支。第五，当前质量字段来自配准后最近邻残差和 inlier ratio，而非 KISS-ICP C++ 内部协方差或局部地图退化日志；后续需要导出更完整的原生质量字段，并用真实 LiDAR 退化数据标定阈值。

### 4.3 可复现性说明

本文实验设计尽量降低人工调参和不可复核处理对结果的影响。为便于复核，随文稿保留可复现性说明，覆盖以下要素：

1. 数据协议：KITTI 00/01/02/04/05/06/07 七段短协议、00/05/06/07 full protocol 边界实验、固定 LORO 划分、场景画像统计，以及 Hilti Run2 的 300 帧外部验证前缀。
2. 评价指标：KITTI 使用 ATE(Sim3)，Hilti 使用 ATE(SE3, 无尺度对齐)，并记录每类实验对应的对齐方式。
3. 退化网格：速度噪声、角速度零偏、GPS/OXTS 速度中断和混合退化均使用固定参数网格；LiDAR 退化通过随机点丢失、径向噪声、平面化和可选横向压缩提供可控扩展入口。
4. 方法配置：主线方法共享同一 KISS-ICP LiDAR 前端缓存、同一融合接口和同一评价脚本；学习方法使用固定随机种子和固定 LORO 训练/测试划分；历史弱前端脚本仅保留为消融和兼容入口。
5. 输出对应关系：short/full 主结果表、LiDAR 退化表、消融表、路由质量表、seed-stability 表、Hilti 表和效率补充输出均由统一实验输出生成，便于根据原始 JSON 与表格逐项核对。
6. 质量控制：保留单元测试、文档生成记录和负结果边界，包括高速稀疏结构记录上的强 dropout 尾部失败、full protocol 长时一致性边界、速度噪声显式分类不足和 Hilti 固定回退不足。

投稿时可提供匿名化代码仓库或补充材料，内容包括数据准备说明、运行命令、结果文件和表格生成脚本；录用后可进一步公开完整复现实验包。

## 5 结论

本文提出 DA-OGF，一种面向 KISS-ICP LiDAR 前端与 OXTS/IMU 导航先验的风险感知退化/OOD 保护融合方法。实验表明，在统一 KISS-ICP 点云前端下，七段 500 帧短协议中 KISS-DAOGF 的平均 ATE 为 0.63 m，低于 KISS-ICP LiDAR 的 0.83 m 和 OXTS/IMU Only 的 1.07 m；其干净短段最坏 ATE 为 1.62 m，低于 KISS-ICP 的 2.63 m。该结果应被理解为压力段和退化条件下的风险保护收益，而不是所有干净短段上的统一优势。退化实验进一步说明，分布内、速度噪声和部分已训练 dropout 场景可以使用 MLP/Robust MLP；中强 gyro bias、LiDAR 几何退化或场景迁移压力则需要 DA-OGF 根据旋转创新、分离权重和 KISS-ICP 几何质量进入受保护回退。帧级检测诊断进一步表明，GPS/OXTS dropout recall 为 100.0%，dropout misfallback 为 0.0%；但强 GPS/OXTS dropout 在高速稀疏结构记录上的 33.71 m 尾部失败说明，正确路由仍不能替代长时状态约束。full protocol 的结果同样重要：当前 DA-OGF 仍未在长序列平均上超越 KISS-ICP LiDAR，说明轻量融合头尚不能替代长时状态估计。本文的价值在于把“强 LiDAR 前端”和“风险感知融合头”结合起来，而不是让弱点云前端承担主线结论。未来工作将围绕少扰动阈值标定、dropout episode 级状态约束、完整 IMU 预积分或因子图零偏状态建模、更完整的 KISS-ICP 原生质量导出与标定、LiDAR 真实退化数据验证和跨数据集协议展开。

## 参考文献

[1] BESL P J, MCKAY N D. A method for registration of 3-D shapes[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1992, 14(2): 239-256.

[2] LOW K L. Linear least-squares optimization for point-to-plane ICP surface registration[R]. Chapel Hill: University of North Carolina at Chapel Hill, 2004.

[3] ZHANG J, SINGH S. LOAM: LiDAR odometry and mapping in real-time[C]//Robotics: Science and Systems. 2014.

[4] SHAN T, ENGLOT B. LeGO-LOAM: Lightweight and ground-optimized LiDAR odometry and mapping on variable terrain[C]//IEEE/RSJ International Conference on Intelligent Robots and Systems. 2018: 4758-4765. DOI: 10.1109/IROS.2018.8594299.

[5] WANG H, WANG C, CHEN C L, et al. F-LOAM: Fast LiDAR odometry and mapping[C]//IEEE/RSJ International Conference on Intelligent Robots and Systems. 2021: 4390-4396. DOI: 10.1109/IROS51168.2021.9636655.

[6] SHAN T, ENGLOT B, MEYERS D, et al. LIO-SAM: Tightly-coupled LiDAR inertial odometry via smoothing and mapping[C]//IEEE/RSJ International Conference on Intelligent Robots and Systems. 2020: 5135-5142. DOI: 10.1109/IROS45743.2020.9341176.

[7] XU W, CAI Y, HE D, et al. FAST-LIO2: Fast direct LiDAR-inertial odometry[J]. IEEE Transactions on Robotics, 2022, 38(4): 2053-2073.

[8] MOURIKIS A I, ROUMELIOTIS S I. A multi-state constraint Kalman filter for vision-aided inertial navigation[C]//IEEE International Conference on Robotics and Automation. 2007: 3565-3572. DOI: 10.1109/ROBOT.2007.364024.

[9] FORSTER C, CARLONE L, DELLAERT F, et al. On-manifold preintegration for real-time visual-inertial odometry[J]. IEEE Transactions on Robotics, 2017, 33(1): 1-21.

[10] DELLAERT F. Factor graphs and GTSAM: A hands-on introduction[R]. Atlanta: Georgia Institute of Technology, 2012.

[11] BARFOOT T D. State estimation for robotics[M]. Cambridge: Cambridge University Press, 2017.

[12] ZHAO S, ZHANG H, WANG P, et al. Super Odometry: IMU-centric LiDAR-visual-inertial estimator for challenging environments[J/OL]. arXiv:2104.14938, 2021. DOI: 10.48550/arXiv.2104.14938.

[13] LI Q, ZHUANG Y, HUAI J, et al. A robust data-model dual-driven fusion with uncertainty estimation for LiDAR-IMU localization system[J]. ISPRS Journal of Photogrammetry and Remote Sensing, 2024, 210: 128-140.

[14] LEE J U, WON J H. Adaptive Kalman filter based LiDAR aided GNSS/IMU integrated navigation system for high-speed autonomous vehicles in challenging environments[C]//Proceedings of the 2024 International Technical Meeting of the Institute of Navigation. 2024: 1095-1102. DOI: 10.33012/2024.19536.

[15] WANG S, ZENG Q, SHAO C, et al. Fault detection and interactive multiple models optimization algorithm based on factor graph navigation system[J]. Remote Sensing, 2024, 16(10): 1651.

[16] VIZZO I, GUADAGNINO T, MERSCH B, et al. KISS-ICP: In defense of point-to-point ICP: simple, accurate, and robust registration if done the right way[J]. IEEE Robotics and Automation Letters, 2023, 8(2): 1029-1036. DOI: 10.1109/LRA.2023.3236571.

[17] GEIGER A, LENZ P, URTASUN R. Are we ready for autonomous driving? The KITTI vision benchmark suite[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2012: 3354-3361. DOI: 10.1109/CVPR.2012.6248074.

[18] CAESAR H, BANKITI V, LANG A H, et al. nuScenes: A multimodal dataset for autonomous driving[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2020: 11621-11631.

[19] SUN P, KRETZSCHMAR H, DOTIWALLA X, et al. Scalability in perception for autonomous driving: Waymo Open Dataset[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2020: 2446-2454.

[20] CAMPOS C, ELVIRA R, GOMEZ RODRIGUEZ J J, et al. ORB-SLAM3: An accurate open-source library for visual, visual-inertial, and multimap SLAM[J]. IEEE Transactions on Robotics, 2021, 37(6): 1874-1890.

[21] KIM G, KIM A. Scan Context: Egocentric spatial descriptor for place recognition within 3D point cloud map[C]//IEEE/RSJ International Conference on Intelligent Robots and Systems. 2018: 4802-4809. DOI: 10.1109/IROS.2018.8593953.

[22] CHEN Y, MEDIONI G. Object modelling by registration of multiple range images[J]. Image and Vision Computing, 1992, 10(3): 145-155.

[23] UMEYAMA S. Least-squares estimation of transformation parameters between two point patterns[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1991, 13(4): 376-380.

[24] GENEVA P, ECKENHOFF K, LEE W, et al. OpenVINS: A research platform for visual-inertial estimation[C]//IEEE International Conference on Robotics and Automation. 2020: 4666-4672. DOI: 10.1109/ICRA40945.2020.9196524.

[25] HELMBERGER M, MORIN K, BERNER B, et al. The Hilti SLAM Challenge Dataset[J]. IEEE Robotics and Automation Letters, 2022, 7(3): 7518-7525. DOI: 10.1109/LRA.2022.3183759.
