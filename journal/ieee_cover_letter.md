# IEEE Cover Letter Draft

Dear Editor,

We submit the manuscript entitled **"Risk-Aware LiDAR-OXTS/IMU Fusion for Robust Urban Localization under Degradation"** for consideration in an IEEE journal in the intelligent vehicles, robotics, sensors, or navigation area.

This work studies lightweight risk-aware fusion on top of a KISS-ICP LiDAR frontend. The proposed DA-OGF method distinguishes known navigation-prior degradation, LiDAR geometric degradation, persistent gyro-bias risk, dynamic IMU risk, and unknown out-of-distribution frames. Instead of claiming to replace full LiDAR-inertial odometry or SLAM systems, the manuscript focuses on when a fusion head should trust a learned branch, when it should preserve the strong LiDAR frontend, and when it should fall back to an interpretable protected branch.

The main contributions are:

1. A degradation-aware and OOD-guarded routing strategy for LiDAR-OXTS/IMU fusion under a shared KISS-ICP frontend.
2. A split translation/rotation trust-allocation mechanism with lightweight gyro-bias protection.
3. A robustness evaluation that reports not only mean ATE but also worst-case ATE, failure rate, known-dropout recall, protected-route rate, full-protocol boundaries, and external OOD pressure testing.
4. A reproducibility package with fixed data protocols, scripts, compact output files, generated tables, tests, and explicit negative-result reporting.

The manuscript has not been submitted elsewhere and has not been published in the same or substantially similar form. Public datasets are used according to their original terms; raw datasets are not redistributed. An anonymous code and output package can be provided for peer review.

Sincerely,

Liao Shengcan  
School of Surveying and Mapping, Wuhan University  
Wuhan 430000, China  
Email: 2323884430@qq.com
