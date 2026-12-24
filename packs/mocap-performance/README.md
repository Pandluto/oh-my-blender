# `mocap-performance` · 动捕、面捕与双人复杂交互算法包

本目录是 [动捕、面捕与双人复杂交互三栏工程经验](../../docs/studies/mocap-performance/README.md) 的**配套纯 NumPy 算法包**（完全脱敏、零 `bpy` 依赖、零私有资产、独立可测试，不修改 `oh-my-blender` 核心 `src/` 目录）。

## 快速运行测试与示例

仅需 **Python 3.10+** 与 **NumPy**（无需 Blender、GPU 或原片素材）：

```sh
cd packs/mocap-performance
python -B -m unittest discover -s tests -v
python -B examples/three_pillar_demo.py
```

如需在外部脚本中以可编辑方式安装：

```sh
pip install -e packs/mocap-performance
```

## 统一坐标与接口约定

所有模块共享同一套约定，与三栏工程文档保持一致：

| 约定项 | 规范 |
| --- | --- |
| **世界坐标** | 右手系，**`+Z` 向上**，单位米（`m`）；默认重力 `(0, 0, -9.8)`，地面为 `floor_z` |
| **相机基** | 三行正交矩阵 `[right, forward, up]`，相机沿 `+forward` 观测；默认 1080p 主点 `(960.0, 540.0)` |
| **屏幕坐标** | 左上角原点，`+x` 向右、`+y` 向下，单位像素（`px`） |
| **角度与时间** | 弧度制，跨 `±π` 取短弧；源帧从 `0` 计，半开区间 `[start, stop)` |
| **缺测语义** | 统一用 `NaN` 占位，严禁静默填 `0` |

## 三栏模块对照表

| 栏目 | 模块 | 核心接口 | 说明 |
| --- | --- | --- | --- |
| **公共底座** | `camera.py` | `basis_from_ypr`, `basis_look_at`, `basis_to_ypr`, `project_points` | `Z-up` 相机姿态与透视投影 |
| **栏一：早期单目动捕** | `mocap_clean.py` | `filter_spikes_mad`, `smooth_speed_adaptive`, `foot_contact_report` | 5 帧 `MAD` 尖跳剔除、按速度自适应滤波（保峰值）、脚底垂直穿地与切向滑移（`footskate`）分离评测 |
| **栏二：动捕与面捕** | `gaze.py` | `eye_frame`, `solve_iris` | 眼眶局部归一化（消除画面滚转）与切向探针单步视线求解 |
| **栏二：动捕与面捕** | `eye_report.py` | `compare` | 双眼/分眼像素误差、`worst_frame` 与连续漏测段 `missing_spans` |
| **栏二：动捕与面捕** | `facial_policy.py` | `eye_policy`, `fit_rigid_anchors` | 双眼睑高分布门控（保护主动眨眼/睁大/单眼表情与 `protected` 段）、Kabsch 刚体配准 |
| **栏二 & 三共用** | `continuity.py` | `qa` | 局部 `MAD` 屏幕尖跳、阶跃、短停与原生 `NaN` 焦距/相机突变诊断 |
| **栏二 & 三共用** | `timeline.py` | `review_timeline` | 按 `cuts` 与 `holds` 剥离重复曝光，独立上报 `hold_issues` 并将候选映回源帧 |
| **栏二 & 三共用** | `meshcheck.py` | `scan` | 固定拓扑按材质检测局部 `jump` 及双口径 `stretch` / `rest_stretch` |
| **栏三：双人复杂交互** | `timing.py` | `NativeClock`, `build_native_clock`, `asymmetric_whip`, `ballistic_decel` | 30→24 拍点时钟与无过冲动作曲线 |
| **栏三：双人复杂交互** | `contact.py` | `segment_closest`, `capsule_clearance`, `elbow_circle_candidates`, `solve_elbow_circle_ik` | 线段/胶囊最近距离、二骨肘圆可行域与 `reachable` / `reach_overflow` 显式上报 |
| **栏三：双人复杂交互** | `elbow_path.py` | `select_elbow_path` | 跨独立拍 `O(NK²)` 动态规划消歧（惩罚无理由换侧，`+inf` 硬禁不可行姿态） |
| **栏三：双人复杂交互** | `secondary.py` | `simulate_chain` | 骨链粒子二次动态代理（`Z-up`、无限质量根、真实子步速度、重复帧冻结、硬切清速、写回后保碰撞） |
| **栏三：双人复杂交互** | `qa.py` | `hand_anchor_report`, `weapon_clearance_report`, `chain_residual_report`, `fight_gate_report` | 握点残差、武器间隙、写回后骨长/穿地/胶囊穿透与严格技术门汇总 |
| **可选附件** | `codec.py` + `codec.hlsli` | `pack`, `unpack` | 12 字节/顶点缓存编解码（21 位 XYZ + 2×16 位八面体法线 + HLSL 解包头） |

## 边界说明

- 本包提供的是**确定性数学求解器与可复核技术门**，不包含神经网络推理权重、特定角色绑定、贴图或渲染器。
- 技术门全过不代表视觉门自动通过；任何真实镜头交付仍须配合原速播放、慢放衔接与未参与调参的留出帧验收。
