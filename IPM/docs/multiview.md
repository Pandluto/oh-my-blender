# 多视角校准与可选底色估计

[返回 IPM](../README.md) · [相机与点深度](../algorithms/ipm_scene/views.py) · [局部匹配](../algorithms/ipm_scene/matching.py) · [表面底色](../algorithms/ipm_scene/surfaces.py) · [复核](../algorithms/ipm_scene/audit.py)

从几张视角或焦距不同的静帧开始，先确定哪些观测属于同一个静止物体。把其中一台相机定为基准，沿主镜头射线求点深度，同时优化其他相机的位置、转角和焦距。结构测量可以到此为止。若要把多幅来源中的外观信息写回模型，再进行底色估计。

依赖 Python 3.10 及以上、NumPy 和 SciPy。下例从仓库根目录运行，无需 Blender 或外部素材。用 `python -I -B IPM/tests/check.py` 复核全部合成测试和参数化规则。

## 例一　校准不同焦距的机位

运行 [calibrate.py](../examples/calibrate.py) 时，先用合成点生成已知的投影，随后给两个副镜头相同的起始焦距。最后八个点只用于复核。例中深度先验来自合成场景，实际可来自已知尺度和粗模。

```python
import numpy as np
from IPM.algorithms.ipm_scene import Camera, fit_views, reprojection_errors, summarize

def camera(x, yaw, fov):
    return Camera.from_yxz((960, 540), [x, 0, 0, yaw, 0, 0, fov])

main = camera(0, 0, 49)
known = [main, camera(.74, 3, 55), camera(-.71, -4, 43)]
rng = np.random.default_rng(17)
world = rng.uniform([-1.4, -.9, -9], [1.4, .9, -5], (40, 3))
uv = np.stack([c.project(world)[0] for c in known], axis=1)
start = [main, camera(.68, 2, 49), camera(-.67, -3, 49)]
fit = fit_views(start, uv[:32], -world[:32, 2], depth_sigma=.15,
                pose_sigma=(.4, .4, .4, 2, 2, 2, .2))
for j in (1, 2):
    c = fit.cameras[j]
    error = summarize(reprojection_errors(c, world[32:], uv[32:, j]))
    print(round(c.fov, 2), error.valid, error.p90)
```

- `from_yxz` 的七项是三维位置、偏航、向下俯角、滚转、垂直视角。角度用度。相机局部 X 向右，Y 向上，朝负 Z 看。像素坐标从左上角起算，向右和向下增加。
- `Camera(size, center, rotation, focal, principal)` 接收宽高、世界坐标、从相机到世界的旋转矩阵、像素焦距和主点。主点默认是宽高的一半。若缓冲按像素中心编号，可显式传入 `((w-1)/2, (h-1)/2)`。只裁切不缩放时用 `camera.cropped(left, top, width, height)`。
- 实拍可先用 `match_patch` 在预计位置附近找对应点。输入灰度图、参考点、初猜位置、尺度倍率和搜索半径。灰度标准差的默认阈值按 0 到 255 设置，归一化图应调整 `min_std`。低对比度、被排除或有相近次峰时结果可为 `None`。窗格等重复件应先核对编号。
- `tracks` 形状为点数 × 机位数 × 2。主镜头观测完整，缺失的副机位观测用一对 `NaN`。每条轨迹至少两次观测，每台机位至少七处且不共线。像素误差尺度 `pixel_sigma` 可广播到点数 × 副机位数。
- `depth` 是主相机的正轴深度，`depth_sigma` 与它同单位。`pose_sigma` 依次给三轴世界平移、三轴局部转角和焦距比自然对数的先验尺度。形状可以是七项，也可以每台副机位一行。
- 先验控制绝对尺度。纯旋转、共面结构和过小基线都可能让焦距与深度难以区分。逐点查看 `fit.parallax_deg`，保留低视差警告。求解收敛本身不能证明几何准确。

## 例二　把底色写回表面

[板面示例](../examples/transfer.py)从两侧观察同一块板，模拟不同光强和相反方向的遮挡。中间点有两份来源，两侧各一份。将回算结果投到第三个视角，在该视角的同一批实体点上比较底色。[对应测试](../tests/test_transfer.py)检查每个点的来源数、有效点数和颜色误差。

1. 对每台相机准备 `Pass(camera, depth, surface, mask, observed, predicted)`。前三个缓冲是高 × 宽的正轴深度、跨视角一致的表面整数编号和可靠性遮罩。表面 0 表示背景，遮罩 0 表示排除，1 表示可信。颜色为高 × 宽 × 3 的浮点线性 RGB。观测与预测必须共用画幅、裁切和曝光约定。
2. `predicted` 是粗模按初始材质和估计光照渲染的画面。对每个采样点的四个相邻像素，先核对表面编号、遮罩和深度，再融合观测与预测的颜色比。分开限制亮度和色度修正，避免极端比值主导。
3. 调用 `bake_points(world, surface, base, views, depth_tolerance=tol)`。输入 N × 3 的顶点或已展开纹素中心、N 个表面编号、N × 3 初始线性底色和来源列表。容差与轴深度同单位。可提供朝外法线抑制背面取样。结果含 `albedo`、`confidence`、`sources`。没有可信来源时保留初始颜色。
4. 将结果写入顶点色或对应纹素，再换角度、换灯渲染。`color_drift` 比较同一批世界点在两张无光照底色图上的线性 RGB 平均绝对差。复核时只需把底色传给 `observed`，可以省略 `predicted`。

这一步需要调用方提供模型、渲染缓冲和遮挡标注。光照估计误差、反射、过曝和运动物体都可能污染底色，无法由此唯一恢复真实材质。

## 怎样解读复核结果

用 `summarize` 同时报出总数、缺测数、中位差、九十分位、最大差和最差点的原始索引。全缺测时统计量为 `None`。若中心射线穿过栏杆空隙而匹配窗口覆盖栏杆，先检查二者是否属于同一层。把这种异常单列出来，保留原统计。

按帧留出检查时，`check_holdout(targets, geometry=..., material=...)` 可查目标是否与任一来源重叠。参与拟合的机位里留出几个点，只能检验这些点的预测。若要检验未见视角，要把整台机位从拟合和取样中一起留出。
