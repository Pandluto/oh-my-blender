# 工业数据切片与跑马灯

用单色数据条切开局部画面，也可以搭建金属灯带棚。

受管 ID 为 `pandluto/industrial-slice`，原短名为 `industrial_slice`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

改变 `SliceSpec` 的矩形位置，用 `ascii_blue` 替换 `scan_blue` 可以对照两种切片。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/industrial-slice').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
row = pack.SliceSpec('A1', 'scan_blue', 24, 36, 256, 84)
image = pack.compose_data_slices(image, [row])
print(image.shape, float(image.min()), float(image.max()))
```

## 可调用的函数

- 冷金属灯带棚 `setup_cam_ray_metal_world`
- 精密倒角 `apply_precision_bevel`
- 三维参考线框 `create_3d_wire_frame`
- 单色数据切片 `compose_data_slices`
- 代码跑马灯 `draw_code_marquee_bars`
