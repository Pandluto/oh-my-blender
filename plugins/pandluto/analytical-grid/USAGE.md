# 测绘网格与数据标注

绘制刻度与等高线，标出物体的结构和观测位置。

受管 ID 为 `pandluto/analytical-grid`，原短名为 `analytical_grid`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

示例把网格画进现有数组，函数原地修改像素。把 `reveal` 从 0 逐帧推到 1 可以横向展开网格。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/analytical-grid').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
pack.render_ortho_local_grid(image, (24, 18, 296, 162), cell=16, reveal=0.8)
print(image.shape, float(image.min()), float(image.max()))
```

## 可调用的函数

- 正交刻度网格 `render_ortho_local_grid`
- 地形等高线 `build_topo_contour_field`
- 镂空圆形锚点 `draw_negative_disc_anchor`
- 线框山脊 `draw_wireframe_ridge`
- 透视立方体 `draw_wireframe_cube`
- 数据节点引线 `draw_fui_node_callouts`
