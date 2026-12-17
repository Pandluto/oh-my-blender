# 局部扫描观察窗

在画面局部切换线框、热成像和扫描视图。

受管 ID 为 `pandluto/inspection-boxes`，原短名为 `inspection_boxes`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

示例只用一张底图。要做热成像或线框，请先准备对应的通道数据。用 `strict_buffers=True` 检查缺失通道。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/inspection-boxes').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
box = pack.BoxSpec(1, 'scan', 80, 32, 160, 116)
image = pack.compose_inspection_boxes(image, [box], grain_strength=0)
print(image.shape, float(image.min()), float(image.max()))
```

## 可调用的函数

- 叠放局部观察窗 `compose_inspection_boxes`
- 信息通道材质 `ensure_info_pass_material`
- 细节通道材质 `ensure_detail_pass_material`
