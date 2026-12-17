# 光谱摄影棚与焦散布光

搭建明亮棚景，叠加色散和精细准星。

受管 ID 为 `pandluto/chromatic-studio`，原短名为 `chromatic_studio`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

示例在数组上绘制准星。搭建实际摄影棚时再调用场景函数，颜色和坐标按当前分辨率设置。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/chromatic-studio').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
image = pack.draw_precision_1px_punct(image, crosshair_xy=(160, 90), arm=33, color=(1, 1, 1))
print(image.shape, float(image.min()), float(image.max()))
```

## 可调用的函数

- 高调焦散摄影棚 `setup_highkey_caustic_studio`
- 单轴色散 `create_single_axis_spectrum`
- 摩尔纹菱形条 `create_moire_diamond_bar`
- 透明叠片阵列 `create_acetate_slice_array`
- 地面焦散 `apply_floor_caustic_wash`
- 像素准星 `draw_precision_1px_punct`
