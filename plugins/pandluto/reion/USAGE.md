# 再电离版式

组合双语章卡、点阵星云和折射转场。

受管 ID 为 `pandluto/reion`，原短名为 `reion`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

请在全新的无头 Blender 进程中运行。示例会重置空工程，然后放置一颗四角星。这份独立版使用随代码提供的配色，无需另装试点色板。它与依赖测试色板的迁移试点使用同一 ID，安装前请核对来源。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/reion').module)
import bpy
from blender2dkits import core

if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
    raise RuntimeError('Run only in a fresh headless Blender process')
scene = core.new_scene('star_demo', 1, 30, 640, 360)
star = pack.acid_star_layer('star', (320, 180), size=72)
print(star.name)
```

## 可调用的函数

- 凹面四角星 `acid_star_layer`
- 花瓣十字 `petal_cross_layer`
- 程序化星云 `nebula_plate_layer`
- 双语章节卡 `editorial_chapter_card`
- 透视代码墙 `perspective_code_wall`
- 错峰标注框 `cv_callout_cluster`
- 遥测边栏 `telemetry_perimeter`
- 再电离动效序列 `reion_motion_sequence`
