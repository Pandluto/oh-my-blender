# 动态编排

按时间表编排镜头、替换色板并逐词揭字。

受管 ID 为 `pandluto/editorial-motion`，原短名为 `editorial_motion`。先核对来源和摘要，再授权、启用。在新的 Blender 进程中运行随包的 `example.py`。

## 第一次调用

示例把原色标签映射到项目色板。时间表在 `all-these-nights.json`，手法条目在 `techniques.json`，可以按镜头需要选择。

```python
from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/editorial-motion').module)
print(pack.resolve_ink('orange', {'orange': '#FD7432'}))
```

## 可调用的函数

- 单词擦入 `reveal_word`
- 按帧拆解版式手法 `plan`
- 按角色替换配色 `resolve_ink`
