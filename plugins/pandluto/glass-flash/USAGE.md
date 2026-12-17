# 玻璃折射闪切

让两个镜头在同一帧交接。前镜头折射增强，切点处短暂反相，后镜头从折射恢复清晰。原始手法来自 REION，使用此包无需安装整套风格。

```python
from importlib import import_module
from blender2dkits import plugins
transition = import_module(plugins.load("pandluto/glass-flash").module)
result = transition.ionization_transition(outgoing, incoming, frame=10, duration=15, cut_at=0.45)
```

两个输入都是已存在的图层。这个示例在第 17 帧切镜，第 25 帧结束。关闭闪白用 `invert_peak=False`，自行安排可见性用 `clip_visibility=False`。返回值含 `cut_frame`、`end_frame` 和两个处理句柄。可运行的[双镜头示例](example.py)只在空场景中创建两个色块并检查关键帧时序，不渲染。

已经使用 REION 的工程仍可调用 `reion.ionization_transition`。若只需在一个镜头内产生冲击闪光，请看 REION 的 `ionization_flash`。
