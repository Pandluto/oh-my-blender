# 硫酸纸 · pandluto/trace-paper

让背景透过半透明纸张，同时保留纸面墨线的清晰度。适合手稿、双面印刷和局部遮罩。每项效果接收图层或组，在合成器里处理预乘 RGBA，输出仍可叠加和打关键帧。

![左侧是底图，右侧只增加局部硫酸纸](preview.png)

左图与右图使用同一张底图。右图为示例第 3 帧，漫射半径参数为 7 px，纸张不透明度为 0.55。比较伸出纸边的斜线与纸内细线，可以看到局部漫射的范围。

## 最小示例

在 Blender 5.3 中运行。先安装、核对来源和内容摘要，许可并启用这个包。当前 Kit 版本已经内置纸边、颗粒、暗角和锐化所用的效果，无需另装插件。

```python
from blender2dkits import comp, core, fx, plugins

plugins.activate("pandluto/trace-paper")
scene = core.new_scene("Vellum", 1, 12, 512, 320)
core.color_layer("Desk", (0, 0, 512, 320), "#142d41")
core.ring_layer("Dial", 256, 160, 104, 8, "#ee5b3d", z=2)
paper = fx.make("pandluto/trace-paper#trace_paper",
                box=(100, 38, 312, 244), angle=-7, scale=1)
veil = comp.adjustment_layer("Paper", z=10, effects=[paper])
handle = fx.of(veil)[0]
handle.key("diffusion", 0, 1, curve="ease-out").key("diffusion", 7, 12)
handle.key("paper_opacity", .14, 1, curve="ease-out").key("paper_opacity", .55, 12)
core.render(scene, [1, 12], "out/veil")
```

调整层只作用于同一父组内已经建好的下方图层。把清晰的正面墨迹放到纸层上方。扫描件先用 `ink_extract` 去白底，再用 `ink_bleed` 渗墨。要让墨晕停在纸边，最后加 `sheet_clip`。先裁切再渗墨会让墨晕越过纸边。

## 按背景调参

- **亮底**用 `preset="airy_veil"` 或 `"tinted_glass_veil"` 起步。先把 `paper_opacity` 放在 0.15–0.30，保留天空和鲜艳元素的色差。深色墨迹可用正片叠底。
- **暗底**用 `preset="clean_vellum"` 起步，尝试 0.45–0.60 的纸张不透明度。浅色墨线用普通混合或滤色，观察暗部是否仍能分辨层次。

| 效果与同底图预览 | 关键参数 | 调整方式 |
|---|---|---|
| [硫酸纸](preview.png) `trace_paper` | `diffusion`、`paper_opacity`、`fiber_strength` | 漫射是非负高斯标准差，越大越虚。纸张不透明度和纤维强度均为 0–1。 |
| [渗墨](ink_bleed.png) `ink_bleed` | `bleed_radius`、`bleed_spread`、`wicking` | 分别控制墨晕模糊、外扩和沿纤维的偏移，单位为像素。 |
| [提线](ink_extract.png) `ink_extract` | `mode`、`level`、`line_sigma` | 均匀亮底可用 `threshold` 和 0–1 的阈值。阴影不均时用 `line_valley` 调局部检测半径。 |
| [毛边](paper_edge.png) `paper_edge` | `roughness`、`rim_strength`、`shadow_opacity` | 输入需有透明边界。分别控制毛边宽度、内沿高光和投影浓度。 |
| [印刷调色](homogenize.png) `homogenize` | `variant`、`grain_intensity`、`vignette` | `subtle` 尽量保留明暗范围，`high_contrast` 提黑压白。 |
| [纸张裁切](sheet_clip.png) `sheet_clip` | `box`、`angle`、`flip_x` | 按左上角和宽高裁切。旋转用顺时针度数，背印可在纸面坐标内水平镜像。 |

纸张、墨迹和裁切默认按最长边与 3000 px 的比例缩放细节。渗墨的自动倍率下限为 0.78。需要固定像素效果时传 `scale=1`。`box=(x,y,w,h)` 始终按画面像素传入。动画直接对 `box_x`、`box_y`、`box_w`、`box_h` 打键。每项效果的全部可动画参数列在 [plugin.json](plugin.json) 的 `keyable` 中。模式、颜色、纹理和预设为静态选项。

## 复现预览

[完整示例](examples/basic.py) 自带几何底图，无需额外字体或贴图。将下面命令中的路径替换为本地示例位置。可将最后一个参数换成表中的任一效果 ID。硫酸纸示例第 1 到 2 帧只增加漫射，第 2 到 3 帧只增加纸张不透明度。生成的 PNG 和可编辑工程在 `out/<效果名>/`。

```sh
python tools/run.py pilots/trace-paper/examples/basic.py -- trace_paper
```

工程重开后先调用 `plugins.ensure(scene)`。若提示来源或摘要变化，请先找回工程记录对应的插件版本。
