# IPM · 逆向程序化建模

[算法源码](algorithms/) · [运行示例](examples/) · [测试](tests/) · [方法说明](docs/)

IPM 从参考图里的尺寸、重复关系和对应点推断可编辑的建模规则。后续开发统一使用本仓库的 `IPM` 分支，代码和文档放在根目录的 `IPM/`。

| 任务 | 源码 | 示例与说明 |
|---|---|---|
| 从窗心反推节距，按间隙计算夹环内孔 | [参数化规则](algorithms/rules.py) | [立面与夹环](examples/geometry.py) · [场地与外景](docs/scene.md) · [零件与装配](docs/detail.md) |
| 在多张图中定位同一处，校准变焦机位 | [局部匹配](algorithms/ipm_scene/matching.py) · [相机与深度](algorithms/ipm_scene/views.py) | [双副机位校准](examples/calibrate.py) · [测量与输入约定](docs/multiview.md) |
| 按需估计表面底色，换角度检查误差 | [表面底色](algorithms/ipm_scene/surfaces.py) · [独立复核](algorithms/ipm_scene/audit.py) | [两台相机取样，第三台复核](examples/transfer.py) · [检验条件](docs/multiview.md#怎样解读复核结果) |

## 运行示例与测试

在仓库根目录运行以下命令。使用 Python 3.10 及以上版本，立面与夹环只需要 NumPy，多视角示例和完整测试还需要 SciPy。示例使用合成数据，无需 Blender 或原片。

```sh
python -I -B IPM/examples/geometry.py
python -I -B IPM/examples/calibrate.py
python -I -B IPM/examples/transfer.py
python -I -B IPM/tests/check.py
```

## 从观测得到可编辑的规则

从一张参考图开始时，先决定模型改尺寸以后应该发生什么。立面加宽时可以保持每扇窗宽不变，多排一扇窗。也可以保持窗数不变，把每扇窗拉宽。原图通常同时支持这两种解释，需要把选择写进生成规则。

1. 固定机位、焦距、画幅和裁切。对同一平面做透视校正，用已知尺寸定标。没有尺度依据时，保留归一化单位。
2. 标出转角、轴线、遮挡边和不可见区域。记录哪些点参加拟合，哪些点留作独立复核。
3. 分开记录可见量、假设和自由参数。尺寸随谁变化、哪些接口保持不动，都给出能验证的例子。
4. 在 Blender 里用单独的对象或几何节点实例表达重复件。先比较同机位线框，再改变一个尺寸，检查间隙、遮挡和连接。保留不同构造假设，换角度时检查它们的预测。
5. 若残差有方向性，先检查投影、端部特例和对称假设。只有参与拟合的点吻合时，证据还不够。

## 例一　从四个窗心推断五跨立面

在仓库根目录打开 Python，输入已校正的同面坐标。总跨数由人工提出，遮挡处保留编号 2。

```python
from IPM.algorithms.rules import fit_bays
rule = fit_bays(12, [0, 1, 3, 4], [2, 4, 8, 10], total=5)
print(rule.pitch, rule.margin, rule.rms)  # 2, 2, 0
print(rule.centers(15))  # [2.5, 4.5, 6.5, 8.5, 10.5, 12.5]
```

假设左右端部对称，沿中心线最小二乘拟合节距。原宽下预留的第 2 号窗心应在 6。可用另一张视角检查这个预测。加宽后保持节距和最小端距，剩余宽度平分给两端。窗扇宽度由模型另行控制。若存在缺跨或不等宽端部，应当比较多套编号与约束。

## 例二　从截面包络决定夹环尺寸

```python
from IPM.algorithms.rules import collar_apothem
print(collar_apothem([[1, 1], [-1, -1]], sides=8, clearance=0.1))
# 1.51421356...
```

输入是夹环局部坐标系内、已裁到环厚范围的全部极值点。第一条内壁的外法向为 +X。用每个壁面方向上的最大投影加间隙，取最大值作为正多边形内孔的内切圆半径。示例只演示两点的计算。实际使用需要包含三角面与上下边界的新交点。单张图不能确定夹环背面的轮廓或装配间隙。

[规则测试](tests/test_rules.py)包含留点复核、噪声、非对称观测、无效编号和内孔方向。两个例程都需要人工选择构造假设。

## 从单图假设进入多视角复核

当同一处静态结构出现在几张图里，可以固定主镜头，利用其他画面估计点深度、机位与焦距。测量结构时先复核几何。需要换角度或重新打光时，再按需估计固定的表面底色。参见[多视角示例与输入约定](docs/multiview.md)。
