# 单体精模逆向

先从轮廓、开口和零件装配查起。检查改尺寸后仍应保持的关系，再验证换光后的高光和表面。隐藏构造保留为可调整的假设。

| 编号 | 观察与复核 | 方法 |
|---|---|---|
| D01 | 暗槽横穿侧面。哪条边连得过去，哪条边突然被截断？先假设前后顺序，再排除投影和色带 | T 形交点 T-junction、边界归属 Border Ownership |
| D02 | 顶盖下方透出背景。画出空隙边界，先保住开口宽度、净高与内退量 | 负空间 Negative Space、轮廓约束 Silhouette Constraints |
| D03 | 两侧看似对称。把侧板、端盖和横梁分到各自平面，用独立地标复核尺度 | 单视图量测 Single View Metrology、透视校正 Rectification |
| D04 | 一条斜边沿长度保持相同亮暗顺序。尝试画横剖面，辨别折边、回折、台阶与中空腔 | 截面恢复 Profile Reconstruction、扫掠 Sweep |
| D05 | 大面断开后出现第二层内壁。比较通孔、盲槽、独立嵌件三种解释，找能排除其中一种的侧壁 | 逆向构造实体几何 Inverse CSG、特征识别 Feature Recognition |
| D06 | 多块板共用轴线、切线或边距。先划分尺寸由谁决定，保留允许自由变化的量 | 约束草图 Constrained Sketch、自由度 Degrees of Freedom |
| D07 | 重复件在转角或端部改变。把中间节、端节、过渡节分开，推断哪几个共享一张截面 | 零件族 Part Families、特征阵列 Feature Pattern |
| D08 | 同样的外框分别装到立柱和平台上。外观可以复用，内壁与安装接口分别推导 | 装配约束 Assembly Constraints、配合 Mate、基准 Datum |
| D09 | 截面在环内扭转或收细。逐面检查整个环厚内柱体占用的空间，分开标明接触面与让位面 | 支撑函数 Support Function、包络 Envelope、间隙分析 Clearance Analysis |
| D10 | 直缝旁出现宽窄不同的亮带。先分外轮廓圆角、板口小倒角、只改变高光的细棱 | 圆角 Fillet、倒角 Chamfer、加权法线 Weighted Normals |
| D11 | 曲面反光在接缝处断掉。先沿两个方向检查剖面，再看相切和曲率变化是否符合设计 | 几何连续性 G0/G1/G2、反射线 Reflection Lines |
| D12 | 石雕的衣褶或侵蚀纹从受光面转到暗面。大转折改轮廓，中尺度起伏看视差，最细纹理用法线 | 多尺度形状分解、位移 Displacement、法线贴图 Normal Mapping |
| D13 | 金属有一条白边。先比较邻面亮度和不同角度的表现，再决定来自裸露基材、镜面反射还是发光 | 分层材质 Layered Materials、空间变化反射率 SVBRDF |
| D14 | 两种模型正面都像。保留多个剖面候选，用未参与拟合的遮挡点、侧视或相邻帧淘汰错误解释 | 分析合成法 Analysis by Synthesis、重投影误差 Reprojection Error |

[夹环与重复件计算示例](../examples/geometry.py) · [返回 IPM](../README.md)
