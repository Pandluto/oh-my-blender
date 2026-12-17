# 场景与布光 · 1.1.0

搭建高调摄影棚，用透明叠片、光谱色散和焦散设计布景。

- [光谱摄影棚与焦散布光](plugins/pandluto/chromatic-studio/USAGE.md) · `pandluto/chromatic-studio` · 1.1.0

[全部频道与迁移说明](https://github.com/Pandluto/oh-my-blender/blob/main/docs/channels.md)

## 第一次接入

已安装 [Blender 2D Kits 核心](https://github.com/Pandluto/oh-my-blender/tree/main) 的用户，直接进入 `blender2dkits` 目录。首次使用源码版可先运行以下命令。

```sh
git clone --single-branch --no-tags --depth 1 -b main https://github.com/Pandluto/oh-my-blender.git blender2dkits
cd blender2dkits
```

在核心目录执行。已经拉取本分支时跳过第一行，按实际路径登记 `plugins` 目录。

```sh
git clone --single-branch --no-tags --depth 1 -b packs/scene-lighting https://github.com/Pandluto/oh-my-blender.git ../kit-scene-lighting
python tools/b2d.py dev-add ../kit-scene-lighting/plugins
python tools/b2d.py show pandluto/chromatic-studio --json
```

每个频道用独立目录。如已安装同 ID 的 ZIP，请先检查来源。登记目录后可查说明。请在核对代码和来源后，按[授权说明](https://github.com/Pandluto/oh-my-blender/blob/main/docs/packages.md)逐个授权需要运行的插件。

## 更新本频道

先结束使用本频道的任务。在核心目录执行下面的命令。更新后重新检查摘要，内容变化的插件需要重新授权。用新进程加载。

```sh
git -C ../kit-scene-lighting pull --ff-only
python tools/b2d.py show pandluto/chromatic-studio --json
```
