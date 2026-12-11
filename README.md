# VLM-Nav 离线复现与视觉对比

[VLM-Nav 原论文](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t008)研究无人机在 AirSim 中的无图导航。遇到前方障碍时，视觉模型看深度图判断哪边更空，再把方向反馈连同侧距和相对航向送给全连接动作分类器（FCN）选出动作。本仓库离线重训动作分类器、回放深度与轨迹，也在原版 FCN 之前换上 Jev 和 DeepSeek 做对比。

论文按 100 条仿真轨迹统计导航表现。表 8 中的 98% 到达率只对应特定场景和模型组合，**本仓库尚未复现这一闭环结果**。[作者公开仓库](https://github.com/gcsarker/vlm_nav/tree/279e3715e70cd8f33c57ce647973499fa64acb57)提供的实验数据包括一段 12 帧日志和 10,000 行训练表，与论文的差异整理在[对照记录](docs/evidence.md)。

## 如何运行

装有 [uv](https://docs.astral.sh/uv/) 和 `curl` 的环境即可运行，无需 AirSim 或 GPU。首次执行会下载固定版本的上游代码、数据、约 99 MB 的深度权重和依赖，默认读取仓库内已保存的视觉回答，不调用付费 API。

```bash
git clone https://github.com/Nyarlathoteppppp/VLM-Nav--reproduce.git
cd VLM-Nav--reproduce
uv run --python 3.12 --with-requirements requirements.txt -m scripts.reproduce --quick
```

`--quick` 每组只训练 1 轮，跑完打开 `.cache/quick/inspection.html` 可用左右键查看原图、镜像判断和 FCN 动作。去掉 `--quick` 即执行完整训练，页面生成在 `.cache/run/inspection.html`，参考产物保存在 `results/`。如需通过 OpenRouter 实时请求视觉模型，见[视觉接口说明](docs/vision.md)。

另一个实验保留了表中已有的视觉反馈，直接让 Jev 选动作。见[用 Jev 替换最后的 FCN，逐行核对 10,000 个动作标签](docs/jev-actions.md)。

## 换掉视觉模型，动作会变吗？

作者用 Gemini 判断深度图中哪边更空。我们分别让 Jev 和 DeepSeek 做这一步，**保留原版 FCN 和作者训练好的权重**。

```mermaid
flowchart LR
    A[场景图] --> B[Depth Anything V2]
    B --> C{前方有障碍吗}
    C -->|无| D[反馈 none]
    C -->|有| E[Jev 或 DeepSeek 判断方向]
    D --> F[原版 FCN 与作者权重]
    E --> F
    G[相对航向、障碍标志、上一步动作] --> F
    F --> H[前进、左转或右转]
```

正常回放时，我们重算了 12 帧深度图。前方三个窗口的最大均值只有 2.925，低于阈值 8，视觉模型触发 0 次，FCN 输出 2 次前进和 10 次右转。

为了比较两款模型，我们对每帧手动开启前方障碍标志，保持航向、其他障碍标志和上一步动作不变，再把两款模型的方向判断分别送进同一个 FCN。测试动作不传给下一帧。这只是逐帧诊断，不构成新轨迹。

12 帧里只有第 00 帧和第 11 帧的动作不同。第 11 帧上一步是右转，Jev 选右侧后 FCN 继续右转，DeepSeek 选左侧，FCN 却输出**前进**，说明视觉判断并不直接决定最终动作。用上游 `selectActionFCN` 与 `Navigator` 逐项核对后，12 次正常回放和 24 次强制测试的输出均与上游实现一致，详见[逐帧动作](results/actions.json)和[上游对照测试](tests/test_upstream.py)。

两款模型各自看了 12 张原始深度图、12 张水平镜像图和 6 张合成对照图。镜像测试看左右判断是否随画面互换，合成图用不同宽度的深色矩形遮挡左、中、右三个位置。

| 模型 | 原图选左 / 右 / 两侧相当 | 镜像一致 | 合成对照命中 | 单次耗时中位数 |
| --- | --- | --- | --- | --- |
| Jev 1.14 | 10 / 2 / 0 | 9 / 12 | 6 / 6 | 1.80 s |
| DeepSeek V4.1 Flash 1017 | 12 / 0 / 0 | 6 / 12 | 6 / 6 | 1.87 s |

两款模型在 12 张原图中有 10 张判断一致。第 11 帧左右翻转后，两款模型都保留了原来的方向。公开日志没有人工标注的正确方向，因此镜像一致性不能当作方向准确率。耗时包含网络传输与排队，完整数据见 [comparison.json](results/comparison.json)。

## 方向反馈对动作分类有多大帮助？

这组实验用 10,000 行训练表里已记录的方向反馈重训 FCN，和上面的深度图对比相互独立。按去掉方向位后的 10 位输入分组时，保留方向反馈让验证准确率提升了 14.51 个百分点。官方权重与作者规则在全表逐行一致，各命中 9,997 个标签。

我们按三种方式划分数据，用 3 个随机种子（42、43、44）分别做有无反馈对照，共 18 次重训，每次 100 轮。每个种子单独划分，有反馈和无反馈两组共用这次划分，均按最低验证损失选轮次。表中列出三个种子的平均验证准确率和总体标准差。

| 划分方式 | 完整输入验证准确率 (%) | 去反馈验证准确率 (%) | 训练集与验证集的输入重叠情况 |
| --- | ---: | ---: | --- |
| 随机按行 | 99.95 ± 0.00 | 84.43 ± 0.25 | 2,000 行验证样本中，1,971 至 1,984 行的完整输入在训练集出现过 |
| 按 14 位输入分组 | 100.00 ± 0.00 | 85.88 ± 0.18 | 清零反馈位后，原本不同的输入可能变得相同 |
| 按剩余 10 位输入分组 | 99.98 ± 0.03 | 85.47 ± 0.47 | 两种设置下，训练集和验证集都没有相同的输入 |

按 10 位输入分组时，只要两行数据的差别仅在方向反馈，就把它们分到同一边。这样能检验 FCN 用上已有反馈后，能否更准确地预测动作。视觉模型能否从新画面给出正确反馈，还需要单独测试。详细指标见 [navigator.json](results/navigator.json)。

## 其他复核结果与核对命令

- 深度回放使用作者随附的 Depth Anything V2 Small 与[固定权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf)，12 帧灰度图平均 Pearson 相关系数 0.9820，MAE 为 10.42 个灰度级，第 0 帧最大为 36.26。公开图为逐帧归一化反色 JPEG，无法换算米制误差，见 [depth.json](results/depth.json)。
- 轨迹日志起点距目标 100.50 米，最近 88.69 米，末点 93.37 米，均未进入 3 米内。上游先写日志再查碰撞，无法判断终止原因，见 [episode.json](results/episode.json)。
- 上游版本固定在 `279e371`，随附 [MIT 许可](docs/LICENSE.upstream)，依赖见 [requirements.txt](requirements.txt)。实测环境为 Apple Silicon、Python 3.12.13 与 CPU，模型权重和原始数据仅下载到本地缓存。

```bash
# 运行全部单元测试，核对模型、划分、图像配对、上游 FCN 与已保存回答
uv run --python 3.12 --with-requirements requirements.txt -m unittest discover -s tests -v

# 仅复算已保存视觉回答的对比统计
uv run --python 3.12 --with-requirements requirements.txt -m scripts.compare
```
