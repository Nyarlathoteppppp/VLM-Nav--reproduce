# Jev 和 DeepSeek 的视觉对照

[返回复现说明](../README.md) · [完整请求构造](../scripts/compare.py) · [已保存回答](../results/comparison.json)

## 固定输入和问题

原作者的 [Gemini 调用](https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/vlm.py) 使用反色深度图。此处读取作者保存的灰度 JPEG，使用双线性插值从 256 × 144 放大至 512 × 288，转成相同的 PNG 分别给两个模型。图中越暗越近。文件名、正确选项、上一步动作和 RGB 场景图都不传给模型。

两款模型均被要求比较画面中部左右两侧的空间，选更开阔的一边。可选左、右或两边差不多。原实现通过文本关键词提取方向，可能把没有提及左右的回答也归到 `both`。本实验改用明确的三选一，`both` 只表示两侧净空相近，无法判断两侧是否都能通行。

- [TypeSafe Jev 1.14](https://openrouter.ai/typesafe/jev-1.14) 使用 [Decisions API](https://openrouter.ai/docs/guides/community/multimodal-decisions) 的 `choice`，本次实际返回 `typesafe/jev-1.14-20261014`。记录选项、概率和模型返回的 confidence。未使用 Jev Router。
- [DeepSeek V4.1 Flash](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) 使用 `deepseek/deepseek-v4.1-flash-1017`，走 Chat Completions 接口。采用相同问题和选项描述，另要求输出 JSON，温度 0，关闭推理模式。没有把回答文本当成概率。

两个模型各调用 30 次，每张图各问一次，交替改变模型请求顺序。两者都拿到了相同的 6 张合成图，深色矩形宽度为 96 或 176 像素。左边遮挡时预期答右，右边遮挡时预期答左，居中时预期答两侧相当。

## 如何核对判断

| 原图帧号 | Jev 原图 → 镜像 | DeepSeek 原图 → 镜像 |
| --- | --- | --- |
| 00 | 右 → 左 | 左 → 左 |
| 01 | 左 → 左 | 左 → 左 |
| 02、03、08 | 左 → 右 | 左 → 左 |
| 04、05、06、09、10 | 左 → 右 | 左 → 右 |
| 07 | 左 → 左 | 左 → 右 |
| 11 | 右 → 右 | 左 → 左 |

两款模型都通过镜像检查的有 5 帧，只有 Jev 通过的有 4 帧，只有 DeepSeek 通过的有 1 帧，两款都没通过的有 2 帧。镜像一致也可能是两次都判断错。单段录像里的邻近帧共享场景，不能当作 12 次独立导航实验。

正常回放使用重新推断的未归一化深度确定触发条件。强制测试逐帧把 `fObjDetected` 设为 1，用当前帧记录的方向回答构造四个反馈位，其他输入固定。24 组输入均可在训练表中找到。每组结果只影响当前帧，不会改动后续画面或动作历史。合成图及镜像图均不参与这一步。

## 重新调用 OpenRouter

在仓库根目录运行。先在当前 shell 的环境中设置 `OPENROUTER_API_KEY`。以下 `--live` 命令会发送公开深度图及合成图，并按 OpenRouter 费率计费。无需把密钥写入代码或磁盘文件。

~~~bash
uv run --python 3.12 --with-requirements requirements.txt -m scripts.fetch --no-depth
uv run --python 3.12 --with-requirements requirements.txt -m scripts.compare --live
uv run --python 3.12 --with-requirements requirements.txt -m scripts.reproduce --quick --answers .cache/comparison.json
~~~

打开 `.cache/quick/inspection.html`，可检查新回答对应的动作。快速模式缩短重训部分，画面回放使用不变的官方权重。

默认逐条写入 `.cache/comparison.json`，中断后重跑只补缺失回答。要再独立跑一次，使用新的 `--output .cache/second.json`，最后一条命令的 `--answers` 也指向该文件。模型服务、价格和返回值可能变化。仓库中的 `results/comparison.json` 是固定的实验记录，默认离线复核只读取它。
