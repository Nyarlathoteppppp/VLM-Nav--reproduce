# VLM-Nav 的复现范围

**公开版本能核验单步动作和少量深度图，无法据此重算论文的 98% 到达率。** 以下对照 [Sarker 等，PLOS ONE，2026][paper] 和[作者代码 279e371][src]。同一项指标只有在任务、数据和分母都一致时才能直接比较。

## 论文里的三个实验

| 实验 | 论文用什么数据 | 固定版本提供了什么 |
| --- | --- | --- |
| [表 6，深度估计][t6] | 在 B（Blocks）、C（Downtown West）采集共 10,000 张图及对应的仿真真实深度 | [一段日志][log]有 12 对画面和深度 JPEG。[保存时逐帧归一化并反色][save]，对照图像只能检验相似度，无法恢复米制误差。 |
| [表 7，动作分类][t7] | 在 A（简化场景）采集 10,000 步人工操作用于训练，另在 B、C 采集人工标注做评估 | [训练表][data]有 10,000 行，每行一个决策时刻，含记录好的方向反馈。没有场景、轨迹编号或独立的 B、C 测试集。重训时重新划分训练表，不能据此评估跨场景泛化。 |
| [表 8，闭环导航][t8] | 论文说明用 100 条飞行轨迹汇总。任务完成率（TCR）按到达目标 3 米内的轨迹占比计算。碰撞率和轨迹长度比单列 | 公开日志只有 12 个采样点，缺少成组的起终点、逐次结果及对应人工路线。单步分类正确率无法换算成 TCR。 |

表 8 中两组 TCR 为 0.98，均在环境 C，分别是 Gemini 配 Depth Anything V2、GPT-4 配 Depth Anything V1。这里沿用表格的模型名称，论文正文写作 GPT-4o。

## 为什么以公开代码为准

- **动作网络。** [表 3][t3]、[表 4][t4]及正文给出 11 → 32 → 16 → 16 → 5，动作包括上升、下降。[公开网络][model]为 14 → 16 → 16 → 3，只预测前进、左转、右转。[输入][features]包括两位航向、五个障碍标志、四位方向反馈和三位上一步动作。左右两侧有独立测距输入，单目指前方摄像头。
- **训练。** 两者均使用 ReLU、交叉熵、Adam 和批量大小 32。[源码默认设置][defaults]为学习率 0.001、100 轮，[按行随机划分 80% / 20%，按验证损失选权重][train]。论文表 4 未给出相同的划分或随机种子。
- **视觉判断。** 论文图 7、[表 5][t5]使用连通区域和三个分区。[公开实现][patch]取五个窗口均值，将中间三个合并判断前方障碍。[配置文件][config]的侧距阈值为 6 米，表 5 为 4 米。[在线 FCN][features]仅在前方有障碍时请求 VLM。[采集脚本][collection]在侧面触发时也可能请求。直接读取反馈列不会重新验证 VLM 看图判断的能力。

## 补做闭环实验需要什么

1. 用 Unreal Engine 4.27 和 AirSim 还原场景、传感器及起终点采样。作者提供[配置][airsim]并要求[自行准备环境][build]。要逐条复核原结果，还需取得原测试任务和人工参照轨迹。
2. [上游默认模型][gemini]为 `gemini-1.5-flash-latest`。Google 在 [2025 年 9 月 29 日][shutdown]关闭了 Gemini 1.5 系列。若使用其他模型，应独立报告模型版本、提示词和解析规则。
3. 每轮单独保存终止原因。源码按[平面距离][distance]严格小于 3 米判定到达。[每步先写日志，随后才检查碰撞][step]，因此 CSV 中没有标记碰撞也不能排除末步碰撞。

[paper]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778
[t3]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t003
[t4]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t004
[t5]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t005
[t6]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t006
[t7]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t007
[t8]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0345778#pone-0345778-t008
[src]: https://github.com/gcsarker/vlm_nav/tree/279e3715e70cd8f33c57ce647973499fa64acb57
[log]: https://github.com/gcsarker/vlm_nav/tree/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/flight_log/episode_1
[save]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/playground.py#L269-L284
[data]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/dataset/train_data.csv
[model]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/navigator.py#L20-L37
[features]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/vlm_navigation.py#L142-L172
[defaults]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/navigation_learner.py#L17-L33
[train]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/navigation_learner.py#L158-L259
[patch]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/vlm_navigation.py#L37-L81
[config]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/config.ini#L3-L13
[collection]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/navigation_learner.py#L95-L115
[airsim]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/AirSim_Settings/settings.json
[build]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/README.md#L27-L29
[gemini]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/vlm.py#L12-L41
[shutdown]: https://ai.google.dev/gemini-api/docs/changelog#09-29-2025
[distance]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/playground.py#L114-L117
[step]: https://github.com/gcsarker/vlm_nav/blob/279e3715e70cd8f33c57ce647973499fa64acb57/vlm_nav/playground.py#L332-L351
