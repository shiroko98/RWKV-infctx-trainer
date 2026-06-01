---
tags:
  - rwkv
  - sft
  - packing
  - padding
  - tokenizer
---

# RWKV SFT 数据处理与 Packing 笔记

## 背景

这份笔记总结了 `RWKV-infctx-trainer-dev` 当前仓库里，`RWKV-v6` 的 SFT 数据处理、`sender` 格式、`packing / padding`、`EOT`、`mask` 等行为。

重点是回答下面这些问题：

- 当前 `config-mobius-r6-chat-12b.yaml` 应该怎么配
- `system` 可有可无时，框架能不能正常处理
- `packing` 时样本之间是怎么拼的
- `padding` 和 `EOT` 都用 `token 0` 时，怎么区分
- 当前 `conversation_sender_mask` 到底学了什么、没学什么
- 这套做法是不是符合主流 SFT 习惯

---

## 结论速览

- 当前推荐使用 `world` tokenizer，并走 `rwkv_vocab_v20230424.txt`
- 在当前代码里，`<|endoftext|>` 会被显式映射到 `token 0`
- 当前 `sender` 配置可以同时支持：
  - 有 `system` 的样本
  - 没有 `system` 的样本
- 当前每一轮消息后都会追加 `\n\n`
- 当前不额外启用 `conversation_end_of_conversation`
- 开启 `packing` 后，不同样本之间会插入一个 `token 0`，decode 后表现为 `<|endoftext|>`
- `padding` 也使用 `token 0`，但：
  - `padding` 的 `attention_mask = 0`
  - 真正样本边界上的 `EOT` 的 `attention_mask = 1`
- 当前配置下，只有 `assistant` 和 `reviewer` 的 `content` 会参与 loss
- 但 `System: ` / `User: ` / `Assistant: ` 这类前缀，以及每轮后面的 `\n\n`，当前仍然会参与学习
- 这套做法能用，也不算少见，但不是最严格的 response-only SFT
- 当前框架的 `packing` 是软边界，不是硬隔离
  - 样本之间只是插了 `EOT`
  - 没有额外 attention block mask 去彻底隔离不同样本

---

## 当前推荐配置

当前建议的 `sender` 相关配置如下：

```yaml
conversation_format: 'sender'
conversation_key: 'messages'
conversation_input_key_map: {'content': "{sender}: "}
conversation_sender_key: 'role'
conversation_sender_value_map: {'system': 'System', 'user': 'User', 'assistant': 'Assistant', 'observation': 'Observation', 'author': 'Author', 'reviewer': 'Reviewer'}
conversation_sender_mask: {'system': false, 'user': false, 'assistant': true, 'observation': false, 'author': false, 'reviewer': true}
conversation_sender_suffix: {'system': "\n\n", 'user': "\n\n", 'assistant': "\n\n", 'observation': "\n\n", 'author': "\n\n", 'reviewer': "\n\n"}
```

同时：

```yaml
tokenizer: world
packing_enable: true
```

并且不要启用：

```yaml
conversation_end_of_conversation
```

也就是保持它为注释状态或 `null`。

---

## 训练文本实际长什么样

### 有 `system` 的情况

训练样本会被拼成：

```text
System: ...

User: ...

Assistant: ...

User: ...

Assistant: 最终答案

```

也就是字面上等价于：

```text
System: ...\n\nUser: ...\n\nAssistant: ...\n\nUser: ...\n\nAssistant: 最终答案\n\n
```

注意：

- 最后一轮 `Assistant` 后面当前仍然会保留 `\n\n`
- 这是因为 `conversation_sender_suffix` 对每一轮都统一生效

### 没有 `system` 的情况

如果样本里没有 `system`，那就会直接从：

```text
User: ...

Assistant: ...
```

开始，不会自动补一个假的 `System: `。

因此，这套 `sender` 配置天然支持：

- 有 `system`
- 无 `system`

两种样本混用。

---

## Tokenizer 与 EOT

当前仓库里，`world` tokenizer 最终加载的是：

- `RWKV-v6/src/dataflow/rwkv_vocab_v20230424.txt`

而且在 tokenizer 初始化时，会显式把 `0` 改写成：

```python
self.idx2token[0] = b'<|endoftext|>'
```

所以在当前代码路径下：

- `EOT = token 0`
- `eos_token_id = 0`

这不是单纯由原始 vocab 文件首行决定的，而是代码显式覆盖后的行为。

---

## `data_files="**"` 的影响

当前 `RWKV-v6/src/data.py` 在本地 `json/text/csv` 数据加载时，会走：

```python
load_dataset(
    path=source,
    data_dir=source_data_dir,
    data_files="**",
)
```

结论：

- 对本地目录递归读取来说，这个配置通常是有益的
- 它的作用是尽量接收输入目录下所有文件
- 不会只按某个固定文件名去筛
- 因此一般不会导致“必须改掉”的问题

可以理解为：

- 它主要是为了更宽松地匹配目录下文件
- 不是这次 SFT 格式问题的核心矛盾

---

## Packing 行为

### 样本之间怎么拼

当前 `packing` 时，样本之间会插入：

```text
<|endoftext|>
```

也就是 `token 0`。

实际 decode 结果验证过，样本 A 和样本 B 被 pack 到一起时会变成：

```text
User: 1+1等于几？\n\nAssistant: 2\n\n<|endoftext|>User: 2+2等于几？\n\nAssistant: 4\n\n
```

如果下一条样本有 `system`，则会表现为：

```text
Assistant: 最终答案\n\n<|endoftext|>System: 下一条样本\n\nUser: ...
```

如果下一条样本没有 `system`，则会表现为：

```text
Assistant: 最终答案\n\n<|endoftext|>User: 下一条样本
```

### 是否是“彻底隔离”

不是。

当前框架的 `packing` 只是：

- 把不同样本拼接到同一个 `input_ids`
- 在边界插入 `token 0`

但没有发现额外的“不同样本间 attention 禁止互看”的机制。

所以当前 `packing` 是：

- 软边界
- 不是硬隔离

换句话说：

- 插入 `EOT` 有语义提示作用
- 但不等于彻底切断模型状态或注意力流

---

## Padding 行为

当前 `dataloader_collator_fn` 会：

- 把 batch 内样本 pad 到统一长度
- pad token 使用 `0`
- pad 区域的 `attention_mask = 0`

也就是说：

- `padding token = 0`
- `padding mask = 0`

这一点在代码注释里也写得很明确：

```python
# we use token 0 for padding, with a learning mask value of 0
```

---

## EOT 与 Padding 如何区分

这是一个关键点。

因为当前实现里：

- 样本边界的 `EOT` 用的是 `token 0`
- batch 末尾的 `padding` 也用的是 `token 0`

它们靠 `attention_mask` 区分：

### 真正的样本边界 EOT

```text
input_ids = 0
attention_mask = 1
```

### padding

```text
input_ids = 0
attention_mask = 0
```

所以训练时：

- packed 样本之间的 `<|endoftext|>` 会被模型“看到”
- batch 末尾 padding 的 `0` 不会参与学习

### 一个 decode 时的坑

如果把整个 padded tensor 不做截断直接 decode，往往会看到尾部一长串：

```text
<|endoftext|><|endoftext|><|endoftext|>...
```

这通常不是数据坏了，而是因为：

- padding 也是 `0`
- decode 时没有参考 `attention_mask` 或 `data_ctx_len`

因此看 decode 结果时，应该优先参考：

- `data_ctx_len`
- `attention_mask`

而不是把整条 padded tensor 无脑 decode。

---

## 当前 Mask 行为

当前配置是：

```yaml
conversation_sender_mask: {'system': false, 'user': false, 'assistant': true, 'observation': false, 'author': false, 'reviewer': true}
```

但要注意：这不是“整轮 mask”。

当前代码行为更准确地说是：

### `assistant` / `reviewer`

- prefix 学
- content 学
- suffix 学

### `system` / `user` / `observation` / `author`

- prefix 学
- content 不学
- suffix 学

也就是：

- `System: `、`User: `、`Assistant: ` 这类前缀，当前都会进 loss
- 每轮后面的 `\n\n`，当前也都会进 loss
- 只有 `content` 是否学习，是由 `conversation_sender_mask` 控制

因此现在不是严格的：

- “只学 assistant 整段”

而是：

- “只学 assistant/reviewer 的正文，但结构 token 仍在学”

---

## 这是不是主流做法

### 主流的大方向

主流 SFT 的核心思路确实通常是：

- 把 `user/system` 当条件输入
- 主要只让 `assistant` 回答部分参与 loss

所以从大方向上说：

- “只学 assistant” 是主流

### 当前实现算不算离谱

不离谱，也能用。

因为很多工程里都会采用一种“宽松版 response-only”：

- 不学 `user/system` 的正文
- 但模板前缀、角色名、分隔符仍然参与学习

这在实践里并不罕见。

### 更严格、更干净的做法

更严格的 response-only SFT 通常会做到：

- 非 assistant 整轮都 mask 掉
- 包括 `System: ` / `User: ` 这些前缀
- 包括对应分隔符
- 只让 `Assistant:` 这一段参与学习

相较之下，当前实现：

- 不是最严格的版本
- 但可以工作
- 也不算偏门

### 可能带来的影响

当前这种实现更容易让模型学习到：

- `\n\nUser:`
- `\n\nSystem:`
- `Assistant:`
- 模板结构本身

这不一定是坏事，但如果推理 stop 没配好，会更容易继续生成到下一轮角色。

---

## 推理侧建议

如果沿用当前训练格式，推理模板也建议保持一致：

### 有 system

```text
System: ...

User: ...

Assistant:
```

### 无 system

```text
User: ...

Assistant:
```

同时建议：

- `eos_token_id = 0`
- stop strings 至少包含：
  - `\n\nUser:`
  - `\n\nSystem:`
- 如果训练数据里有 `Observation:`，也建议加入：
  - `\n\nObservation:`

如果只配置一个 stop string 为：

```text
\n\n<|endoftext|>
```

那只能较好拦住“跨样本继续生成”，但不一定能拦住模型继续写：

```text
\n\nUser:
```

因此推理侧更稳的做法是：

- 同时配 `eos_token_id = 0`
- 同时配下一轮角色前缀 stop strings

---

## 本地测试结论

本地已经做过两组验证。

### 测试 1：真实 SFT 样本

使用了 3 条真实样本，验证了：

- 有 `system` 样本会输出 `System:`
- 无 `system` 样本会直接从 `User:` 开始
- 每轮结尾确实都会追加 `\n\n`
- `padding` 时补位全是 `0`
- padding 区域 `attention_mask = 0`

### 测试 2：强制触发 packing

使用了 3 条很短的样本，专门验证 pack 到一起后的样子。

decode 结果为：

```text
User: 1+1等于几？\n\nAssistant: 2\n\n<|endoftext|>User: 2+2等于几？\n\nAssistant: 4\n\n
```

这说明当前实现中，样本间边界确实就是：

```text
\n\n<|endoftext|>User:
```

或：

```text
\n\n<|endoftext|>System:
```

---

## 相关代码位置

### 数据处理主逻辑

- `RWKV-v6/src/data.py`

重点位置：

- `conversation_sender_*` 处理
- `packing` 合并逻辑
- `dataloader_collator_fn`

### tokenizer

- `RWKV-v6/src/dataflow/trie_tokenizer.py`

重点行为：

- `rwkv_vocab_v20230424.txt`
- `self.idx2token[0] = b'<|endoftext|>'`

### 当前配置

- `config-mobius-r6-chat-12b.yaml`

---

## 命令行流程

下面给出一套和当前 `config-mobius-r6-chat-12b.yaml` 对应的标准命令行流程。

假设：

- 仓库目录为：
  - `/mnt/data/RWKV-infctx-trainer-dev`
- 配置文件为：
  - `/mnt/data/Configs/config-mobius-r6-chat-12b.yaml`

### 1. 进入训练目录

```bash
cd /mnt/data/RWKV-infctx-trainer-dev/RWKV-v6
```

### 2. 预处理数据

```bash
python3 preload_datapath.py /mnt/data/Configs/config-mobius-r6-chat-12b.yaml
```

这一步会按配置里的：

- `source`
- `source_data_dir`
- `conversation_*`
- `packing_*`
- `tokenizer`

把原始数据处理成 Hugging Face Arrow 数据集，并保存到：

- `data.data_path`

处理完成后，通常会在 `data_path` 下看到类似：

```text
train/data-00000-of-00001.arrow
test/data-00000-of-00001.arrow
```

### 3. 启动训练

```bash
RWKV_NO_CUDA=0 python3 lightning_trainer.py fit -c /mnt/data/Configs/config-mobius-r6-chat-12b.yaml
```

建议显式带上：

```bash
RWKV_NO_CUDA=0
```

因为 `lightning_trainer.py` 里默认环境变量偏保守，显式指定更稳。

### 4. 自动续训

如果要自动从 checkpoint 目录续训，可以用：

```bash
RWKV_NO_CUDA=0 python3 lightning_trainer.py fit -c /mnt/data/Configs/config-mobius-r6-chat-12b.yaml --auto-resume-ckpt-dir true --auto-resume-ckpt-mode 2nd-last
```

这会自动从配置里的 checkpoint 保存目录中寻找最近可用 checkpoint。

### 5. 最常用的完整流程

```bash
cd /mnt/data/RWKV-infctx-trainer-dev/RWKV-v6

python3 preload_datapath.py /mnt/data/Configs/config-mobius-r6-chat-12b.yaml

RWKV_NO_CUDA=0 python3 lightning_trainer.py fit -c /mnt/data/Configs/config-mobius-r6-chat-12b.yaml
```

### 6. 使用上的提醒

- 如果改了数据格式、词表、packing 配置，最好重新跑一次 `preload_datapath.py`
- 如果不想和旧数据混淆，建议给 `data.data_path` 配一个新的输出目录
- 训练时真正读取的是 `data.data_path` 里已经处理好的 Arrow 数据，而不是原始 jsonl

---

## 是否需要改代码

### 当前结论

如果目标是：

- 维持 `System/User/Assistant`
- 支持有无 `system`
- 样本之间插 `EOT`
- 直接开始训练

那么当前配置已经可以用，不一定非要改代码。

### 什么时候值得改代码

如果目标是更严格的 response-only SFT，则值得改：

- 非 assistant 整轮都 mask 掉
- 不只是 mask 正文
- prefix 和 suffix 也一起 mask

这会更接近“只学习回答本身”的标准做法。

---

## 最终建议

短期建议：

- 保持当前 `sender` 配置
- 保持 `world` tokenizer
- 保持 `rwkv_vocab_v20230424.txt`
- 使用 `eos_token_id = 0`
- 推理侧加好 stop strings

中期建议：

- 如果后续发现模型特别容易继续生成 `User:` / `System:`，可以考虑把 `sender` 的非 assistant 前后缀也一起 mask 掉
- 如果非常在意 packed 样本之间彻底隔离，则需要更强的 packing 机制，而不是只插一个 `EOT`

---

## 附：一句话总结

当前这套实现可以概括为：

> 用 `System/User/Assistant` 文本模板做 SFT，`assistant/reviewer` 正文参与训练，样本之间用 `token 0 = <|endoftext|>` 做软边界，padding 也用 `0` 但通过 `attention_mask=0` 区分。
