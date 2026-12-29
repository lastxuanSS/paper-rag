# Paper RAG · 本地科研写作助手

从论文里找出能支撑一句话的原文，连同适用条件和 PDF 页码交给写作 Agent。支持 SQLite FTS5 全文索引、多语种 E5 向量检索和加权 RRF 排序。文献解析与检索都在本机进行。

## 先看一个漏掉条件的例子

**低功耗模式的采样间隔是多少？** 命中段落给出“十秒”，但测试环境写在上一段。只取命中句，容易把实验结果误写成通用规格。

```bash
python paper_rag.py demo
```

用 Python 3.10+ 和带 FTS5 trigram 的 SQLite 即可运行。示例使用内存数据库和合成材料，无需下载模型或提供 API 密钥。

| 返回字段 | 合成样例的首条结果 |
| --- | --- |
| 文件与位置 | study.pdf · 第 2 页 · 第 2 块 |
| 命中内容 | 采用低功耗模式时，采样间隔为十秒。 |
| 同页上文 | 测试仅包含室温下的室内样本。 |

据此可写为“在室温室内测试中，设备的低功耗模式每十秒采样一次”。[写作 Skill](SKILL.md) 说明如何复核出处、区分事实证据与写法参考。

## 用自己的 PDF 试一遍

把带文本层的 PDF 放在 `papers/`。使用新文件名创建索引，已有数据库不会被覆盖。

```bash
python -m pip install -r requirements.txt
python paper_rag.py build papers.sqlite papers
python paper_rag.py search papers.sqlite "低功耗模式如何设置采样间隔？" --terms "低功耗模式" "采样间隔"
```

未指定模型时使用关键词检索。中文长问题建议通过 `--terms` 提供若干独立概念。默认最多返回 6 条，每条保留来源文件、PDF 页序、块号、命中片段、同页上文和各路排名。

## 加入多语种 E5

将 [模型的 tokenizer.json](https://huggingface.co/intfloat/multilingual-e5-small/tree/main) 与 [ONNX 权重](https://huggingface.co/intfloat/multilingual-e5-small/tree/main/onnx) 放在同一个目录。下例使用 `models/model.onnx`，也可以指定兼容的量化权重。建库和查询使用同一份模型与分词器。

```bash
python paper_rag.py demo --model models/model.onnx
python paper_rag.py build hybrid.sqlite papers --model models/model.onnx
python paper_rag.py search hybrid.sqlite "低功耗模式的采样间隔是多少？" --terms "采样间隔" "sampling interval" --model models/model.onnx
python -m unittest -v
```

- **文本分块**　保留原页和自然段。长段落在 E5 模式下按 196 个 token 切块，步长 152。纯词面模式使用字符窗口。
- **双路检索**　关键词路径先比较命中的概念数量，用 FTS5 分数打破平局。向量路径在 CPU 上对 E5 输出做掩码平均池化和 L2 归一化，按余弦相似度排序。
- **排名融合**　按段落 ID 合并两路结果。每路贡献为 `权重 / (12 + 名次)`，名次从 1 开始。词面权重为 1，向量权重为 0.8，未入榜的一路贡献为 0。分数用于排序，不能解释为结论正确的概率。

## 项目范围

这是个人科研知识库的精简公开实现。为便于阅读，小库按段直接检索，建库先在内存中完成，向量检索使用精确点积。完整工作流另有题录筛选、专业词库与写作样例检索。公开版仅附合成示例，不含私人文献、论文草稿、样例库、模型权重或生成服务。

扫描件请先做 OCR。遇到公式、表格、跨页条件或双栏排版，引用前仍应回查原页。脚本输出 JSON 证据，撰写和审核由调用它的 Agent 与作者完成。
