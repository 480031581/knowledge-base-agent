# 题目一「课程资料问答助手」实现路线图

> 适合零基础起步：每个知识点先讲"它是什么、为什么需要它"，再讲"怎么做"。
> 建议总周期 2~3 周，每天 1~2 小时。

---

## 一、先建立整体概念：什么是 RAG

**RAG = 检索增强生成（Retrieval-Augmented Generation）**。

一句话理解：大模型本身没读过你的讲义，直接问它会瞎编（幻觉）。所以先用"检索"从讲义里找出相关段落，再把段落塞给大模型，让它"看着资料回答"。流程是：

```
学生提问
  → ① 把问题去向量库搜出最相关的几段讲义（检索）
  → ② 把"问题 + 讲义段落"拼成 Prompt 发给大模型（生成）
  → ③ 返回答案 + 标注出处页码
```

这个框架叫**朴素 RAG（Naive RAG）**，是你要先跑通的基础版。进阶三件套（混合检索、rerank、多轮改写）都是在②之前给检索质量加buff。

---

## 二、知识点逐个击破

### 知识点 1：文档切分（Chunking）

**是什么**：PDF 讲义一整本太长，没法整本塞进 Prompt（模型有上下文长度限制，而且塞太多会抓不住重点）。所以要切成小段，每段几百字。

**核心参数**：
- `chunk_size`：每段多长。太大→检索不精准（一大段里只有一句相关）；太小→语义不完整（半句话没头没尾）。
- `chunk_overlap`：相邻两段重叠多少字。防止一句话正好被切在边界上、两边都不完整。

**怎么做**：
- 用 `LangChain` 的 `RecursiveCharacterTextSplitter`，按"段落→句子"的优先级递归切，比按固定字数硬切效果好得多。
- 代码示例：

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # 每段 500 字
    chunk_overlap=50,      # 重叠 50 字
    separators=["\n\n", "\n", "。", "，", " "]  # 优先按段落切
)
chunks = splitter.split_text(pdf_text)
```

- 切的时候**一定要记下每个 chunk 来自第几页**，出处标注全靠这个。

### 知识点 2：向量化（Embedding）

**是什么**：计算机不懂文字，只懂数字。Embedding 模型把一段文字变成一个几百维的向量（一串数字），意思相近的文字，向量距离就近。"机器学习"和"深度学习"的向量就比"机器学习"和"食堂菜谱"近得多。

**怎么做**：
- 不需要自己训练模型，直接调用现成的：
  - 简单方案：OpenAI 的 `text-embedding-3-small`（要 API key 和付费）
  - **免费推荐**：`BGE-M3`（智源开源，中文效果好，本地就能跑）或阿里 `text-embedding-v3`（有免费额度）
- 用 `sentence-transformers` 库一行调用：

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-m3")
vectors = model.encode(chunks)   # 每个 chunk 变成一个向量
```

### 知识点 3：向量库（FAISS / Chroma）

**是什么**：存向量并帮你快速"按距离找最近"的数据库。讲义切成 1000 段就是 1000 个向量，提问时把问题也向量化，然后从库里找出距离最近的 k 个。

**选哪个**：
- **Chroma**：推荐入门。纯 Python，几行代码，自带持久化，还同时支持关键词检索（后面混合检索要用）。
- FAISS：Facebook 出的，性能更强但偏底层，入门没必要。

**怎么做**：

```python
import chromadb
client = chromadb.PersistentClient(path="./db")
collection = client.create_collection("course_notes")
collection.add(
    documents=chunks,
    embeddings=vectors.tolist(),
    ids=[f"chunk-{i}" for i in range(len(chunks))],
    metadatas=[{"page": p} for p in chunk_pages]  # 页码存这里
)

# 提问时检索
results = collection.query(query_embeddings=[q_vector], n_results=3)
```

### 知识点 4：Top-k 检索 + Prompt 拼接（生成）

**是什么**：检索返回最相关的 k 段（k 一般取 3~5），然后把它们和用户问题拼成一个 Prompt 发给大模型。

**Prompt 模板（关键，直接决定效果好坏）**：

```
你是课程助教。请严格根据下面的讲义片段回答问题。
如果片段中没有答案，必须回答"资料中未提及"，不允许编造。

【讲义片段1】（第X页）
...
【讲义片段2】（第Y页）
...

【学生问题】
{question}

回答后请标注信息来自第几页。
```

**用什么模型生成**：课程场景用 DeepSeek / 通义千问 / GLM 的 API 都行，便宜且中文好。

### 知识点 5："资料中未提及"——防幻觉

**是什么**：讲义里没答案时，硬答就是编造。这是 RAG 的核心考点，老师答辩必问。

**三层做法（答辩按这个讲，显得有深度）**：
1. **Prompt 层**：上面模板里明确指令"没有就答未提及"。
2. **检索层**：拿到 Top-k 结果后检查相似度分数，如果最近的一段相似度也低于阈值（比如余弦相似度 < 0.5），直接判定"资料中未提及"，不调用大模型。
3. **生成层**：让大模型回答后自查——"答案是否完全来自给定片段？"（进阶，可选）

### 进阶 1：不同 Chunk 大小的对比实验（⭐ 答辩王牌）

**设计**：固定其他所有条件，只改 chunk_size（比如 200 / 500 / 1000 / 1500），各跑一遍，比较回答质量。

**怎么评价质量**：
- 自己出 10~20 个测试问题（覆盖讲义各个章节，其中故意放 2~3 个讲义里没有答案的"陷阱题"）
- 指标：
  - **检索命中率**：正确答案所在的页，是否出现在 Top-k 检索结果里（客观，好算）
  - **回答正确率**：人工打分 0/1（有陷阱题才能体现"未提及"机制的价值）
- 把结果画成柱状图：chunk_size vs 命中率。通常结论是 500~800 字较好，太小语义碎、太大检索不准。

### 进阶 2：混合检索（BM25 + 向量）

**是什么**：向量检索擅长"语义相近"，但遇到**专有名词、公式符号、章节编号**（比如"定理 3.2"、"SVD 分解"）时容易漏。BM25 是传统关键词检索（搜索引擎同款），擅长精确匹配。

**怎么做**：两个检索各跑一遍，把两边的结果合并（比如各取前 10，去重后综合排序）。LangChain 里有现成的 `EnsembleRetriever` 一行搞定，它用 RRF（倒数排名融合）算法合并两个列表。

### 进阶 3：重排序（Rerank）

**是什么**：向量检索只求"快"，前 20 个结果里可能混进看着像、其实不相关的。Rerank 模型是"精读的裁判"：把问题和每个候选段落一起丢给它，打一个相关性分数，重新精排，只留最相关的 3 段进 Prompt。

**怎么做**：用 `BAAI/bge-reranker-v2-m3`，免费开源本地可跑。

```python
from FlagEmbedding import FlagReranker
reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
scores = reranker.compute_score([[question, doc] for doc in candidates])
```

### 进阶 4：多轮追问（问题改写）

**是什么**：用户问"那它的缺点呢？"——"它"指谁？单看这句话没法检索。需要结合上一轮对话，把问题改写成独立完整的句子（"那梯度下降法的缺点呢"→"梯度下降法有哪些缺点？"）。

**怎么做**：把最近几轮对话 + 当前问题发给大模型，指令是"把这个问题改写成不依赖上下文的独立问题"，用改写后的问题去做检索。LangChain 有 `CondenseQuestionChain`。

---

## 三、分阶段实施计划

| 阶段 | 目标 | 预计时间 |
|------|------|----------|
| 第 1 周 | 跑通朴素 RAG：PDF 读取→切分→Embedding→Chroma→检索→Prompt→带页码的回答 | 5~7 天 |
| 第 2 周上 | 加"未提及"机制 + 出测试题集 + 跑 chunk_size 对比实验、画图、写实验报告 | 3~4 天 |
| 第 2 周下 | 进阶三选二（建议混合检索 + rerank，效果提升最容易演示） | 3~4 天 |
| 第 3 周 | 多轮改写 + 整理演示脚本 + 准备答辩问答 | 3~5 天 |

**每天的任务拆解（第 1 周示例）**：
- Day 1：装好环境，读懂讲义 PDF（用 `pypdf` 或 `PyMuPDF` 提取文字，按页存）
- Day 2：切分 + Embedding，把向量存进 Chroma
- Day 3：实现检索函数，命令行里提问、打印检索到的段落
- Day 4：接上大模型 API，返回答案 + 页码
- Day 5~7：调 Prompt、处理边界情况（PDF 提不出文字的扫描件、空检索结果）

**技术选型总结（照抄即可）**：
- 语言：Python
- PDF 读取：PyMuPDF（fitz）
- 切分：LangChain RecursiveCharacterTextSplitter
- Embedding：BAAI/bge-m3（免费、本地）
- 向量库：Chroma（顺带支持 BM25 混合检索）
- 生成：DeepSeek API（便宜）或 通义千问
- Rerank：BAAI/bge-reranker-v2-m3
- 界面（可选加分）：Gradio 或 Streamlit，半小时出一个网页聊天框

---

## 四、答辩预案：老师可能问什么

1. **"为什么检索不到答案时会编造？你怎么解决的？"**
   → 讲三层防幻觉：Prompt 指令 + 相似度阈值拦截 + （可选）生成后自查。
2. **"chunk_size 为什么选 500？依据是什么？"**
   → 亮出对比实验的图：这是实证结果，不是拍脑袋。
3. **"向量检索和 BM25 有什么区别？为什么要混着用？"**
   → 语义相似 vs 精确匹配；向量对专有名词/公式弱，BM25 补位。
4. **"rerank 为什么能提升效果？多了哪些开销？"**
   → 精排模型对候选逐一打分，更准确但慢，所以只精排前 20、最终用前 3。
5. **"Embedding 模型怎么选？为什么用 bge-m3？"**
   → 开源免费、中文效果好、支持长文本；说明向量维度、模型来源即可。
6. **"如果讲义更新了怎么办？"**
   → 向量库支持增量 add/delete，重新切分新章节入库即可（可以现场演示加一页新内容）。

---

## 五、开工前你需要补的概念（按优先级）

1. 调用大模型 API（发请求、Prompt 是什么）——半天
2. 向量/余弦相似度的直觉——看 3Blue1Brown 的 Embedding 科普视频，半天
3. LangChain 基础用法——跟着官方 Quickstart 跑一遍，1 天
4. BM25、Rerank、问题改写——做到进阶阶段时再学，各半天

> 不建议一开始啃论文。这个项目的所有环节都有成熟的开源工具和博客教程，"跑通 → 理解 → 改进"是最快的学法。
