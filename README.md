# 课程资料问答助手（RAG）

基于检索增强生成（Retrieval-Augmented Generation）的课程教材智能问答系统。以《数据库系统概论（第5版）》（王珊、萨师煊）扫描版教材为知识库，回答标注出处页码，教材之外的内容拒答"资料中未提及"。

## 功能特性

- **混合提取建库**：文字版 PDF 页直接提取，扫描页自动走 RapidOCR（结果缓存复用）
- **按页切分**：RecursiveCharacterTextSplitter 逐页切分，页码元数据绝不标错
- **混合检索**：bge-m3 向量检索 + BM25 关键词检索，RRF 倒数排名融合
- **重排序**：bge-reranker-v2-m3 对候选精排，Top-3 进入 Prompt
- **双层防幻觉**：检索置信度阈值拦截 + Prompt 层"严格根据片段回答"约束
- **多轮追问**：结合最近 3 轮对话历史，把"那它的缺点呢？"改写成独立问题再检索
- **两种界面**：命令行（ask.py）与 Gradio 网页版（app.py，带检索过程调试面板）

## 问答流水线

```
学生提问
  → ⓪ 问题改写（多轮追问时，结合对话历史）
  → ① 混合召回：向量 Top-20 ∪ BM25 Top-20 → RRF 融合
  → ② rerank 精排取 Top-3
  → ③ 置信度低于阈值 → 拒答"资料中未提及"
  → ④ 拼 Prompt 发给 DeepSeek，生成带页码标注的回答
  → ⑤ 写入短期记忆（最近 3 轮）
```

## 目录结构

| 文件 | 说明 |
|---|---|
| `build_kb.py` | 离线建库：PDF 提取/OCR → 切分 → 向量化 → Chroma |
| `ask.py` | 问答引擎（命令行版），全部核心逻辑 |
| `app.py` | Gradio 网页界面，复用 ask.py 的引擎 |
| `experiment.py` | chunk_size 对比实验脚本 |
| `test_questions.csv` | 15 道测试题（12 正样本 + 3 陷阱题，含金标准页码） |
| `experiment_results.csv` | 四组 chunk_size（200/500/1000/1500）实验数据 |
| `make_chart.py` / `chart_hit_rate.png` | 命中率对比图生成脚本与图表 |
| `make_report.py` / `实验报告.docx` | 实验报告生成脚本与报告 |
| `pages_ocr.json` | 全书 OCR 文字缓存（重建知识库可跳过 OCR） |
| `题目1_RAG实现路线图.md` | 设计文档：知识点拆解与实现路线 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

Embedding（`BAAI/bge-m3`）与精排（`BAAI/bge-reranker-v2-m3`）模型在首次运行 `build_kb.py` 时会自动下载（约 4GB，缓存在 `hf_cache/`）。国内网络已默认配置镜像 `hf-mirror.com`。请先完成建库再启动问答程序（问答程序为离线加载模式，需模型已就位）。

### 3. 配置 API Key

复制 `.env.example` 为 `.env`，填入你的 DeepSeek API Key（<https://platform.deepseek.com> 注册获取）：

```
DEEPSEEK_API_KEY=sk-你的key
```

### 4. 构建知识库

将教材 PDF 放到项目根目录（文件名见 `build_kb.py` 的 `PDF_PATH`），然后：

```bash
python build_kb.py
```

已有 `pages_ocr.json` 缓存时跳过 OCR，几分钟内完成；无缓存时全书 OCR 约 20~40 分钟。

> 教材 PDF 因版权与体积原因不随仓库分发，请自行准备。

### 5. 运行

```bash
python app.py    # 网页版，自动打开 http://127.0.0.1:7860
python ask.py    # 命令行版
```

注意：同一时间只能有一个程序打开向量库，运行 app.py 前请先退出 ask.py。

命令行版支持运行时命令：`mode`（开关 rerank）、`bm25`（开关混合检索）、`rewrite`（开关问题改写）、`history`（查看记忆）、`clear`（清空记忆）、`q`（退出）。

## 对比实验结论

固定其他条件，仅改变 chunk_size（200/500/1000/1500），在 15 道测试题上比较检索命中率与负样本拦截率。结论：**chunk_size=500、overlap=50 综合最优**——过小导致语义碎片化，过大导致语义稀释。完整数据见 `experiment_results.csv`，分析见 `实验报告.docx`。

## 技术栈

Python · PyMuPDF · RapidOCR · LangChain Text Splitters · BAAI/bge-m3 · Chroma · BM25(rank_bm25 + jieba) · BAAI/bge-reranker-v2-m3 · DeepSeek API · Gradio
