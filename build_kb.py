# -*- coding: utf-8 -*-
"""
build_kb.py —— 第一步：把讲义 PDF 建成知识库（OCR 版）
========================================================================
整体流程（对应 RAG 的"离线建库"阶段）：

    扫描版 PDF → ① 提取每页文字(扫描页自动 OCR) → ② 按页切分(chunk)
              → ③ 向量化(Embedding) → ④ 存入向量库(Chroma)

设计要点：
  - 混合提取：文字版页面直接读取；扫描版页面渲染成图片后走 OCR
  - 结果缓存：OCR 很贵(20~40分钟)，识别结果存进 pages_ocr.json，
    之后改参数重跑直接读缓存，秒加载
  - 参数化建库：库文件夹名带上 chunk 参数，不同参数各建一个库、互不覆盖，
    方便做"不同 chunk 大小对比"实验

用法：
  1. pip install rapidocr_onnxruntime
  2. 把讲义 PDF 放到本文件同一目录，修改下面的 PDF_PATH
  3. 运行 python build_kb.py（首次含 OCR，约 20~40 分钟，耐心等）
"""

import os

# ---------------------------------------------------------------------------
# 环境变量必须在导入 huggingface 相关库【之前】设置才生效——
# 因为 sentence_transformers 被 import 的那一刻就去读 HF_HOME 决定模型路径，之后再改就晚了。
# setdefault 的含义：如果系统环境里已设置，用系统的；没有，才用这里的默认值。
# HF_HOME        : 模型缓存目录（bge-m3 那 4GB 文件在这里，已从 C 盘挪到项目文件夹）
# HF_ENDPOINT    : 国内镜像站，绕过 huggingface.co 被墙的问题
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json

import fitz  # PyMuPDF：读取/渲染 PDF 的库
import numpy as np  # 处理图片像素用的数值库
from rapidocr_onnxruntime import RapidOCR  # OCR 引擎：识别图片里的文字，免费且本地运行
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 语义切分器
from sentence_transformers import SentenceTransformer  # Embedding 模型加载器
import chromadb  # 向量数据库

# ========== 参数区（做对比实验时只需要改这里） ==========
PDF_PATH = "数据库系统概论_第5版_完整版（王珊，萨师煊）+PDF电子书下载+带书签目录m_.pdf"  # 讲义文件名
CHUNK_SIZE = 500                # 每个片段的目标长度（上限，不是尺子）
                                # 太大→检索不精准；太小→语义不完整。实验时改成 200/1000/1500 对比
CHUNK_OVERLAP = 50              # 相邻片段重叠的字数，防止关键句被切在边界上、两边都不完整
OCR_JSON = "pages_ocr.json"     # OCR 结果缓存文件：OCR 只做一次的保障
MIN_TEXT_LEN = 30               # 一页直接提取的文字少于 30 字 → 判定为扫描页 → 转 OCR
OCR_DPI = 200                   # 扫描页渲染成图片的分辨率（72=屏幕，200≈打印，300=更清晰但更慢）
EMBED_MODEL = "BAAI/bge-m3"     # 智源开源的中文 Embedding 模型，免费、本地跑、中文效果好
# =======================================================

# 库文件夹名自动拼上参数 → 改 CHUNK_SIZE 重跑会生成一个新文件夹（新库），旧库保留。
# 例如默认参数对应 ./chroma_db_size500_overlap50
DB_DIR = f"./chroma_db_size{CHUNK_SIZE}_overlap{CHUNK_OVERLAP}"


def render_page(page, dpi=OCR_DPI):
    """把 PDF 的一页渲染成图片（numpy 数组），供 OCR 识别。
    原理：PDF 页本身是矢量描述，这里按 dpi 缩放后"拍照"成位图。"""
    mat = fitz.Matrix(dpi / 72, dpi / 72)   # 缩放矩阵：dpi/72 倍，72 是 PDF 的基准分辨率
    pix = page.get_pixmap(matrix=mat)       # 渲染成像素图
    # pix.samples 是一维像素字节流，reshape 还原成 三维数组 [高, 宽, 通道数] 才是"图片"
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:  # 如果是 RGBA（带透明通道），OCR 只认 RGB，砍掉第 4 个通道
        img = img[:, :, :3]
    return img


def ocr_page(page, engine):
    """对单页做 OCR，返回识别出的纯文字。
    engine 是 RapidOCR 实例（创建一次、复用全部页面）。"""
    img = render_page(page)      # 先渲染成图片
    result, _ = engine(img)      # 识别；result = [[框坐标, 文字, 置信度], ...]
    if not result:
        return ""
    # 只要每行的文字部分（line[1]），用换行符拼回整页文字
    return "\n".join([line[1] for line in result])


def extract_pages(pdf_path):
    """按页提取 PDF 文字，返回 [(页码, 文字), ...]。
    优先读缓存；没有缓存才逐页提取（文字版直接读，扫描版走 OCR）；结果落盘缓存。"""
    # ---------- 1. 有缓存直接返回（改 chunk_size 重跑时走这里，秒开） ----------
    if os.path.exists(OCR_JSON):
        print(f"📄 发现缓存文件 {OCR_JSON}，直接加载（跳过重识别）")
        with open(OCR_JSON, encoding="utf-8") as f:
            data = json.load(f)
        print(f"   缓存共 {len(data)} 页文字")
        return [(d["page"], d["text"]) for d in data]

    # ---------- 2. 无缓存：逐页提取（能提文字就提，提不出就 OCR） ----------
    print("📖 正在读取 PDF ...")
    doc = fitz.open(pdf_path)
    engine = None          # OCR 引擎延迟加载（懒加载）：万一整本都是文字版就不用白初始化
    n_ocr = 0              # 统计有多少页走了 OCR（仅供打印汇报）
    pages_data = []        # 收集结果，每项 = {"page": 页码, "text": 文字}
    for i, page in enumerate(doc):
        text = page.get_text().strip()          # 先尝试直接提取文字
        if len(text) < MIN_TEXT_LEN:            # 文字太少 → 这页是扫描图片
            if engine is None:                  # 第一次遇到扫描页时才创建引擎
                print("🔎 检测到扫描页，正在加载 OCR 引擎（首次初始化约 1 分钟）...")
                engine = RapidOCR()
            text = ocr_page(page, engine).strip()  # 渲染成图片 → OCR 识别
            n_ocr += 1
        if text:                                # 空白页直接跳过，不进知识库
            pages_data.append({"page": i + 1, "text": text})  # 页码从 1 开始数
        if (i + 1) % 10 == 0:                   # 每 10 页报一次进度（OCR 慢，给用户反馈）
            print(f"   已处理 {i + 1}/{len(doc)} 页 ...")
    doc.close()
    print(f"   共提取 {len(pages_data)} 页（其中 {n_ocr} 页通过 OCR 识别）")

    # ---------- 3. 落盘缓存：OCR 昂贵，只此一次 ----------
    with open(OCR_JSON, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, ensure_ascii=False, indent=1)
    print(f"💾 每页文字已缓存到 {OCR_JSON}（下次运行直接加载）")

    return [(d["page"], d["text"]) for d in pages_data]


def main():
    # ============ 第 1 步：提取文字（带页码）============
    pages = extract_pages(PDF_PATH)

    # 防御性检查：OCR 后还是几乎没文字，说明识别失败，没必要继续浪费算力
    if len(pages) < 3:
        print("⚠️ 警告：几乎没提取到文字！请检查 PDF 或调低 MIN_TEXT_LEN。")
        return

    # ============ 第 2 步：按页切分【文档切分】============
    print("✂️  正在切分 ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,       # 片段长度上限
        chunk_overlap=CHUNK_OVERLAP, # 相邻片段重叠字数
    )
    # Recursive 的含义：优先按段落切，切不齐退到句子、再退到字数硬切——
    # 所以 chunk_size 是"天花板"而不是"尺子"，片段都尽量在语义边界处结束。
    #
    # 关键设计：【按页切分】——一页一页送进 splitter，
    # 切出的片段必定属于该页，页码绝不会标错。
    chunks, metadatas = [], []
    for page_num, text in pages:
        for c in splitter.split_text(text): # 一页一页送进去切
            chunks.append(c)                        # 片段文字
            metadatas.append({"page": page_num})    # 与上面按下标一一对应：第i个文字 ↔ 第i个页码
    print(f"   切出 {len(chunks)} 个片段")

    # ============ 第 3 步：向量化【Embedding】============
    print("🧠 正在加载 Embedding 模型 ...")
    model = SentenceTransformer(EMBED_MODEL)
    # encode：把每段文字变成一个 1024 维的向量（一串数字）。
    # 语义相近的文字，向量在空间中距离就近——这是"语义检索"的数学基础。
    print("🔢 正在计算向量 ...")
    vectors = model.encode(chunks, show_progress_bar=True)

    # ============ 第 4 步：存入 Chroma【题目考点：向量库】============
    print("💾 正在存入向量库 ...")
    client = chromadb.PersistentClient(path=DB_DIR)  # Persistent=持久化，数据写磁盘，关程序不丢
    # 先删同名旧库再新建：同一参数下重跑 = 干净重建；
    # 第一次运行时库里还没有集合，删除会报错 → 用 try/except 容忍"不存在"
    try:
        client.delete_collection("course_notes")
    except Exception:
        pass
    # 必须指定 cosine（余弦距离）：Chroma 默认是 L2，数值含义不同，
    # 会导致 ask.py 里 "相似度 = 1 - 距离" 的换算失效、阈值拦截误伤
    collection = client.create_collection("course_notes", metadata={"hnsw:space": "cosine"})
    collection.add(
        documents=chunks,                # ① 片段原文   → 检索命中后拼进 Prompt 给大模型看
        embeddings=vectors.tolist(),     # ② 向量       → 检索时按向量距离找最近的
        ids=[f"chunk-{i}" for i in range(len(chunks))],  # ③ 唯一编号（去重/更新用）
        metadatas=metadatas,             # ④ 页码等元数据 → 回答时标注出处
    )

    # ============ 第 5 步：验收 ============
    print("\n✅ 知识库建成！抽查一个片段：")
    print("-" * 50)
    print(f"[第 {metadatas[0]['page']} 页] {chunks[0][:150]} ...")
    print("-" * 50)
    print("下一步：运行  python ask.py  开始提问")


if __name__ == "__main__":
    main()
