# -*- coding: utf-8 -*-
"""
ask.py —— 课程资料问答助手（RAG 在线问答 · 完整版）
========================================================================
完整流水线（进阶全开状态）：

    学生提问
      → ⓪ 问题改写【进阶④】：结合对话历史，把"那它的缺点呢？"这类追问改写成独立问题
      → ① 混合召回【进阶③】：向量检索 Top-20 ∪ BM25 关键词检索 Top-20
                              → RRF 倒数排名融合 → 候选 Top-20
      → ② 重排序【进阶②】：bge-reranker 逐对精读打分 → 取前 3
      → ③ 置信度太低？→ 答"资料中未提及"（防幻觉·检索层）
      → ④ 拼 Prompt 发给 DeepSeek（防幻觉·Prompt 层约束）
      → ⑤ 输出带页码标注的答案，并写入对话历史

运行时命令（不用重启程序）：
    mode     开/关 rerank 精排（朴素 RAG ↔ rerank 对比演示）
    bm25     开/关 BM25 混合检索（纯向量 ↔ 混合检索对比演示）
    rewrite  开/关问题改写（单轮 ↔ 多轮追问对比演示）
    history  查看对话历史（短期记忆）　clear 清空历史　q 退出

前提：先运行 build_kb.py 建好知识库，并在 .env 文件里写好 DEEPSEEK_API_KEY。
"""

import os

# ---------------------------------------------------------------------------
# 环境变量必须在导入 huggingface 相关库【之前】设置才生效
# ---------------------------------------------------------------------------
# 模型缓存放项目文件夹里的 hf_cache（用脚本所在目录定位，文件夹移动/改名也不会再失效）
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 模型已下载到本地，离线加载，防止 hf-mirror 抽风卡死启动

import sys
from dotenv import load_dotenv  # 从项目文件夹的 .env 文件读取配置（需先创建 .env）
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI  # DeepSeek 兼容 OpenAI 接口格式，直接用官方 SDK 即可

# ========== 参数区（做对比实验时和 build_kb.py 同步修改） ==========
# 必须和 build_kb.py 里建的库一致：这两个值只是用来拼出库文件夹的名字，
# 问答程序据此找到对应的向量库
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DB_DIR = f"./chroma_db_size{CHUNK_SIZE}_overlap{CHUNK_OVERLAP}"
EMBED_MODEL = "BAAI/bge-m3"   # 必须和建库时用同一个模型，否则向量空间不一致，检索全错
TOP_K = 3                     # 【题目考点】最终进 Prompt 的片段数
SIM_THRESHOLD = 0.5           # 【防幻觉·朴素模式】余弦相似度阈值（建库时已指定 cosine）
                              # 0.5 的取值依据：实测正样本 Top-1 普遍 ≥0.6，负样本多在 0.4~0.5

# ---- 进阶② 重排序 ----
USE_RERANK = True             # 启动默认是否开 rerank
CANDIDATE_N = 20              # 粗筛候选数：给 rerank 留选择空间
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # 与 bge-m3 同门的开源精排模型（已下载到 hf_cache）
RERANK_THRESHOLD = 0.0        # rerank 分数阈值（相关度 logits，>0 相关 / <0 无关）
                              # 校准依据（实测）：正样本"关系模型"+4.388；
                              # 沾边负样本"Python爬网页"-2.475（朴素版余弦0.53会漏）；
                              # 无关样本"食堂开门"-8.264。正负在 0 两侧分离清晰，故取 0.0

# ---- 进阶③ BM25 混合检索 ----
USE_BM25 = True               # 启动默认是否开 BM25 混合检索
BM25_TOP_N = 20               # BM25 一路取前 20 名
RRF_K = 60                    # RRF（倒数排名融合）常数，业界常用 60

# ---- 进阶④ 多轮追问（问题改写）----
USE_REWRITE = True            # 是否启用多轮问题改写
MAX_HISTORY = 3               # 最多记住最近几轮问答（短期记忆窗口）
# ===================================================================

# ---------------------------------------------------------------------------
# 【本系统的灵魂】发给 DeepSeek 的完整指令模板。
# 它做了三件关键的事：
#   1. 角色设定（"课程助教"）→ 稳定回答风格
#   2. 核心约束（"严格根据片段回答，没有就说未提及"）→ 防幻觉的 Prompt 层
#   3. 输出格式（"小括号标注第几页"）→ 出处标注功能是被"要求"出来的
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """你是课程助教。请严格根据下面的讲义片段回答问题。
如果片段中没有答案，必须回答"资料中未提及"，不允许编造。

{context}

【学生问题】
{question}

要求：
1. 回答简洁准确，完全基于上面的片段；
2. 在答案中用小括号标注信息来自第几页，例如（第12页）；
3. 多个片段都用到时分别标注。"""

# ---------------------------------------------------------------------------
# 【进阶④】问题改写模板：把依赖上下文的追问（如"那它的缺点呢？"）改写成独立问题。
# 由 DeepSeek 完成改写——它读过对话历史，知道"它/那/之前说的"指什么。
# ---------------------------------------------------------------------------
REWRITE_TEMPLATE = """下面是一段师生对话历史和学生的最新提问。

【对话历史】
{history}

【最新提问】
{question}

如果最新提问依赖对话历史（包含"它""那""这个""之前说的"等指代或省略），
请把它改写成不依赖上下文的独立完整问题；否则原样返回。
只输出改写后的问题本身，不要输出任何解释。"""


def build_context(docs, metadatas):
    """把检索到的片段拼成 Prompt 里的资料部分。每个片段前面带页码。"""
    parts = []
    for doc, meta in zip(docs, metadatas):
        parts.append(f"【讲义片段 · 第{meta['page']}页】\n{doc}")
    return "\n\n".join(parts)


def rewrite_question(client, question, history):
    """【进阶④】用 DeepSeek 把依赖上下文的追问改写成独立问题。
    history: [{"q": 问题, "a": 回答}, ...]，只取最近 MAX_HISTORY 轮。
    返回改写后的问题（不依赖上下文的问题会被原样返回）。"""
    if not history:
        return question
    hist_text = "\n".join(
        f"问：{h['q']}\n答：{h['a'][:100]}" for h in history[-MAX_HISTORY:]
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content":
                   REWRITE_TEMPLATE.format(history=hist_text, question=question)}],
        temperature=0.0,  # 改写任务要确定，不要发挥
    )
    return resp.choices[0].message.content.strip()


def rrf_merge(vec_ids, bm25_ids, k=RRF_K):
    """RRF（Reciprocal Rank Fusion）倒数排名融合：
    每个片段的得分 = Σ 1/(k + 它在各路排名)。两路都召回的片段自然靠前。
    用排名而不用原始分数，是为了避开"向量相似度和BM25分数尺度不同"的问题。"""
    rrf = {}
    for rank, cid in enumerate(vec_ids, start=1):      # start=1：排名从第1名开始
        rrf[cid] = rrf.get(cid, 0) + 1 / (k + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        rrf[cid] = rrf.get(cid, 0) + 1 / (k + rank)
    return sorted(rrf, key=rrf.get, reverse=True)      # 按融合分从高到低


def retrieve_candidates(question, collection, model, bm25, bm25_index):
    """混合召回：向量检索 + BM25 检索 → RRF 融合 → 返回 CANDIDATE_N 个候选。

    bm25_index: {"ids": [...], "docs": [...], "metas": [...]}，启动时从 Chroma 读全量建好的。
    返回 (docs, metadatas, best_vec_sim, fusion_info)：
      best_vec_sim 是向量一路 Top-1 的余弦相似度；
      fusion_info 是一句可读的融合统计（BM25 新捞回多少候选），用于观察 BM25 是否起作用。
    """
    # 向量一路：bge 官方推荐在问题前加查询指令前缀
    q_vec = model.encode(["为这个句子生成表示以用于检索相关文章：" + question])
    vec = collection.query(query_embeddings=q_vec.tolist(), n_results=CANDIDATE_N)
    vec_ids = vec["ids"][0]
    best_vec_sim = 1 - vec["distances"][0][0]  # 向量 Top-1 的余弦相似度

    if bm25 is None:
        # 纯向量模式：直接按向量顺序取候选
        return vec["documents"][0], vec["metadatas"][0], best_vec_sim, "纯向量模式"

    # BM25 一路：中文要先分词（jieba），再按词频统计打分
    import jieba
    scores = bm25.get_scores(jieba.lcut(question))
    top_idx = np.argsort(scores)[::-1][:BM25_TOP_N]
    bm25_ids = [bm25_index["ids"][i] for i in top_idx]

    # RRF 融合两路排名，取融合分最高的 CANDIDATE_N 个
    merged = rrf_merge(vec_ids, bm25_ids)[:CANDIDATE_N]
    vec_set = set(vec_ids)
    n_bm25_only = sum(1 for c in merged if c not in vec_set)  # BM25 从向量Top-20之外捞回的候选数
    fusion_info = f"RRF融合：BM25新捞回 {n_bm25_only} 个候选（向量Top-{CANDIDATE_N}之外）"
    pos = {cid: i for i, cid in enumerate(bm25_index["ids"])}  # id → 下标
    docs = [bm25_index["docs"][pos[c]] for c in merged]
    metas = [bm25_index["metas"][pos[c]] for c in merged]
    return docs, metas, best_vec_sim, fusion_info


def main():
    # ============ 第 1 步：读取 API Key ============
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("❌ 找不到 DEEPSEEK_API_KEY。请在项目文件夹新建 .env 文件，内容一行：")
        print('   DEEPSEEK_API_KEY=sk-你的key')
        print("   key 在 https://platform.deepseek.com 注册获取，充值几元即可")
        sys.exit(1)

    # ============ 第 2 步：加载零件 + 建 BM25 索引 ============
    print("📚 加载知识库 ...", flush=True)
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    model = SentenceTransformer(EMBED_MODEL)
    chroma = chromadb.PersistentClient(path=DB_DIR)
    collection = chroma.get_collection("course_notes")  # 只读打开已有知识库

    bm25 = None
    bm25_index = None
    if USE_BM25:
        # BM25 索引需要全量片段文本（启动时一次性从 Chroma 读出，之后常驻内存）
        from rank_bm25 import BM25Okapi
        import jieba
        print("🔤 正在构建 BM25 索引（中文分词，约 1 分钟）...", flush=True)
        all_data = collection.get()  # 读出全部片段：ids / documents / metadatas
        tokenized = [jieba.lcut(t) for t in all_data["documents"]]
        bm25 = BM25Okapi(tokenized)
        bm25_index = {"ids": all_data["ids"],
                      "docs": all_data["documents"],
                      "metas": all_data["metadatas"]}
        print(f"   BM25 索引就绪（{len(tokenized)} 个片段）", flush=True)

    reranker = None
    if USE_RERANK:
        from FlagEmbedding import FlagReranker
        print("⚖️  正在加载 rerank 模型 ...", flush=True)
        reranker = FlagReranker(RERANK_MODEL, use_fp16=False)
        print("   rerank 模型就绪", flush=True)

    use_rerank = USE_RERANK
    use_bm25 = USE_BM25
    use_rewrite = USE_REWRITE
    history = []  # 【进阶④】短期记忆：保存最近几轮问答 [{"q":问题, "a":回答}, ...]
    print(f"✅ 就绪。rerank={'开' if use_rerank else '关'} | bm25={'开' if use_bm25 else '关'}"
          f" | 改写={'开' if use_rewrite else '关'}"
          f"。命令：mode/bm25/rewrite 切换，history 看历史，clear 清历史，q 退出\n", flush=True)

    # ============ 对话主循环（进阶④起支持多轮追问） ============
    while True:
        question = input("🙋 问题：").strip()
        if question.lower() == "q":
            break
        if question.lower() == "mode":
            use_rerank = not use_rerank
            print(f"⚙️  rerank 已{'开启' if use_rerank else '关闭'}\n")
            continue
        if question.lower() == "bm25":
            if bm25 is None:
                print("⚠️  本次启动未建 BM25 索引，无法开启（需重启并把 USE_BM25 设为 True）\n")
                continue
            use_bm25 = not use_bm25
            print(f"⚙️  BM25 混合检索已{'开启' if use_bm25 else '关闭（纯向量）'}\n")
            continue
        if question.lower() == "rewrite":
            use_rewrite = not use_rewrite
            print(f"⚙️  问题改写已{'开启' if use_rewrite else '关闭'}\n")
            continue
        if question.lower() == "history":
            # 查看短期记忆里保存了什么——题目进阶点：记忆可见/可管理
            if not history:
                print("（暂无历史）\n")
            else:
                for i, h in enumerate(history, 1):
                    print(f"  [{i}] 问：{h['q']}\n      答：{h['a'][:80]}...")
                print()
            continue
        if question.lower() == "clear":
            history.clear()
            print("🧹 对话历史已清空\n")
            continue

        # ===== 第 2.5 步：问题改写（进阶④多轮追问）=====
        # 原始提问先留着展示用；改写后的问题才用于检索和生成
        raw_question = question
        if use_rewrite and history:
            question = rewrite_question(client, question, history)
            if question != raw_question:
                print(f"🔄 改写后的问题：{question}")

        # ===== 第 3 步：混合召回（向量 + BM25 → RRF）=====
        docs, metadatas, best_vec_sim, fusion_info = retrieve_candidates(
            question, collection, model, bm25 if use_bm25 else None, bm25_index)

        # ===== 第 3.5 步：rerank 精排（进阶②）=====
        if use_rerank:
            pairs = [[question, doc] for doc in docs]
            scores = reranker.compute_score(pairs)  # 分数越高越相关
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
            docs = [docs[i] for i in order]
            metadatas = [metadatas[i] for i in order]
            best_score = scores[order[0]]
        else:
            # 朴素模式：按召回顺序取前 TOP_K，用余弦相似度做置信度
            docs, metadatas = docs[:TOP_K], metadatas[:TOP_K]
            best_score = best_vec_sim

        # ===== 第 4 步：防幻觉拦截（检索层）=====
        threshold = RERANK_THRESHOLD if use_rerank else SIM_THRESHOLD
        print(f"🔍 检索置信度：{best_score:.3f}（阈值 {threshold}）"
              f" | 向量Top-1相似度 {best_vec_sim:.3f} | {fusion_info}")
        for doc, meta in zip(docs, metadatas):
            print(f"   · 第{meta['page']}页：{doc[:60]}...")

        if best_score < threshold:
            print("\n🤖 回答：资料中未提及。\n")
            continue

        # ===== 第 5 步：拼 Prompt 发给大模型生成【题目考点】=====
        prompt = PROMPT_TEMPLATE.format(
            context=build_context(docs, metadatas),
            question=question,
        )
        print("\n🤖 正在生成 ...")
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,  # 压低温度，忠于资料
        )
        answer = resp.choices[0].message.content
        print(f"\n💡 回答：{answer}\n")
        print("-" * 60)

        # ===== 第 5.5 步：写入短期记忆（进阶④）=====
        # 只记最近 MAX_HISTORY 轮，防止历史过长稀释改写的准确性
        history.append({"q": raw_question, "a": answer})
        if len(history) > MAX_HISTORY:
            history.pop(0)


if __name__ == "__main__":
    main()
