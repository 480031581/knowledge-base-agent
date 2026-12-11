# -*- coding: utf-8 -*-
"""
app.py —— 课程资料问答助手 · 网页版界面（Gradio）
====================================================================
分工说明（答辩时这么讲）：

    ask.py  ＝ 引擎：检索 + 防幻觉 + 生成 + 多轮改写，全部核心逻辑都在这里
    app.py  ＝ 仪表盘：一个网页外壳，把引擎的能力可视化展示出来

本文件【不重复写任何检索逻辑】，需要的零件全部从 ask.py 直接 import。
这样答辩演示时：先讲 ask.py 的流程，再打开网页现场演示效果。

运行前提：
    1. 先用 build_kb.py 建好知识库（本文件只读打开）；
    2. .env 里写好 DEEPSEEK_API_KEY；
    3. 启动：python app.py，浏览器自动打开 http://127.0.0.1:7860 。
    4. ⚠️ 同一时间只能有一个程序打开向量库，
       跑 app.py 之前请先退出 ask.py（否则会卡在加载知识库）。
"""

import os

# 环境变量必须在导入 huggingface 相关库之前设置（ask.py 里也有同样两行，双保险）
# 模型缓存放项目文件夹里的 hf_cache（用脚本所在目录定位，文件夹移动/改名也不会再失效）
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # 关掉联网统计，防止启动时网络请求挂住
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 模型已全部下载到本地，彻底断网加载，防止 hf-mirror 抽风卡死启动

import sys
import gradio as gr
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

# ---------------------------------------------------------------------------
# 从引擎（ask.py）导入现成零件 —— 检索、改写、拼 Prompt 的逻辑一行都不重写
# ---------------------------------------------------------------------------
from ask import (
    EMBED_MODEL, DB_DIR, TOP_K, RERANK_MODEL,     # 模型与知识库配置
    SIM_THRESHOLD, RERANK_THRESHOLD,               # 两套置信度阈值
    PROMPT_TEMPLATE,                               # 发给 DeepSeek 的指令模板
    build_context, rewrite_question, retrieve_candidates,  # 三个核心函数
)

# ===========================================================================
# 第 1 步：启动时一次性加载全部零件（之后每个问题都复用，不再重复加载）
# ===========================================================================
load_dotenv()
api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    print("❌ 找不到 DEEPSEEK_API_KEY，请在项目文件夹的 .env 文件里配置。")
    sys.exit(1)

print("📚 正在加载知识库与模型（首次约 1-2 分钟）...", flush=True)
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
model = SentenceTransformer(EMBED_MODEL)                       # 文本→向量
chroma = chromadb.PersistentClient(path=DB_DIR)
collection = chroma.get_collection("course_notes")             # 只读打开向量库

# BM25 索引：从向量库读出全量片段文本，启动时建一次，常驻内存
from rank_bm25 import BM25Okapi
import jieba
all_data = collection.get()
bm25 = BM25Okapi([jieba.lcut(t) for t in all_data["documents"]])
bm25_index = {"ids": all_data["ids"],
              "docs": all_data["documents"],
              "metas": all_data["metadatas"]}
print(f"   BM25 索引就绪（{len(all_data['documents'])} 个片段）", flush=True)

from FlagEmbedding import FlagReranker
reranker = FlagReranker(RERANK_MODEL, use_fp16=False)          # 精排模型
print("✅ 全部就绪，网页即将打开", flush=True)


# ===========================================================================
# 第 2 步：回答一次提问（和 ask.py 主循环是同一条流水线）
# ===========================================================================
def answer(question, use_rerank, use_bm25, use_rewrite, history):
    """网页端每问一个问题，就调用一次本函数。
    参数里的 history 是短期记忆（多轮追问改写用），由 Gradio 的 State 保管。"""
    # ---- ⓪ 问题改写（多轮追问）：依赖上下文的追问先改写成独立问题 ----
    raw_question = question
    rewritten = ""
    if use_rewrite and history:
        question = rewrite_question(client, question, history)
        if question != raw_question:
            rewritten = f"🔄 改写后的问题：{question}"

    # ---- ① 混合召回：向量 + BM25 → RRF 融合，取 20 个候选 ----
    docs, metadatas, best_vec_sim, fusion_info = retrieve_candidates(
        question, collection, model,
        bm25 if use_bm25 else None, bm25_index)

    # ---- ② rerank 精排取前 TOP_K，或朴素模式直接取前 TOP_K ----
    if use_rerank:
        pairs = [[question, doc] for doc in docs]
        scores = reranker.compute_score(pairs)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
        docs = [docs[i] for i in order]
        metadatas = [metadatas[i] for i in order]
        best_score = scores[order[0]]
    else:
        docs, metadatas = docs[:TOP_K], metadatas[:TOP_K]
        best_score = best_vec_sim

    # ---- ③ 防幻觉拦截：置信度低于阈值就拒答 ----
    threshold = RERANK_THRESHOLD if use_rerank else SIM_THRESHOLD
    debug = (f"{rewritten}\n🔍 检索置信度：{best_score:.3f}（阈值 {threshold}）"
             f" | 向量Top-1相似度 {best_vec_sim:.3f}\n{fusion_info}\n\n"
             f"—— 进入生成的片段 ——\n")
    for doc, meta in zip(docs, metadatas):
        debug += f"· 第{meta['page']}页：{doc[:80]}...\n"

    if best_score < threshold:
        reply = "资料中未提及。"
        # 被拦截的问题不进历史（避免脏记忆污染后续追问改写）
        return debug, reply, history

    # ---- ④ 拼 Prompt 发给 DeepSeek 生成带页码的回答 ----
    prompt = PROMPT_TEMPLATE.format(context=build_context(docs, metadatas),
                                    question=question)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    reply = resp.choices[0].message.content

    # ---- ⑤ 写入短期记忆（最多记最近 3 轮），供下一轮追问改写使用 ----
    history.append({"q": raw_question, "a": reply})
    if len(history) > 3:
        history.pop(0)
    return debug, reply, history


# ===========================================================================
# 第 3 步：搭网页界面（Gradio Blocks）
# ===========================================================================
with gr.Blocks(title="课程资料问答助手") as demo:
    gr.Markdown("# 📖 课程资料问答助手（RAG）\n"
                "提问后系统会检索讲义相关片段，生成**标注页码**的回答；"
                "资料里没有的内容会回答“资料中未提及”。")

    with gr.Row():
        cb_rerank = gr.Checkbox(label="rerank 精排", value=True)
        cb_bm25 = gr.Checkbox(label="BM25 混合检索", value=True)
        cb_rewrite = gr.Checkbox(label="多轮追问改写", value=True)

    chatbot = gr.Chatbot(label="对话", height=380)  # Gradio 6 起 messages 格式为默认
    state = gr.State([])   # 短期记忆：[{"q":..., "a":...}, ...]，存在浏览器会话里

    with gr.Row():
        question = gr.Textbox(label="🙋 问题", placeholder="例如：什么是第三范式（3NF）？",
                              scale=4)
        submit = gr.Button("提问", variant="primary", scale=1)

    with gr.Accordion("🔧 检索过程（答辩演示用：能看到改写、置信度、进入生成的片段）",
                      open=False):
        debug_box = gr.Textbox(label="", lines=10, interactive=False)

    clear = gr.Button("🧹 清空对话")

    # 点击"提问"或按回车 → 走一遍流水线 → 更新对话框、调试面板和记忆
    def on_ask(q, r, b, w, hist, chat):
        if not q.strip():
            return chat, "", hist
        debug, reply, hist = answer(q, r, b, w, hist)
        chat = chat + [{"role": "user", "content": q},
                       {"role": "assistant", "content": reply}]
        return chat, debug, hist

    submit.click(on_ask,
                 [question, cb_rerank, cb_bm25, cb_rewrite, state, chatbot],
                 [chatbot, debug_box, state])
    question.submit(on_ask,
                    [question, cb_rerank, cb_bm25, cb_rewrite, state, chatbot],
                    [chatbot, debug_box, state])

    # 清空对话 = 清对话框 + 清短期记忆
    clear.click(lambda: ([], [], []), None, [chatbot, debug_box, state])

if __name__ == "__main__":
    print("🚀 正在启动网页服务 ...", flush=True)
    demo.launch(server_name="127.0.0.1")   # 自动打开浏览器；局域网演示可改 0.0.0.0
