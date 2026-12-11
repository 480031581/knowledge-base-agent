# -*- coding: utf-8 -*-
"""
experiment.py —— chunk_size 对比实验脚本
========================================================================
功能：自动对多个不同 chunk_size 建成的知识库，批量跑测试集并统计指标。

自动计算的指标：
  - 检索命中率（主指标）：golden_page 是否出现在 Top-k 检索结果中
    （type=positive 的题才算；negative 题单独统计拦截情况）
  - 负样本拦截率（辅助）：negative 题的 Top-1 相似度是否低于阈值（被正确拦截）
  - Top-1 平均相似度（参考）

使用步骤：
  1. 先用 build_kb.py 分别以 CHUNK_SIZE = 200 / 500 / 1000 建好库
     （overlap 保持 50；每建一个改一次数字跑一次）
  2. 核对 test_questions.csv 里每题的 golden_page（翻书确认标准答案在哪页，
     不确定的先空着，脚本会提示，别编）
  3. 运行  python experiment.py
  4. 结果打印在屏幕上，并存入 experiment_results.csv（这就是报告的原始数据）
"""

import os

os.environ.setdefault("HF_HOME", r"E:\48003\Desktop\新建文件夹\hf_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import csv
import chromadb
from sentence_transformers import SentenceTransformer

# ========== 参数 ==========
CHUNK_SIZES = [200, 500, 1000, 1500]  # 要对比的 chunk_size 列表（库必须先建好）
CHUNK_OVERLAP = 50               # 必须与建库时一致
TOP_K = 3                        # 与 ask.py 一致
SIM_THRESHOLD = 0.5              # 与 ask.py 一致（取值依据见 ask.py 注释：正负样本分布校准）
TEST_SET = "test_questions.csv"
EMBED_MODEL = "BAAI/bge-m3"
RESULT_CSV = "experiment_results.csv"
# ===========================


def load_questions():
    """读取测试集，返回 [{'question','golden_page','type'}, ...]"""
    with open(TEST_SET, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["golden_page"] = int(r["golden_page"]) if r["golden_page"].strip() else None
    return rows


def run_one_config(size, questions, model):
    """对一个知识库跑全部测试题，返回逐题结果和汇总指标"""
    db_dir = f"./chroma_db_size{size}_overlap{CHUNK_OVERLAP}"
    if not os.path.exists(db_dir):
        print(f"⚠️ 找不到 {db_dir}，请先用 build_kb.py 以 CHUNK_SIZE={size} 建库！")
        return None

    chroma = chromadb.PersistentClient(path=db_dir)
    collection = chroma.get_collection("course_notes")

    results = []
    n_hit = n_pos = 0          # 正样本：命中数 / 总数
    n_blocked = n_neg = 0      # 负样本：被阈值拦截数 / 总数
    sim_sum = 0

    for q in questions:
        qvec = model.encode(["为这个句子生成表示以用于检索相关文章：" + q["question"]])
        res = collection.query(query_embeddings=qvec.tolist(), n_results=TOP_K)

        pages = [m["page"] for m in res["metadatas"][0]]
        best_sim = 1 - res["distances"][0][0]
        sim_sum += best_sim

        hit = (q["golden_page"] is not None and q["golden_page"] in pages)
        blocked = best_sim < SIM_THRESHOLD

        if q["type"] == "positive":
            n_pos += 1
            n_hit += 1 if hit else 0
        else:
            n_neg += 1
            n_blocked += 1 if blocked else 0

        results.append({
            "chunk_size": size,
            "question": q["question"],
            "type": q["type"],
            "golden_page": q["golden_page"] or "",
            "top_pages": "/".join(map(str, pages)),
            "hit": hit if q["type"] == "positive" else "",
            "best_sim": f"{best_sim:.3f}",
            "blocked": blocked if q["type"] == "negative" else "",
        })

    summary = {
        "chunk_size": size,
        "hit_rate": f"{n_hit / n_pos:.1%}" if n_pos else "N/A",
        "neg_block_rate": f"{n_blocked / n_neg:.1%}" if n_neg else "N/A",
        "avg_sim": f"{sim_sum / len(questions):.3f}",
        "n_chunks": collection.count(),
    }
    return results, summary


def main():
    questions = load_questions()
    print(f"📋 测试集：{len(questions)} 题"
          f"（{sum(1 for q in questions if q['type'] == 'positive')} 正 / "
          f"{sum(1 for q in questions if q['type'] == 'negative')} 负）\n")

    # golden_page 为空的正样本题要提醒（命中率算不了）
    missing = [q["question"] for q in questions
               if q["type"] == "positive" and q["golden_page"] is None]
    if missing:
        print(f"⚠️ 有 {len(missing)} 道正样本题没填 golden_page，命中率统计会跳过它们：")
        for m in missing:
            print(f"   · {m}")
        print("（建议翻书核对后填入 test_questions.csv 再跑）\n")

    print("🧠 加载 Embedding 模型 ...")
    model = SentenceTransformer(EMBED_MODEL)

    all_rows, summaries = [], []
    for size in CHUNK_SIZES:
        print(f"🔬 正在测试 chunk_size={size} ...")
        out = run_one_config(size, questions, model)
        if out is None:
            continue
        rows, summary = out
        all_rows += rows
        summaries.append(summary)
        print(f"   命中率 {summary['hit_rate']} | 负样本拦截率 {summary['neg_block_rate']}"
              f" | 平均相似度 {summary['avg_sim']} | 片段数 {summary['n_chunks']}\n")

    # 汇总表（直接复制进实验报告）
    print("=" * 70)
    print("汇总表（可粘贴到报告）")
    print("=" * 70)
    print(f"{'chunk_size':>10} | {'命中率':>8} | {'负样本拦截率':>10} | {'平均相似度':>8} | {'片段数':>6}")
    for s in summaries:
        print(f"{s['chunk_size']:>10} | {s['hit_rate']:>8} | {s['neg_block_rate']:>10}"
              f" | {s['avg_sim']:>8} | {s['n_chunks']:>6}")

    # 逐题明细落盘
    with open(RESULT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n💾 逐题明细已保存到 {RESULT_CSV}")


if __name__ == "__main__":
    main()
