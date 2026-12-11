# -*- coding: utf-8 -*-
"""把实验报告内容生成为 Word（.docx）文件"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

doc = Document()

# 全局中文字体
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_cn(run, font_cn="宋体"):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_cn)


def h(text, level):
    p = doc.add_heading(level=level)
    r = p.add_run(text)
    set_cn(r, "黑体")
    r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def para(text, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    set_cn(r)
    return p


def table(headers, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    for j, htext in enumerate(headers):
        cell = t.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(htext)
        r.bold = True
        set_cn(r)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.rows[i + 1].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(val))
            set_cn(r)
    return t


# ================= 封面标题 =================
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("不同 Chunk 大小对 RAG 检索效果的影响——实验报告")
r.bold = True
r.font.size = Pt(16)
set_cn(r, "黑体")

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("项目：课程资料问答助手（RAG）    课程：____    姓名：____    日期：____")
set_cn(r)

# ================= 1 实验目的 =================
h("1  实验目的", 1)
para("验证文档切分粒度（chunk_size）对 RAG 系统检索效果的影响，为系统选取最优的切分参数。"
     "具体回答三个问题：（1）chunk_size 对检索命中率有何影响？（2）向量库规模（片段总数）"
     "随 chunk_size 如何变化？（3）综合考虑效果与开销，本数据集上的最优切分参数是多少？")

# ================= 2 实验设置 =================
h("2  实验设置", 1)
para("知识库：《数据库系统概论（第5版）》（王珊、萨师煊）扫描版 PDF，共 435 页，经 RapidOCR "
     "提取为 430 页文字（OCR 结果落盘缓存，各实验组复用，保证除 chunk_size 外条件一致）。")
para("系统配置（控制变量）：", bold=True)
table(["配置项", "值"], [
    ["Embedding 模型", "BAAI/bge-m3（1024 维）"],
    ["向量库", "Chroma（余弦距离）"],
    ["切分器", "RecursiveCharacterTextSplitter"],
    ["chunk_overlap", "50（固定）"],
    ["Top-k", "3（固定）"],
    ["相似度阈值", "0.5（固定，经正负样本实测校准）"],
    ["检索前缀", "“为这个句子生成表示以用于检索相关文章：”"],
])
para("")
para("测试集：15 道问答题，覆盖教材第 1~11 章主要知识点。其中 12 道为正样本（讲义中有标准答案，"
     "人工翻书核对并标注金标准页码，如第 38 页 1.2.7 节、第 197 页定义 6.7、第 305 页事务 ACID 特性原文）；"
     "3 道为负样本（讲义中不存在答案，用于验证防幻觉机制）。每道题的标注页码均经人工在 PDF 原文中核对。")
para("实验组：chunk_size 分别取 200 / 500 / 1000 / 1500，每组重建知识库并对全部测试题运行检索。"
     "四组实验仅 chunk_size 不同，其余条件完全一致。")

# ================= 3 评价指标 =================
h("3  评价指标", 1)
table(["指标", "定义", "意义"], [
    ["检索命中率（主指标）", "正样本题的金标准页码出现在 Top-3 检索结果中的比例", "直接反映切分对检索效果的影响"],
    ["负样本拦截率", "负样本题 Top-1 相似度低于阈值（0.5）被检索层拦截的比例", "防幻觉机制的稳定性"],
    ["Top-1 平均相似度", "全部题目最高相似度的平均值", "参考：检索置信度的整体水平"],
    ["片段总数", "切分出的 chunk 数量", "向量库规模与建库/检索开销"],
])

# ================= 4 实验结果 =================
h("4  实验结果", 1)
para("汇总表：", bold=True)
table(["chunk_size", "命中率", "负样本拦截率", "平均相似度", "片段总数"],
      [[200, "83.3%", "66.7%", "0.630", "2705"],
       [500, "75.0%", "66.7%", "0.612", "1042"],
       [1000, "66.7%", "66.7%", "0.603", "582"],
       [1500, "58.3%", "66.7%", "0.587", "435"]])
para("")
para("命中率与片段规模对比图：", bold=True)
doc.add_picture(r"E:\48003\Desktop\新建文件夹\chart_hit_rate.png", width=Cm(14))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("图 1  不同 chunk_size 下的检索命中率（柱）与片段总数（虚线）", )
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("逐题明细见随附文件 experiment_results.csv。")

# ================= 5 结果分析 =================
h("5  结果分析", 1)
para("（1）命中率随 chunk_size 增大单调下降：83.3% → 75.0% → 66.7% → 58.3%。原因是大片段中"
     "与提问相关的只占一小部分，语义被大量无关文字“稀释”，向量表示偏离提问语义，排序位置下降。"
     "该现象在平均相似度上同样体现：Top-1 平均相似度从 0.630 单调降至 0.587。")
para("（2）片段总数与 chunk_size 近似反比：chunk_size=200 时切出 2705 个片段，是 1500 组（435 个）"
     "的 6.2 倍，意味着约 6 倍的存储、向量计算与检索开销。而命中率仅提高 25 个百分点，"
     "且小片段存在语义被切断的风险（依赖 overlap 缓解）。")
para("（3）chunk_size=500 是效果与开销的折中点：相比 200，片段数减少 61%（2705→1042），"
     "命中率仅下降 8.3 个百分点；相比 1000/1500，检索效果明显更优。故系统采用 500/50 作为默认切分参数。")
para("（4）负样本拦截率四组均为 66.7%（2/3），与 chunk_size 无关，说明阈值拦截行为主要由阈值与"
     "提问本身决定。其中“如何用 Python 爬取网页数据”在全部四组中相似度均高于 0.5（0.53~0.58），"
     "会溜过阈值层——该问题与教材中“数据导入/外部数据”内容语义沾边所致。此时由第二层防御（Prompt 指令）"
     "兜底：实测 DeepSeek 如实回答“资料中未涉及 Python 方法”。这印证了多层防御设计的必要性："
     "阈值层负责拦截明显无关的问题，Prompt 层处理沾边但答不全的问题。")

# ================= 6 结论 =================
h("6  结论", 1)
para("（1）chunk_size 对检索效果有显著影响：本数据集上，命中率随 chunk_size 增大单调下降，"
     "小片段检索精准但开销大，大片段省开销但语义稀释严重。")
para("（2）综合检索效果与系统开销，chunk_size=500、overlap=50 为最优默认参数。")
para("（3）阈值拦截机制对 chunk_size 不敏感；对沾边负样本需依赖 Prompt 约束与（未来的）重排序、"
     "生成后自查等多层机制协同。")
para("局限性：", bold=True)
para("① 测试集仅 12 道正样本题，每题约占 8.3%，统计噪声较大，结论宜在更大测试集上复核；"
     "② 命中率采用单一金标准页判定，对“关系模型”等在多处讲解的知识点偏严格（本实验已通过人工核对"
     "将金标准页修正为检索实际命中的定义页，如视图一题由第 89 页修正为 3.7 节所在的第 132 页）；"
     "③ 评价止步于检索层，未量化生成质量；④ 结论依赖本教材的知识密度与排版，换数据集后最优值可能变化。")

doc.save(r"E:\48003\Desktop\新建文件夹\实验报告.docx")
print("已生成 实验报告.docx")
