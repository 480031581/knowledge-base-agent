# -*- coding: utf-8 -*-
"""生成实验报告的柱状图：chunk_size vs 检索命中率"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# Windows 系统中文字体（微软雅黑）
font = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams["axes.unicode_minus"] = False

sizes = ["200", "500", "1000", "1500"]
hit = [83.3, 75.0, 66.7, 58.3]
counts = [2705, 1042, 582, 435]

fig, ax1 = plt.subplots(figsize=(7, 4.2))
bars = ax1.bar(sizes, hit, color="#4C7FB8", width=0.5, label="检索命中率")
ax1.set_xlabel("chunk_size", fontproperties=font, fontsize=11)
ax1.set_ylabel("命中率（%）", fontproperties=font, fontsize=11)
ax1.set_ylim(0, 100)
for b, h in zip(bars, hit):
    ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h}%",
             ha="center", fontsize=10)
ax1.spines["top"].set_visible(False)

# 右轴：片段总数（虚线），展示开销随 chunk 增大的下降
ax2 = ax1.twinx()
ax2.plot(sizes, counts, "o--", color="#C0504D", label="片段总数")
ax2.set_ylabel("片段总数", fontproperties=font, fontsize=11, color="#C0504D")
ax2.tick_params(axis="y", labelcolor="#C0504D")
ax2.spines["top"].set_visible(False)

plt.title("不同 chunk_size 的检索命中率与片段规模", fontproperties=font, fontsize=13)
fig.tight_layout()
plt.savefig(r"E:\48003\Desktop\新建文件夹\chart_hit_rate.png", dpi=150)
print("图表已生成 chart_hit_rate.png")
