import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

PRED_DIR = "./pred/predictions"
OUT_DIR = "./pred/reports/03_jury_comparison"

models = [
    ("Jury-Ref Model-1 (3000 iter)", "jury_model1_3000", "Jury Model-1\n(3000 iter)"),
    ("Jury-Ref Model-2 (5500 iter)", "jury_model2_5500", "Jury Model-2\n(5500 iter)"),
    ("Our Model-1 (3000 iter)", "model_1", "Our Model-1\n(3000 iter)"),
    ("Our Model-2 (5500 iter)", "model_2", "Our Model-2\n(5500 iter)"),
]
phases = [("Phase 1", "test1"), ("Phase 2", "test2"), ("Phase 3", "test3")]

def calc(preds, gts):
    plcc = float(pearsonr(preds, gts)[0])
    srcc = float(spearmanr(preds, gts)[0])
    return {
        "MAE": float(mean_absolute_error(gts, preds)),
        "MSE": float(mean_squared_error(gts, preds)),
        "R2": float(r2_score(gts, preds)),
        "PLCC": plcc,
        "SRCC": srcc,
        "Score": 0.5 * (plcc + srcc),
    }

data = {m[0]: {} for m in models}
csv_rows = []

for title, slug, _ in models:
    for pname, tslug in phases:
        df = pd.read_csv(os.path.join(PRED_DIR, f"{slug}_{tslug}.csv"))
        met = calc(df["pred"].values, df["gt"].values)
        data[title][pname] = met
        csv_rows.append({"Model": title, "Phase": pname, **met})

blocks, summary_rows = [], []
for title, _, _ in models:
    p1, p2, p3 = data[title]["Phase 1"], data[title]["Phase 2"], data[title]["Phase 3"]
    lines = [
        f"==================== {title} ====================",
        f"{'Metrik':<8} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Ortalama':<12}",
        "-" * 68,
    ]
    avg_m = {}
    for k in ["MAE", "MSE", "R2", "PLCC", "SRCC"]:
        avg_m[k] = (p1[k] + p2[k] + p3[k]) / 3.0
        lines.append(f"{k:<8} | {p1[k]:<12.6f} | {p2[k]:<12.6f} | {p3[k]:<12.6f} | {avg_m[k]:<12.6f}")
    final_s = (p1["PLCC"] + p1["SRCC"] + p2["PLCC"] + p2["SRCC"] + p3["PLCC"] + p3["SRCC"]) / 6.0
    lines.append(f"Final Skor (S = (PLCC1+SRCC1+PLCC2+SRCC2+PLCC3+SRCC3)/6) : {final_s:.6f}")
    blocks.append("\n".join(lines))
    summary_rows.append({
        "Model": title,
        "Avg_MAE": avg_m["MAE"],
        "Avg_MSE": avg_m["MSE"],
        "Avg_R2": avg_m["R2"],
        "Avg_PLCC": avg_m["PLCC"],
        "Avg_SRCC": avg_m["SRCC"],
        "Final_Score_S": final_s,
    })

df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(os.path.join(OUT_DIR, "jury_vs_ours_m1_m2.csv"), index=False, float_format="%.6f")
pd.DataFrame(csv_rows).to_csv(os.path.join(OUT_DIR, "jury_vs_ours_m1_m2_phases.csv"), index=False, float_format="%.6f")

comp_txt = "==================== JÜRİ vs BİZİM MODEL-1 & MODEL-2 ÖZET TABLOSU ====================\n" + df_sum.to_string(index=False, float_format=lambda x: f"{x:.6f}")
blocks.append(comp_txt)
full_txt = "\n\n".join(blocks) + "\n"
with open(os.path.join(OUT_DIR, "jury_vs_ours_m1_m2.txt"), "w") as f:
    f.write(full_txt)
print(full_txt)

# 300 DPI Görsel (Sol: Faz Skorları + Final Skor S, Sağ: Ortalama MAE/MSE/R2/PLCC/SRCC)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)
x = np.arange(len(models))
short_names = [m[2] for m in models]

w1 = 0.19
p_colors = ["#3498db", "#2ecc71", "#f39c12"]
for idx, (pname, _) in enumerate(phases):
    vals = [data[m[0]][pname]["Score"] for m in models]
    ax1.bar(x + (idx - 1.5) * w1, vals, width=w1, label=pname, color=p_colors[idx], edgecolor="black", linewidth=0.5)

f_vals = df_sum["Final_Score_S"].values
bars_f = ax1.bar(x + 1.5 * w1, f_vals, width=w1, label="Final Skor (S)", color="#d62728", edgecolor="black", linewidth=0.6)
for b in bars_f:
    h = b.get_height()
    ax1.text(b.get_x() + b.get_width()/2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b00000")

ax1.set_xticks(x)
ax1.set_xticklabels(short_names, fontsize=9, fontweight="bold")
ax1.set_ylim(0.65, 0.96)
ax1.set_ylabel("Skor = (PLCC + SRCC) / 2")
ax1.set_title("Faz Bazlı Skorlar ve Final Skor (S)", fontweight="bold")
ax1.grid(axis="y", alpha=0.3)
ax1.legend(loc="lower right", fontsize=8, ncol=2)

w2 = 0.16
m_keys = ["Avg_MAE", "Avg_MSE", "Avg_R2", "Avg_PLCC", "Avg_SRCC"]
m_labels = ["Avg MAE ↓", "Avg MSE ↓", "Avg R² ↑", "Avg PLCC ↑", "Avg SRCC ↑"]
m_cols = ["#95a5a6", "#7f8c8d", "#8e44ad", "#2980b9", "#16a085"]
for idx, (mk, ml, mc) in enumerate(zip(m_keys, m_labels, m_cols)):
    vals = df_sum[mk].values
    bars = ax2.bar(x + (idx - 2) * w2, vals, width=w2, label=ml, color=mc, edgecolor="black", linewidth=0.4)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

ax2.set_xticks(x)
ax2.set_xticklabels(short_names, fontsize=9, fontweight="bold")
ax2.set_ylim(0, 0.95)
ax2.set_ylabel("Metrik Değeri")
ax2.set_title("Ortalama Hata ve Korelasyon Metrikleri", fontweight="bold")
ax2.grid(axis="y", alpha=0.3)
ax2.legend(loc="upper left", fontsize=7.5, ncol=3)

plt.suptitle("Jüri Referans (Model-1 & 2) vs. Kendi Eğitimimiz (Model-1 & 2) Karşılaştırması", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(OUT_DIR, "jury_vs_ours_m1_m2_visual.png"))
plt.close()
print("[OK] Dosyalar oluşturuldu:", os.listdir(OUT_DIR))
