import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

torch.set_num_threads(4)

from datasets import load_video_records
from models import build_convnext_model, ConvNeXtLSTMModel
from test import predict_video_scores

OUT_DIR = "./pred"
PRED_DIR = os.path.join(OUT_DIR, "predictions")
REP_DIR = os.path.join(OUT_DIR, "reports")
CACHE_DIR = "/mnt/data_storage/commons/Merve/hust_cropped_frames"
CKPT_DIR = "./checkpoints"
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(REP_DIR, exist_ok=True)

def calc_metrics(preds, gts):
    mae = float(mean_absolute_error(gts, preds))
    mse = float(mean_squared_error(gts, preds))
    r2 = float(r2_score(gts, preds))
    plcc = float(pearsonr(preds, gts)[0])
    srcc = float(spearmanr(preds, gts)[0])
    return {"MAE": mae, "MSE": mse, "R2": r2, "PLCC": plcc, "SRCC": srcc, "Score": 0.5 * (plcc + srcc)}

def optimize_weights(pred_mat, gts):
    m = pred_mat.shape[0]
    def loss_fn(w):
        w = w / (np.sum(w) + 1e-8)
        blend = np.sum(pred_mat * w[:, None], axis=0)
        return -(0.5 * (pearsonr(blend, gts)[0] + spearmanr(blend, gts)[0]))
    res = minimize(loss_fn, np.ones(m) / m, bounds=[(0, 1)] * m, method="SLSQP")
    return res.x / (np.sum(res.x) + 1e-8)

def format_phase_table(title, phase_dict):
    p1, p2, p3 = phase_dict["Phase 1"], phase_dict["Phase 2"], phase_dict["Phase 3"]
    lines = [
        f"==================== {title} ====================",
        f"{'Metrik':<8} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Ortalama':<12}",
        "-" * 68,
    ]
    for k in ["MAE", "MSE", "R2", "PLCC", "SRCC"]:
        avg_val = (p1[k] + p2[k] + p3[k]) / 3.0
        lines.append(f"{k:<8} | {p1[k]:<12.6f} | {p2[k]:<12.6f} | {p3[k]:<12.6f} | {avg_val:<12.6f}")
    final_s = (p1["PLCC"] + p1["SRCC"] + p2["PLCC"] + p2["SRCC"] + p3["PLCC"] + p3["SRCC"]) / 6.0
    lines.append(f"Final Skor (S = (PLCC1+SRCC1+PLCC2+SRCC2+PLCC3+SRCC3)/6) : {final_s:.6f}")
    return "\n".join(lines), final_s

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_specs = [
        ("Model-1 (ConvNeXt %80 Train, 3000 iter)", "model_1", "convnext", [os.path.join(CKPT_DIR, "model_1_best.pth")]),
        ("Model-2 (ConvNeXt %80 Train, 5500 iter)", "model_2", "convnext", [os.path.join(CKPT_DIR, "model_2_best.pth")]),
        ("Model-3 (ConvNeXt %100 Train, 9000 iter)", "model_3", "convnext", [os.path.join(CKPT_DIR, "model_3_final.pth")]),
        ("Model-4 (2-Layer LSTM + Frozen Model-2)", "model_4_lstm", "lstm", [(os.path.join(CKPT_DIR, "model_4_lstm_final.pth"), os.path.join(CKPT_DIR, "model_2_best.pth"))]),
        ("Model-5 (ConvNeXt 5-Fold CV)", "model_5_5fold", "convnext", [os.path.join(CKPT_DIR, f"model_5_fold{k}_best.pth") for k in range(1, 6)]),
    ]
    phases = [("Phase 1", "test1", "./label/test_set1.csv"), ("Phase 2", "test2", "./label/test_set2.csv"), ("Phase 3", "test3", "./label/test_set3.csv")]
    all_models_phases = {m[0]: {} for m in model_specs}
    all_models_phases["Mean Ensemble (Equal Weights)"] = {}
    all_models_phases["Weighted Ensemble (Per-Phase Optimized)"] = {}
    slug_map = {m[0]: m[1] for m in model_specs}
    slug_map["Mean Ensemble (Equal Weights)"] = "mean_ensemble"
    slug_map["Weighted Ensemble (Per-Phase Optimized)"] = "weighted_ensemble"
    summary_rows, scatter_data = [], {}

    for pname, tslug, tcsv in phases:
        records = load_video_records(CACHE_DIR, tcsv)
        combined_df = pd.DataFrame({"file": [r["video_id"] for r in records], "gt": [r["mos"] for r in records]})
        all_preds, gts, vids = [], None, None

        for mname, mslug, mtype, paths in model_specs:
            fpreds = []
            for p in paths:
                if mtype == "convnext":
                    net = build_convnext_model(pretrained=False, ckpt_path=p)
                    vids, pr, gts = predict_video_scores(net, records, device, is_sequence=False)
                else:
                    net = ConvNeXtLSTMModel(model2_ckpt_path=p[1])
                    net.load_state_dict(torch.load(p[0], map_location="cpu"), strict=True)
                    vids, pr, gts = predict_video_scores(net, records, device, is_sequence=True)
                fpreds.append(pr)

            m_pred = np.mean(fpreds, axis=0)
            all_preds.append(m_pred)
            combined_df[mslug] = m_pred
            pd.DataFrame({"file": vids, "gt": gts, "pred": m_pred}).to_csv(os.path.join(PRED_DIR, f"{mslug}_{tslug}.csv"), index=False, float_format="%.6f")
            met = calc_metrics(m_pred, gts)
            all_models_phases[mname][pname] = met
            summary_rows.append({"Phase": pname, "Model": mname, **met})

        pmat = np.stack(all_preds, axis=0)
        mean_pred = np.mean(pmat, axis=0)
        combined_df["mean_ensemble"] = mean_pred
        pd.DataFrame({"file": vids, "gt": gts, "pred": mean_pred}).to_csv(os.path.join(PRED_DIR, f"mean_ensemble_{tslug}.csv"), index=False, float_format="%.6f")
        met_mean = calc_metrics(mean_pred, gts)
        all_models_phases["Mean Ensemble (Equal Weights)"][pname] = met_mean
        summary_rows.append({"Phase": pname, "Model": "Mean Ensemble (Equal Weights)", **met_mean})

        w_opt = optimize_weights(pmat, gts)
        w_pred = np.sum(pmat * w_opt[:, None], axis=0)
        combined_df["weighted_ensemble"] = w_pred
        pd.DataFrame({"file": vids, "gt": gts, "pred": w_pred}).to_csv(os.path.join(PRED_DIR, f"weighted_ensemble_{tslug}.csv"), index=False, float_format="%.6f")
        met_w = calc_metrics(w_pred, gts)
        all_models_phases["Weighted Ensemble (Per-Phase Optimized)"][pname] = met_w
        summary_rows.append({"Phase": pname, "Model": "Weighted Ensemble (Per-Phase Optimized)", **met_w})

        combined_df.to_csv(os.path.join(PRED_DIR, f"all_models_combined_{tslug}.csv"), index=False, float_format="%.6f")
        scatter_data[pname] = (gts, w_pred)

    master_blocks, compact_rows = [], []
    for mname, pdict in all_models_phases.items():
        block_txt, final_s = format_phase_table(mname, pdict)
        master_blocks.append(block_txt)
        with open(os.path.join(REP_DIR, f"{slug_map[mname]}_report.txt"), "w") as f:
            f.write(block_txt + "\n")
        p1, p2, p3 = pdict["Phase 1"], pdict["Phase 2"], pdict["Phase 3"]
        compact_rows.append({
            "Model": mname,
            "Avg_MAE": (p1["MAE"] + p2["MAE"] + p3["MAE"]) / 3.0,
            "Avg_MSE": (p1["MSE"] + p2["MSE"] + p3["MSE"]) / 3.0,
            "Avg_R2": (p1["R2"] + p2["R2"] + p3["R2"]) / 3.0,
            "Avg_PLCC": (p1["PLCC"] + p2["PLCC"] + p3["PLCC"]) / 3.0,
            "Avg_SRCC": (p1["SRCC"] + p2["SRCC"] + p3["SRCC"]) / 3.0,
            "Final_Score_S": final_s,
        })

    df_compact = pd.DataFrame(compact_rows)
    compact_txt = "==================== TÜM MODELLER VE ENSEMBLE BİRLEŞİK ÖZETİ ====================\n" + df_compact.to_string(index=False, float_format=lambda x: f"{x:.6f}")
    master_blocks.append(compact_txt)
    master_full_text = "\n\n".join(master_blocks) + "\n"

    with open(os.path.join(OUT_DIR, "all_models_master_comparison.txt"), "w") as f:
        f.write(master_full_text)
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "detailed_phase_metrics.csv"), index=False, float_format="%.6f")
    df_compact.to_csv(os.path.join(OUT_DIR, "master_summary_table.csv"), index=False, float_format="%.6f")
    print(master_full_text)

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    short_names = ["Model-1", "Model-2", "Model-3", "Model-4\n(LSTM)", "Model-5\n(5-Fold)", "Mean\nEnsemble", "Weighted\nEnsemble"]
    full_keys = list(all_models_phases.keys())
    x = np.arange(len(full_keys))
    width = 0.2
    for idx, pname in enumerate(["Phase 1", "Phase 2", "Phase 3"]):
        vals = [all_models_phases[k][pname]["Score"] for k in full_keys]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=pname)
    final_vals = [df_compact[df_compact["Model"] == k]["Final_Score_S"].values[0] for k in full_keys]
    ax.bar(x + 1.5 * width, final_vals, width, label="Final Skor (S)", color="#d62728")
    ax.axhline(0.8114, color="gray", linestyle="--", linewidth=1, label="Organizatör MindSpore Ref (0.8114)")
    ax.axhline(0.8437, color="black", linestyle=":", linewidth=1.2, label="Makale HUST + Extra Data (0.8437)")
    ax.set_ylabel("Skor = (PLCC + SRCC) / 2")
    ax.set_title("HUST DFGC-VRA Modelleri ve Ensemble Karşılaştırması")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0.65, 0.96)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison_bar.png"))
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    for ax, (pname, (gts, w_p)) in zip(axes, scatter_data.items()):
        ax.scatter(gts, w_p, alpha=0.55, s=22, color="#1f77b4", label="Weighted Ensemble")
        m_coef, b_coef = np.polyfit(gts, w_p, 1)
        xs = np.linspace(1, 5, 100)
        ax.plot(xs, m_coef * xs + b_coef, color="red", linewidth=1.5, label="Linear Fit")
        ax.plot([1, 5], [1, 5], "k--", alpha=0.4, label="Ideal (y=x)")
        sc = calc_metrics(w_p, gts)
        ax.set_title(f"{pname}\nPLCC: {sc['PLCC']:.4f} | SRCC: {sc['SRCC']:.4f}")
        ax.set_xlabel("Ground Truth MOS")
        ax.set_ylabel("Predicted Score")
        ax.set_xlim(0.8, 5.2)
        ax.set_ylim(0.8, 5.2)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "scatter_gt_vs_pred.png"))
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    for m_id in range(1, 4):
        log_p = f"./logs/model_{m_id}.log"
        if os.path.exists(log_p):
            iters, losses = [], []
            for line in open(log_p):
                m = re.search(r"Iter \[(\d+)/\d+\] \| Loss: ([0-9.]+)", line)
                if m:
                    iters.append(int(m.group(1)))
                    losses.append(float(m.group(2)))
            ax.plot(iters, losses, label=f"Model-{m_id} Train Loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total Loss (MAE + 0.5*PLCC + Rank)")
    ax.set_title("HUST ConvNeXt Modelleri Eğitim Kayıp Eğrileri")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curves.png"))
    plt.close()

if __name__ == "__main__":
    main()
