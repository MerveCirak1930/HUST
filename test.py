import os, argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

torch.set_num_threads(4)

from datasets import load_video_records, DFGCFrameDataset, DFGCSequenceDataset
from models import build_convnext_model, ConvNeXtLSTMModel

def compute_metrics(preds, targets):
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mse = float(mean_squared_error(targets, preds))
    r2 = float(r2_score(targets, preds))
    plcc = float(pearsonr(preds, targets)[0]) if len(preds) > 1 and np.std(preds) > 1e-8 else 0.0
    srcc = float(spearmanr(preds, targets)[0]) if len(preds) > 1 and np.std(preds) > 1e-8 else 0.0
    return {"mse": mse, "r2": r2, "plcc": plcc, "srcc": srcc, "score": 0.5 * (plcc + srcc)}

@torch.no_grad()
def predict_video_scores(model, records, device, is_sequence=False, batch_size=64):
    model.to(device).eval()
    ds = DFGCSequenceDataset(records, num_frames=20, is_train=False) if is_sequence else DFGCFrameDataset(records, num_frames=20, is_train=False)
    loader = DataLoader(ds, batch_size=16 if is_sequence else batch_size, shuffle=False, num_workers=2, pin_memory=True)

    vid_preds = {}
    for x, _, vids in loader:
        x = x.to(device, non_blocking=True)
        out = model(x).view(-1).cpu().numpy()
        for p, v in zip(out, vids):
            vid_preds.setdefault(v, []).append(float(p))

    ordered_vids = [r["video_id"] for r in records]
    preds = np.array([np.mean(vid_preds[v]) for v in ordered_vids], dtype=np.float64)
    gts = np.array([r["mos"] for r in records], dtype=np.float64)
    return ordered_vids, preds, gts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="/mnt/data_storage/commons/Merve/hust_cropped_frames")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    parser.add_argument("--out_dir", type=str, default="./predictions")
    parser.add_argument("--w_test1", type=str, default="0.2,0.2,0.2,0.2,0.2", help="Model 1..5 ağırlıkları Test-1")
    parser.add_argument("--w_test2", type=str, default="0.2,0.2,0.2,0.2,0.2", help="Model 1..5 ağırlıkları Test-2")
    parser.add_argument("--w_test3", type=str, default="0.2,0.2,0.2,0.2,0.2", help="Model 1..5 ağırlıkları Test-3")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_sets = {
        "Test-1": ("./label/test_set1.csv", [float(x) for x in args.w_test1.split(",")]),
        "Test-2": ("./label/test_set2.csv", [float(x) for x in args.w_test2.split(",")]),
        "Test-3": ("./label/test_set3.csv", [float(x) for x in args.w_test3.split(",")]),
    }

    # Mevcut eğitilmiş modelleri bul
    model_specs = []
    for mid, fname in [(1, "model_1_best.pth"), (2, "model_2_best.pth"), (3, "model_3_final.pth")]:
        p = os.path.join(args.ckpt_dir, fname)
        if os.path.exists(p):
            model_specs.append((f"Model-{mid}", "convnext", [p]))

    m4_p = os.path.join(args.ckpt_dir, "model_4_lstm_final.pth")
    m2_p = os.path.join(args.ckpt_dir, "model_2_best.pth") if os.path.exists(os.path.join(args.ckpt_dir, "model_2_best.pth")) else "./weights/model2_5500_pytorch.pth"
    if os.path.exists(m4_p):
        model_specs.append(("Model-4", "lstm", [(m4_p, m2_p)]))

    m5_folds = [os.path.join(args.ckpt_dir, f"model_5_fold{k}_best.pth") for k in range(1, 6)]
    m5_avail = [p for p in m5_folds if os.path.exists(p)]
    if m5_avail:
        model_specs.append(("Model-5", "convnext", m5_avail))

    if not model_specs:
        print("[UYARI] Henüz ckpt_dir altında eğitilmiş ağırlık bulunamadı; doğrulama için ./weights/model1_3000_pytorch.pth test ediliyor.")
        model_specs.append(("Ref-Model-1", "convnext", ["./weights/model1_3000_pytorch.pth"]))

    mean_scores, weighted_scores = [], []

    for set_name, (csv_path, weights) in test_sets.items():
        records = load_video_records(args.cache_dir, csv_path)
        print(f"\n================ {set_name} ({len(records)} video) ================")
        all_model_preds = []
        gts = None

        for m_name, m_type, paths in model_specs:
            fold_preds = []
            for p in paths:
                if m_type == "convnext":
                    net = build_convnext_model(pretrained=False, ckpt_path=p)
                    vids, preds, gts = predict_video_scores(net, records, device, is_sequence=False)
                else:
                    lstm_p, base_p = p
                    net = ConvNeXtLSTMModel(model2_ckpt_path=base_p)
                    net.load_state_dict(torch.load(lstm_p, map_location="cpu"), strict=True)
                    vids, preds, gts = predict_video_scores(net, records, device, is_sequence=True)
                fold_preds.append(preds)

            avg_m_pred = np.mean(fold_preds, axis=0)
            all_model_preds.append(avg_m_pred)
            m_res = compute_metrics(avg_m_pred, gts)
            print(f"{m_name:<12} | MSE: {m_res['mse']:.4f} | R2: {m_res['r2']:.4f} | PLCC: {m_res['plcc']:.4f} | SRCC: {m_res['srcc']:.4f} | Score: {m_res['score']:.4f}")

        pred_mat = np.stack(all_model_preds, axis=0)  # [M, N]
        mean_ens = np.mean(pred_mat, axis=0)
        res_mean = compute_metrics(mean_ens, gts)
        mean_scores.append(res_mean["score"])
        print(f"--> Mean Ensemble     | MSE: {res_mean['mse']:.4f} | R2: {res_mean['r2']:.4f} | PLCC: {res_mean['plcc']:.4f} | SRCC: {res_mean['srcc']:.4f} | Score: {res_mean['score']:.4f}")

        w = np.array(weights[:len(all_model_preds)], dtype=np.float64)
        w = w / (w.sum() + 1e-8)
        w_ens = np.sum(pred_mat * w[:, None], axis=0)
        res_w = compute_metrics(w_ens, gts)
        weighted_scores.append(res_w["score"])
        print(f"--> Weighted Ensemble | MSE: {res_w['mse']:.4f} | R2: {res_w['r2']:.4f} | PLCC: {res_w['plcc']:.4f} | SRCC: {res_w['srcc']:.4f} | Score: {res_w['score']:.4f}")

        out_df = pd.DataFrame({"file": vids, "gt": gts, "mean_pred": mean_ens, "weighted_pred": w_ens})
        out_df.to_csv(os.path.join(args.out_dir, f"{set_name.lower().replace('-', '_')}_preds.csv"), index=False)

    print(f"\n=== GENEL ORTALAMA FINAL SCORE ===\nMean Ensemble Final Score: {np.mean(mean_scores):.4f} | Weighted Ensemble Final Score: {np.mean(weighted_scores):.4f}")

if __name__ == "__main__":
    main()
