import os, time, math, random, argparse, logging
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

torch.set_num_threads(4)

from datasets import load_video_records, DFGCFrameDataset, DFGCSequenceDataset
from models import build_convnext_model, ConvNeXtLSTMModel
from loss import PaperRealismLoss

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logger(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def compute_metrics(preds, targets):
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mse = float(mean_squared_error(targets, preds))
    r2 = float(r2_score(targets, preds))
    plcc = float(pearsonr(preds, targets)[0]) if len(preds) > 1 and np.std(preds) > 1e-8 else 0.0
    srcc = float(spearmanr(preds, targets)[0]) if len(preds) > 1 and np.std(preds) > 1e-8 else 0.0
    return {"mse": mse, "r2": r2, "plcc": plcc, "srcc": srcc, "score": 0.5 * (plcc + srcc)}

@torch.no_grad()
def evaluate_model(model, val_loader, device, is_sequence=False):
    model.eval()
    vid_preds, vid_gts = {}, {}
    for x, y, vids in val_loader:
        x = x.to(device, non_blocking=True)
        out = model(x).view(-1).cpu().numpy()
        y_np = y.numpy()
        for pred_v, gt_v, vid in zip(out, y_np, vids):
            vid_preds.setdefault(vid, []).append(float(pred_v))
            vid_gts[vid] = float(gt_v)

    final_preds = [np.mean(vid_preds[v]) for v in vid_preds]
    final_gts = [vid_gts[v] for v in vid_preds]
    return compute_metrics(final_preds, final_gts)

def train_by_iterations(model, train_loader, val_loader, max_iters, lr, weight_decay, save_path, logger, device, is_sequence=False, eval_every=500):
    criterion = PaperRealismLoss(alpha=0.5, beta=1.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    # MultiStepLR: iterasyon bazlı 3/18, 6/18, 9/18, 12/18 noktalarında gamma=0.3
    milestones = [int(max_iters * r) for r in (3/18, 6/18, 9/18, 12/18)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.3)

    model.to(device)
    best_score = -1e9
    step = 0
    running_loss = 0.0
    t0 = time.time()

    while step < max_iters:
        model.train()
        for x, y, _ in train_loader:
            if step >= max_iters:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(x)
            loss, _ = criterion(preds, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            step += 1

            if step % 100 == 0 or step == max_iters:
                avg_l = running_loss / 100.0
                running_loss = 0.0
                logger.info(f"Iter [{step}/{max_iters}] | Loss: {avg_l:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e} | Elapsed: {time.time()-t0:.1f}s")

            if val_loader is not None and (step % eval_every == 0 or step == max_iters):
                metrics = evaluate_model(model, val_loader, device, is_sequence=is_sequence)
                logger.info(
                    f"[VAL @ Iter {step}] MSE: {metrics['mse']:.4f} | R2: {metrics['r2']:.4f} | "
                    f"PLCC: {metrics['plcc']:.4f} | SRCC: {metrics['srcc']:.4f} | Score: {metrics['score']:.4f}"
                )
                if metrics["score"] > best_score:
                    best_score = metrics["score"]
                    torch.save(model.state_dict(), save_path)
                    logger.info(f"--> Yeni en iyi model kaydedildi: {save_path} (Score: {best_score:.4f})")

    if val_loader is None:
        torch.save(model.state_dict(), save_path)
        logger.info(f"--> Final model kaydedildi (100% Train): {save_path}")

def run_single_model(model_id, args, device):
    os.makedirs(args.save_dir, exist_ok=True)
    log_file = os.path.join("logs", f"model_{model_id}.log")
    logger = setup_logger(log_file)
    logger.info(f"=== Model-{model_id} Eğitimi Başlıyor (GPU: {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}) ===")

    extra_1 = [(args.extra1_dir, args.extra1_csv)] if args.extra1_csv else []
    extra_12 = extra_1 + ([(args.extra2_dir, args.extra2_csv)] if args.extra2_csv else [])

    if model_id in (1, 2):
        # Makale: %80 Train + Extra-1, BS=32, Iter=3000 (Model-1) / 5500 (Model-2)
        records = load_video_records(args.cache_dir, args.train_csv, extra_csvs=extra_1)
        train_recs, val_recs = train_test_split(records, test_size=0.2, random_state=42)
        train_ds = DFGCFrameDataset(train_recs, num_frames=20, is_train=True)
        val_ds = DFGCFrameDataset(val_recs, num_frames=20, is_train=False)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

        max_iters = 3000 if model_id == 1 else 5500
        save_path = os.path.join(args.save_dir, f"model_{model_id}_best.pth")
        model = build_convnext_model(pretrained=True)
        train_by_iterations(model, train_loader, val_loader, max_iters, args.lr, args.weight_decay, save_path, logger, device, eval_every=500)

    elif model_id == 3:
        # Makale: %100 Train + Extra-1 + Extra-2, BS=32, Iter=9000
        records = load_video_records(args.cache_dir, args.train_csv, extra_csvs=extra_12)
        train_ds = DFGCFrameDataset(records, num_frames=20, is_train=True)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        save_path = os.path.join(args.save_dir, "model_3_final.pth")
        model = build_convnext_model(pretrained=True)
        train_by_iterations(model, train_loader, None, 9000, args.lr, args.weight_decay, save_path, logger, device)

    elif model_id == 4:
        # Makale: LSTM + Frozen Model-2, %100 Train + Extra-1 + Extra-2, BS=32, Iter=540
        m2_path = os.path.join(args.save_dir, "model_2_best.pth")
        if not os.path.exists(m2_path):
            m2_path = "./weights/model2_5500_pytorch.pth"
        logger.info(f"Model-4 için kullanılan sabitlenmiş Model-2 ağırlığı: {m2_path}")
        records = load_video_records(args.cache_dir, args.train_csv, extra_csvs=extra_12)
        train_ds = DFGCSequenceDataset(records, num_frames=20, is_train=True)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        save_path = os.path.join(args.save_dir, "model_4_lstm_final.pth")
        model = ConvNeXtLSTMModel(model2_ckpt_path=m2_path)
        train_by_iterations(model, train_loader, None, 540, args.lr, args.weight_decay, save_path, logger, device, is_sequence=True)

    elif model_id == 5:
        # Makale: 5-fold Train, BS=48, Her fold'un en iyisi
        records = load_video_records(args.cache_dir, args.train_csv, extra_csvs=None)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (tr_idx, va_idx) in enumerate(kf.split(records), start=1):
            logger.info(f"--- Model-5 | Fold {fold}/5 Başlıyor ---")
            train_recs = [records[i] for i in tr_idx]
            val_recs = [records[i] for i in va_idx]
            train_ds = DFGCFrameDataset(train_recs, num_frames=20, is_train=True)
            val_ds = DFGCFrameDataset(val_recs, num_frames=20, is_train=False)
            train_loader = DataLoader(train_ds, batch_size=48, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

            save_path = os.path.join(args.save_dir, f"model_5_fold{fold}_best.pth")
            model = build_convnext_model(pretrained=True)
            train_by_iterations(model, train_loader, val_loader, 3500, args.lr, args.weight_decay, save_path, logger, device, eval_every=500)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="1", choices=["1", "2", "3", "4", "5", "all"])
    parser.add_argument("--cache_dir", type=str, default="/mnt/data_storage/commons/Merve/hust_cropped_frames")
    parser.add_argument("--train_csv", type=str, default="./label/train_set.csv")
    parser.add_argument("--extra1_dir", type=str, default=None)
    parser.add_argument("--extra1_csv", type=str, default=None)
    parser.add_argument("--extra2_dir", type=str, default=None)
    parser.add_argument("--extra2_csv", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = [1, 2, 3, 4, 5] if args.model_id == "all" else [int(args.model_id)]
    for mid in ids:
        run_single_model(mid, args, device)
