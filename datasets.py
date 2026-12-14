import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transforms(image_size=384, is_train=True):
    if is_train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5, border_mode=0),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def load_video_records(cache_dir, label_csv, extra_csvs=None):
    records = []
    sources = [("Main", cache_dir, label_csv)]
    if extra_csvs:
        for idx, (e_dir, e_csv) in enumerate(extra_csvs, start=1):
            sources.append((f"Extra-{idx}", e_dir or cache_dir, e_csv))

    for tag, base_dir, csv_path in sources:
        if not csv_path or not os.path.exists(csv_path):
            print(f"[UYARI] {tag} etiket dosyası bulunamadı ({csv_path}), atlanıyor.")
            continue
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            vfile = str(row["file"])
            vdir = os.path.join(base_dir, vfile.replace(".mp4", ""))
            if not os.path.isdir(vdir):
                continue
            frames = sorted([os.path.join(vdir, f) for f in os.listdir(vdir) if f.endswith((".jpg", ".png"))])
            if frames:
                records.append({"video_id": vfile, "frames": frames, "mos": float(row["mos"])})
    return records

class DFGCFrameDataset(Dataset):
    """Kare düzeyinde ConvNeXt eğitimi/validasyonu için Dataset (Model-1, 2, 3, 5)"""
    def __init__(self, video_records, num_frames=20, image_size=384, is_train=True):
        self.samples = []
        self.transform = get_transforms(image_size=image_size, is_train=is_train)
        for rec in video_records:
            frames = rec["frames"]
            idxs = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
            for i in idxs:
                self.samples.append((frames[i], rec["mos"], rec["video_id"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mos, video_id = self.samples[idx]
        img = np.array(Image.open(img_path).convert("RGB"))
        tensor_img = self.transform(image=img)["image"]
        return tensor_img, torch.tensor(mos, dtype=torch.float32), video_id

class DFGCSequenceDataset(Dataset):
    """Video düzeyinde 20 karelik dizi eğitimi/validasyonu için Dataset (Model-4 LSTM)"""
    def __init__(self, video_records, num_frames=20, image_size=384, is_train=True):
        self.records = video_records
        self.num_frames = num_frames
        self.transform = get_transforms(image_size=image_size, is_train=is_train)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        frames = rec["frames"]
        idxs = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
        seq = [self.transform(image=np.array(Image.open(frames[i]).convert("RGB")))["image"] for i in idxs]
        return torch.stack(seq, dim=0), torch.tensor(rec["mos"], dtype=torch.float32), rec["video_id"]
