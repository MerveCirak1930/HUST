import os, cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

cv2.setNumThreads(2)

ROOT_DIR = "/mnt/data_storage/commons/Merve/DFGC2022_Dataset"
OUT_DIR = "/mnt/data_storage/commons/Merve/hust_cropped_frames"
CROP_RATIO = 1.3
NUM_FRAMES = 20

SETS = [
    ("./label/train_set.csv", "./crop/train_crop_frame.csv"),
    ("./label/test_set1.csv", "./crop/test_set1_crop_frame.csv"),
    ("./label/test_set2.csv", "./crop/test_set2_crop_frame.csv"),
    ("./label/test_set3.csv", "./crop/test_set3_crop_frame.csv"),
]

def extract_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    for lbl_csv, crp_csv in SETS:
        df_lbl = pd.read_csv(lbl_csv)
        df_crp = pd.read_csv(crp_csv)
        vid_crops = {}
        for _, r in df_crp.iterrows():
            parts = str(r["image_path"]).split("/")
            vkey = parts[0] + "/" + parts[1] + ".mp4"
            vid_crops.setdefault(vkey, {})[int(parts[2].replace(".png", ""))] = (
                float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
            )

        print(f"İşleniyor: {lbl_csv} ({len(df_lbl)} video)")
        for _, row in tqdm(df_lbl.iterrows(), total=len(df_lbl)):
            vfile = str(row["file"])
            out_vdir = os.path.join(OUT_DIR, vfile.replace(".mp4", ""))
            if os.path.isdir(out_vdir) and len(os.listdir(out_vdir)) >= NUM_FRAMES:
                continue
            os.makedirs(out_vdir, exist_ok=True)

            mp4_path = os.path.join(ROOT_DIR, vfile.replace("/", "_frame/"))
            cmap = vid_crops.get(vfile, {})
            cap = cv2.VideoCapture(mp4_path)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if cmap:
                t_frames = sorted(cmap.keys())
                sel = [t_frames[i] for i in np.linspace(0, len(t_frames) - 1, min(NUM_FRAMES, len(t_frames)), dtype=int)]
                while len(sel) < NUM_FRAMES:
                    sel.append(sel[-1])
            else:
                sel = list(np.linspace(0, max(0, total_f - 1), NUM_FRAMES, dtype=int))

            need_set = set(sel)
            max_f = max(need_set)
            read_imgs = {}
            fidx = 0
            while fidx <= max_f:
                ok, frame = cap.read()
                if not ok:
                    break
                if fidx in need_set:
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if fidx in cmap and cmap[fidx][0] != -1:
                        x, y, w, h = cmap[fidx]
                        xc, yc = x + w / 2.0, y + h / 2.0
                        l = max(0, int(xc - w * CROP_RATIO / 2.0))
                        t = max(0, int(yc - h * CROP_RATIO / 2.0))
                        r_box = min(img.width, int(xc + w * CROP_RATIO / 2.0))
                        b_box = min(img.height, int(yc + h * CROP_RATIO / 2.0))
                        if r_box > l and b_box > t:
                            img = img.crop((l, t, r_box, b_box))
                    read_imgs[fidx] = img
                fidx += 1
            cap.release()

            last_valid = None
            for seq_i, fnum in enumerate(sel):
                im = read_imgs.get(fnum, last_valid)
                if im is not None:
                    last_valid = im
                    im.save(os.path.join(out_vdir, f"{seq_i:02d}.jpg"), quality=95)

if __name__ == "__main__":
    extract_all()
    print("[OK] Tüm kırpılmış kareler başarıyla önbelleğe alındı!")
