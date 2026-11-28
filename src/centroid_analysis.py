import argparse
import numpy as np
import pandas as pd
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--mask_dir", required=True)
p.add_argument("--align_csv", required=True)
p.add_argument("--out_csv", required=True)
a = p.parse_args()

df = pd.read_csv(a.align_csv)

rows = []
for iid in df["image_id"].unique():
    m = Image.open(f"{a.mask_dir}/{iid}_segmentation.png").convert("L").resize((224, 224), Image.NEAREST)
    m = np.array(m) > 127
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        continue
    rows.append({
        "image_id": iid,
        "centroid_offset": np.hypot(ys.mean() - 112, xs.mean() - 112) / 224,  # 0 = dead center
        "lesion_area_frac": m.mean(),                                          # how big the lesion is
    })
df = df.merge(pd.DataFrame(rows), on="image_id")
df.to_csv(a.out_csv, index=False)

df["offset_bin"] = pd.qcut(df["centroid_offset"], 3, labels=["centered", "mid", "off-center"])

print(df.groupby(["offset_bin", "source"], observed=True)[["iou_area_matched", "pointing_game", "auroc"]].mean().round(3))

w = df.pivot(index="image_id", columns="source", values="iou_area_matched")
w["offset_bin"] = df.drop_duplicates("image_id").set_index("image_id")["offset_bin"]
print("\nShare of images where real beats center:")
print((w["real"] > w["center"]).groupby(w["offset_bin"], observed=True).mean().round(3))

print("\nMean lesion size per bin:")
print(df[df.source == "real"].groupby("offset_bin", observed=True)["lesion_area_frac"].mean().round(3))