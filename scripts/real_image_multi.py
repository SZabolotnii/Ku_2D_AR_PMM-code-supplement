#!/usr/bin/env python3
"""
Multi-image real-data diagnostic for Section 6.

The paper claims that across standard test images the NSHP AR-2D residuals are consistently
heavy-tailed and span a range of skewness from near-symmetric to clearly skewed. The original
real_image_demo.py only ever fit ONE image (camera); the "brick ~0.09" figure was a hardcoded
comment, not a computed result. This script fits the OLS NSHP AR-2D model on a panel of standard
skimage images and reports, for each, the residual sample skewness and excess kurtosis -- the
empirical evidence base for the Section 6 range claim. No ground truth (real images) -> diagnostic
only.

Run:  python scripts/real_image_multi.py   ->   results/real_image_panel.json  (prints a table)
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from skimage import data
from skimage.color import rgb2gray
import run_pilot_A4 as A4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Standard grayscale / texture images shipped with scikit-image (no network).
IMAGES = ["camera", "brick", "page", "gravel", "grass", "coins", "moon", "text"]
CROP = 256


def load_gray(name):
    img = getattr(data, name)()
    img = np.asarray(img, float)
    if img.ndim == 3:
        img = rgb2gray(img)
    # central crop for comparability / cost
    h, w = img.shape[:2]
    if h > CROP and w > CROP:
        i0, j0 = (h - CROP) // 2, (w - CROP) // 2
        img = img[i0:i0 + CROP, j0:j0 + CROP]
    s = img.std()
    return (img - img.mean()) / (s if s > 0 else 1.0)


def main():
    out = {"model": "X(i,j)=p10*X(i-1,j)+p01*X(i,j-1)+p11*X(i-1,j-1)+eps",
           "crop": CROP, "images": {}}
    rows = []
    for name in IMAGES:
        try:
            img = load_gray(name)
        except Exception as e:
            print(f"{name:10s}  SKIP ({e})")
            continue
        Z, y = A4.design(img)
        b = A4.ols(Z, y)
        r = y - Z @ b
        sk = float(stats.skew(r))
        ku = float(stats.kurtosis(r))            # excess kurtosis (Fisher)
        out["images"][name] = {"shape": list(img.shape), "ols_phi": b.tolist(),
                               "resid_skew": sk, "resid_exkurt": ku, "n_resid": int(len(r))}
        rows.append((name, sk, ku))
        print(f"{name:10s}  phi=[{b[0]:+.3f},{b[1]:+.3f},{b[2]:+.3f}]  "
              f"skew={sk:+.3f}  exkurt={ku:+.2f}  n={len(r)}", flush=True)
    if rows:
        sks = [r[1] for r in rows]
        kus = [r[2] for r in rows]
        out["summary"] = {
            "n_images": len(rows),
            "skew_min": min(sks), "skew_max": max(sks),
            "skew_absmin_image": min(rows, key=lambda r: abs(r[1]))[0],
            "skew_absmax_image": max(rows, key=lambda r: abs(r[1]))[0],
            "exkurt_min": min(kus), "exkurt_max": max(kus),
            "all_heavy_tailed": bool(all(k > 0 for k in kus))}
        print("\nSUMMARY:", json.dumps(out["summary"], indent=2))
    json.dump(out, open(os.path.join(RESULTS_DIR, "real_image_panel.json"), "w"), indent=2)
    print(f"-> results/real_image_panel.json")


if __name__ == "__main__":
    main()
