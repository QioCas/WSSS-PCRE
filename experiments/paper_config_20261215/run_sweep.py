"""PP1 (SCSR) full sweep + PP2 Soft-Quality MMD sweep (6859 configs) on VOC val.

- Base masks: Baseline PCRE + DenseCRF (74.16% in the reported run), 1449 val images.
- SAM run ONCE per component per prompt-set (PP1: pos+box, min_area=180;
  PP2: pos+neighbor-neg+box, min_area=160, neg if dilate6 neighbor fg > 50px).
- Per-component delta-histograms are cached, then every config is scored by
  adding accepted delta-hists to the base 21x21 confusion matrix (void=255 ignored).
- Final best PP1/PP2 masks are then rebuilt sequentially (exact script logic)
  and re-scored as a sanity check against the delta-trick numbers.
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import scipy.ndimage as ndi
import torch

ROOT = Path(__file__).resolve().parents[2]
SAM_DIR = os.environ.get("SAM_DIR", "")  # only needed when segment_anything is not installed as a package
SAM_CKPT = Path(os.environ.get("SAM_CKPT", ROOT / "pretrained/checkpoints/sam_vit_b_01ec64.pth"))
DATA = ROOT / "dataset/VOC2012"
BASE_MASKS = ROOT / "experiments/inference_voc_val_20261119/full/baseline/crf/masks"
CLASSES = ["_background_","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow","diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"]

def hist_of(pred, gt):
    valid = (gt >= 0) & (gt < 21)
    return np.bincount(21 * gt[valid].astype(np.int64) + pred[valid].astype(np.int64), minlength=441).reshape(21, 21)

def scores(hist):
    tp = np.diag(hist).astype(float); fn = hist.sum(1) - tp; fp = hist.sum(0) - tp
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return float(np.mean(iou[union > 0])) * 100, iou * 100, prec * 100, rec * 100

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_best_masks", action="store_true")
    ap.add_argument("--base_masks", required=True)
    args = ap.parse_args()
    global BASE_MASKS
    BASE_MASKS = Path(args.base_masks)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    names = (ROOT / "datasets/voc/val.txt").read_text().split()
    if args.limit: names = names[:args.limit]
    fold_split = min(725, len(names))  # Fold A = first 725 by val.txt order (full run)

    if SAM_DIR: sys.path.insert(0, SAM_DIR)
    from segment_anything import sam_model_registry, SamPredictor
    torch.cuda.set_device(0)
    predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=str(SAM_CKPT)).cuda())

    base_hist = np.zeros((21, 21), dtype=np.int64)
    fold_hist = [np.zeros((21, 21), dtype=np.int64), np.zeros((21, 21), dtype=np.int64)]
    # per-component records
    recs_pp2, recs_pp1 = [], []  # dicts with quality ingredients + delta hist (3,21,21)
    # storage for exact reconstruction: per image list of (rec, masks_crop list)
    recon = {}  # img_idx -> dict(c, bbox, K_crop, sam_masks_pp1, sam_masks_pp2, iou_full_pp1, scores_pp1, quality stuff not needed)
    t_sam_pp1 = t_sam_pp2 = 0.0
    t0 = time.time()
    for idx, name in enumerate(names):
        img = np.array(Image.open(DATA / "JPEGImages" / f"{name}.jpg").convert("RGB"))
        gt_p = DATA / "SegmentationClassAug" / f"{name}.png"
        if not gt_p.exists(): gt_p = DATA / "SegmentationClass" / f"{name}.png"
        gt = np.array(Image.open(gt_p)); base = np.array(Image.open(BASE_MASKS / f"{name}.png"))
        h, w = base.shape
        bh = hist_of(base, gt); base_hist += bh; fold_hist[0 if idx < fold_split else 1] += bh
        predictor.set_image(img)
        for c in np.unique(base):
            if c in (0, 255): continue
            lab, nf = ndi.label(base == c)
            for f in range(1, nf + 1):
                comp = lab == f; area = int(comp.sum())
                if area < 160: continue
                ys, xs = np.where(comp)
                y0, y1 = max(0, ys.min() - 8), min(h - 1, ys.max() + 8)
                x0, x1 = max(0, xs.min() - 8), min(w - 1, xs.max() + 8)
                box = np.array([x0, y0, x1, y1], dtype=np.float32)
                dist = ndi.distance_transform_edt(comp)
                py, px = np.unravel_index(dist.argmax(), dist.shape)
                K = comp[y0:y1+1, x0:x1+1]; base_c = base[y0:y1+1, x0:x1+1]; gt_c = gt[y0:y1+1, x0:x1+1]
                other_fg = (base_c != 0) & (base_c != c) & (base_c != 255)
                # --- PP2 pass: pos + neighbor-neg ---
                dil = ndi.binary_dilation(comp, iterations=6)
                neigh = dil & (base != 0) & (base != c) & (base != 255)
                pts, labs = [[px, py]], [1]
                if neigh.sum() > 50:
                    nd = ndi.distance_transform_edt(neigh)
                    ny, nx = np.unravel_index(nd.argmax(), nd.shape)
                    pts.append([nx, ny]); labs.append(0)
                ta = time.time()
                masks2, scores2, _ = predictor.predict(np.array(pts, np.float32), np.array(labs, np.int32), box=box, multimask_output=True)
                t_sam_pp2 += time.time() - ta
                rec = {"img_idx": idx, "c": int(c), "scores": scores2.astype(float), "iou_roi": [], "leak": [], "delta": []}
                for m in masks2:
                    mc = m[y0:y1+1, x0:x1+1]
                    inter = int((mc & K).sum()); union = int((mc | K).sum())
                    rec["iou_roi"].append(inter / union if union else 0.0)
                    rec["leak"].append(float((mc & other_fg).sum()) / max(int(mc.sum()), 1))
                    ref = base_c.copy(); ref[mc & (base_c == 0)] = c; ref[K & ~mc] = 0
                    rec["delta"].append(hist_of(ref, gt_c) - hist_of(base_c, gt_c))
                rec["scores"] = [float(s) for s in scores2]
                recs_pp2.append(rec)
                store = {"c": int(c), "bbox": (y0, y1, x0, x1), "K": K, "masks_pp2": [m[y0:y1+1, x0:x1+1].copy() for m in masks2], "pp2_rec": rec}
                # --- PP1 pass: pos only, area>=180 ---
                if area >= 180:
                    ta = time.time()
                    masks1, scores1, _ = predictor.predict(np.array([[px, py]], np.float32), np.array([1], np.int32), box=box, multimask_output=True)
                    t_sam_pp1 += time.time() - ta
                    r1 = {"img_idx": idx, "c": int(c), "scores": [float(s) for s in scores1], "iou_full": [], "delta": []}
                    for m in masks1:
                        inter = int((m & comp).sum()); union = int((m | comp).sum())
                        r1["iou_full"].append(inter / union if union else 0.0)
                        mc = m[y0:y1+1, x0:x1+1]
                        ref = base_c.copy(); ref[mc & (base_c == 0)] = c; ref[K & ~mc] = 0
                        r1["delta"].append(hist_of(ref, gt_c) - hist_of(base_c, gt_c))
                    recs_pp1.append(r1)
                    store["masks_pp1"] = [m[y0:y1+1, x0:x1+1].copy() for m in masks1]
                    store["pp1_rec"] = r1; store["scores_pp1"] = [float(s) for s in scores1]; store["iou_pp1"] = r1["iou_full"]
                recon.setdefault(idx, []).append(store)
        if (idx + 1) % 100 == 0 or idx == len(names) - 1:
            print(f"[{idx+1}/{len(names)}] SAM passes done pp2={t_sam_pp2:.0f}s pp1={t_sam_pp1:.0f}s elapsed={time.time()-t0:.0f}s", flush=True)
    sam_seconds = time.time() - t0
    base_miou, *_ = scores(base_hist)
    print(f"BASE mIoU={base_miou:.4f} comps_pp2={len(recs_pp2)} comps_pp1={len(recs_pp1)} sam={sam_seconds:.0f}s", flush=True)

    ts = time.time()
    # ---------- PP2 grid 19x19x19 ----------
    S = np.array([r["scores"] for r in recs_pp2]); I = np.array([r["iou_roi"] for r in recs_pp2]); L = np.array([r["leak"] for r in recs_pp2])
    D = np.array([r["delta"] for r in recs_pp2]).reshape(len(recs_pp2), 3, 441)  # N,3,441
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    results = []
    for ds in grid:
        di = 1.0 - ds
        for lw in grid:
            Q = ds * S + di * I - lw * L
            kb = Q.argmax(1); qm = Q.max(1)
            order = np.argsort(-qm)
            cum = np.concatenate([np.zeros((1, 441)), np.cumsum(D[order, kb[order]], axis=0)])
            qs = qm[order]
            for thr in grid:
                cnt = int((qs >= thr).sum())
                miou, *_ = scores((base_hist.ravel() + cum[cnt]).reshape(21, 21))
                results.append({"delta_score": ds, "delta_iou": round(di, 2), "delta_leak": lw, "thr": thr, "miou": miou, "refined": cnt})
    results.sort(key=lambda r: -r["miou"])
    sweep_seconds = time.time() - ts
    print(f"PP2 grid done {len(results)} configs in {sweep_seconds:.0f}s best={results[0]}", flush=True)
    # fold scores for top-5 PP2
    def fold_mious(recs_key, cfg):
        out_f = []
        for f in (0, 1):
            hist = fold_hist[f].copy()
            for r, st in recs_key:
                if (0 if r["img_idx"] < fold_split else 1) == f and st is not None:
                    hist = hist + r["delta"][st]
            out_f.append(round(scores(hist)[0], 4))
        return out_f
    pp2_top = []
    for cfg in results[:5]:
        ds, lw, thr = cfg["delta_score"], cfg["delta_leak"], cfg["thr"]
        Q = ds * S + (1 - ds) * I - lw * L; kb = Q.argmax(1); qm = Q.max(1)
        pairs = [(recs_pp2[i], int(kb[i]) if qm[i] >= thr else None) for i in range(len(recs_pp2))]
        pp2_top.append({**cfg, "foldA_B": fold_mious(pairs, cfg)})

    # ---------- PP1 grid ----------
    S1 = np.array([r["scores"] for r in recs_pp1]); I1 = np.array([r["iou_full"] for r in recs_pp1])
    D1 = np.array([r["delta"] for r in recs_pp1]).reshape(len(recs_pp1), 3, 441)
    pp1_results = []
    for sthr in (0.80, 0.85, 0.88, 0.90, 0.92, 0.95):
        elig = S1 > sthr
        Ielig = np.where(elig, I1, -1); kb = Ielig.argmax(1); qm = Ielig.max(1)
        for ithr in (0.60, 0.65, 0.70, 0.72, 0.75, 0.78, 0.80):
            acc = qm > ithr
            hist = base_hist.ravel() + D1[np.arange(len(recs_pp1))[acc], kb[acc]].sum(0) if acc.any() else base_hist.ravel()
            miou, *_ = scores(hist.reshape(21, 21))
            pp1_results.append({"score_thr": sthr, "iou_thr": ithr, "miou": miou, "refined": int(acc.sum())})
    pp1_results.sort(key=lambda r: -r["miou"])
    print(f"PP1 best={pp1_results[0]}", flush=True)
    pp1_best = pp1_results[0]
    pairs1 = []
    sthr, ithr = pp1_best["score_thr"], pp1_best["iou_thr"]
    for i, r in enumerate(recs_pp1):
        elig = [k for k in range(3) if r["scores"][k] > sthr]
        if elig:
            k = max(elig, key=lambda k: r["iou_full"][k])
            pairs1.append((r, k if r["iou_full"][k] > ithr else None))
        else:
            pairs1.append((r, None))
    pp1_top = {**pp1_best, "foldA_B": fold_mious(pairs1, pp1_best)}

    # ---------- Exact sequential reconstruction for best configs ----------
    def reconstruct_pp2(cfg):
        ds, lw, thr = cfg["delta_score"], cfg["delta_leak"], cfg["thr"]
        hist = np.zeros((21, 21), dtype=np.int64)
        for idx, name in enumerate(names):
            base = np.array(Image.open(BASE_MASKS / f"{name}.png"))
            gt_p = DATA / "SegmentationClassAug" / f"{name}.png"
            if not gt_p.exists(): gt_p = DATA / "SegmentationClass" / f"{name}.png"
            gt = np.array(Image.open(gt_p)); ref = base.copy()
            for st in recon.get(idx, []):
                r = st["pp2_rec"]; c = st["c"]; y0, y1, x0, x1 = st["bbox"]
                q = [ds * r["scores"][k] + (1 - ds) * r["iou_roi"][k] - lw * r["leak"][k] for k in range(3)]
                k = int(np.argmax(q))
                if q[k] < thr: continue
                mc = st["masks_pp2"][k]; roi_base = base[y0:y1+1, x0:x1+1]
                crop = ref[y0:y1+1, x0:x1+1]
                crop[mc & (roi_base == 0)] = c
                crop[(base[y0:y1+1, x0:x1+1] == c) & st["K"] & ~mc] = 0
                ref[y0:y1+1, x0:x1+1] = crop
            hist += hist_of(ref, gt)
            if args.save_best_masks:
                md = out / "best_pp2/masks"; md.mkdir(parents=True, exist_ok=True)
                Image.fromarray(ref.astype(np.uint8)).save(md / f"{name}.png")
        return hist

    def reconstruct_pp1(cfg):
        hist = np.zeros((21, 21), dtype=np.int64)
        for idx, name in enumerate(names):
            base = np.array(Image.open(BASE_MASKS / f"{name}.png"))
            gt_p = DATA / "SegmentationClassAug" / f"{name}.png"
            if not gt_p.exists(): gt_p = DATA / "SegmentationClass" / f"{name}.png"
            gt = np.array(Image.open(gt_p)); ref = base.copy()
            for st in recon.get(idx, []):
                if "pp1_rec" not in st: continue
                elig = [k for k in range(3) if st["scores_pp1"][k] > cfg["score_thr"]]
                if not elig: continue
                k = max(elig, key=lambda k: st["iou_pp1"][k])
                if st["iou_pp1"][k] <= cfg["iou_thr"]: continue
                c = st["c"]; y0, y1, x0, x1 = st["bbox"]; mc = st["masks_pp1"][k]
                roi_base = base[y0:y1+1, x0:x1+1]; crop = ref[y0:y1+1, x0:x1+1]
                crop[mc & (roi_base == 0)] = c
                crop[(roi_base == c) & st["K"] & ~mc] = 0
                ref[y0:y1+1, x0:x1+1] = crop
            hist += hist_of(ref, gt)
            if args.save_best_masks:
                md = out / "best_pp1/masks"; md.mkdir(parents=True, exist_ok=True)
                Image.fromarray(ref.astype(np.uint8)).save(md / f"{name}.png")
        return hist

    summary = {
        "n_images": len(names), "base_miou": base_miou,
        "base_per_class_iou": {CLASSES[i]: round(float(scores(base_hist)[1][i]), 4) for i in range(21)},
        "timing": {"sam_pp2_pass_seconds": t_sam_pp2, "sam_pp1_pass_seconds": t_sam_pp1, "sam_total_seconds": sam_seconds, "pp2_grid_seconds": sweep_seconds, "note": "single final-config PP2 inference SAM time = sam_pp2_pass_seconds (predict only; +image load/set_image in sam_total)"},
        "pp2_top5": pp2_top,
        "pp1_best": pp1_top,
        "pp1_grid": pp1_results,
    }
    if not args.limit:
        h2 = reconstruct_pp2(results[0]); h1 = reconstruct_pp1(pp1_best)
        m2, iou2, p2, r2 = scores(h2); m1, iou1, p1, r1 = scores(h1)
        summary["pp2_best_exact_sequential_miou"] = m2
        summary["pp2_best_per_class"] = {CLASSES[i]: {"iou": round(float(iou2[i]),4), "prec": round(float(p2[i]),4), "rec": round(float(r2[i]),4)} for i in range(21)}
        summary["pp1_best_exact_sequential_miou"] = m1
        summary["pp1_best_per_class"] = {CLASSES[i]: {"iou": round(float(iou1[i]),4), "prec": round(float(p1[i]),4), "rec": round(float(r1[i]),4)} for i in range(21)}
    with open(out / "pp2_grid_all.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(results[0])); wcsv.writeheader(); wcsv.writerows(results)
    np.savez_compressed(out / "component_records.npz", base_hist=base_hist, fold_hist=np.array(fold_hist),
        S2=S, I2=I, L2=L, D2=D.astype(np.int32), img2=[r["img_idx"] for r in recs_pp2], c2=[r["c"] for r in recs_pp2],
        S1=S1, I1=I1, D1=D1.astype(np.int32), img1=[r["img_idx"] for r in recs_pp1], c1=[r["c"] for r in recs_pp1])
    (out / "sweep_results.json").write_text(json.dumps(summary, indent=2))
    with open(out / "pp1_grid.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["iou_thr", "score_thr", "miou", "refined"]); wcsv.writeheader()
        for r in sorted(pp1_results, key=lambda r: (r["iou_thr"], r["score_thr"])): wcsv.writerow(r)
    with open(out / "pp2_top10.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["delta_score", "delta_iou", "delta_leak", "thr", "miou", "refined"]); wcsv.writeheader()
        for r in results[:10]: wcsv.writerow({k: r[k] for k in wcsv.fieldnames})
    print(json.dumps({"base": base_miou, "pp2_best": pp2_top[0], "pp1_best": pp1_top}, indent=2), flush=True)

if __name__ == "__main__":
    main()
