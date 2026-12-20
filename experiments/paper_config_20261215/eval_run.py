"""Evaluate one run on VOC val: scales 1.0/1.25/1.5 + flip, max(scale1, mean), DenseCRF pos_w=3
(tools/infer_voc_checkpoint_pair.py). Also leaves eval/NAME/{config.json,checkpoints/} usable as teacher_run.
Usage: python eval_run.py NAME CHECKPOINT TRAIN_LOG LAYERS [LIMIT]"""
import json, re, sys, os
from argparse import Namespace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)
import infer_voc_checkpoint_pair as pair


def main():
    import torch
    here = Path(__file__).resolve().parent
    name, ckpt, log = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    layers, limit = int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 0
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    n = len({k.split("query_decoder.query_decoder.layers.")[1].split(".")[0]
             for k in state if "query_decoder.query_decoder.layers." in k})
    del state
    assert n == layers, f"query_decoder layers {n} != {layers}"
    cfg = json.loads((ROOT / "experiments/pcre_sat_20261117_200400_39e382/baseline/config.json").read_text())
    ns = vars(eval(re.search(r"args: (Namespace\(.*?\))\n", log.read_text()).group(1), {"Namespace": Namespace}))
    cfg.update(ns); cfg["query_decoder_layers"] = layers
    run = here / "eval" / (f"{name}_limit{limit}" if limit else name)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    link = run / "checkpoints" / "model_iter_00020000.pth"
    if link.is_symlink(): link.unlink()
    link.symlink_to(ckpt)
    if (run / "out" / name / "metrics.json").exists():
        res = json.loads((run / "out" / name / "metrics.json").read_text())
    else:
        opts = Namespace(limit=limit, scales=[1.0, 1.25, 1.5], crf_workers=4, gpu_memory_gib=6.0)
        res = pair.evaluate_one(name, run, run / "out", opts)
    print("RESULT", json.dumps({"name": name, "layers": n, "tau_low": cfg["prog_low_t"], "lambda2": cfg["w_seg2"],
          "shrinkage": ns.get("enable_sam_shrinkage"), "barrier": ns.get("enable_sam_crme_barrier"),
          "raw": res["raw"]["miou"] * 100, "crf": res["crf"]["miou"] * 100,
          "images": res["metadata"]["validation_images"], "seconds": res["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
