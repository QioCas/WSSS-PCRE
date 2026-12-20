"""Write cache/plan_teacher.json and cache/plan_sam.json: the fixed settings in plan_templates/ plus this machine's paths.
Usage: python make_plans.py TEACHER_RUN_DIR OUTPUT_DIR
The SAM checkpoint is $SAM_CKPT, or pretrained/checkpoints/sam_vit_b_01ec64.pth. $SAM_DIR is only needed when
segment_anything is not installed as a package."""
import json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; T = Path(__file__).resolve().parent / "plan_templates"
teacher, out = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
a, b = (json.loads((T / f"{n}.json").read_text()) for n in ("teacher", "sam"))
for p in (a, b):
    p.update(teacher_run=teacher, data_folder=str(R / "dataset/VOC2012"), list_folder=str(R / "datasets/voc"),
             deps_folder=str(R.parents[1] / ".deps/pcre_inference"))
b.update(old_teacher_cache=str(out / "teacher_crf"), sam_module_dir=os.environ.get("SAM_DIR", str(R)),
         sam_checkpoint=os.environ.get("SAM_CKPT", str(R / "pretrained/checkpoints/sam_vit_b_01ec64.pth")))
(out / "plan_teacher.json").write_text(json.dumps(a, indent=1)); (out / "plan_sam.json").write_text(json.dumps(b, indent=1))
