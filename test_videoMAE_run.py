#!/usr/bin/env python3
"""
Test a trained VideoMAE model from an MLflow run on a separate test dataset, and log the
results to their own MLflow experiment.

    python test_VideoMAE_run.py                     # uses RUN_ID set in the Settings block below
    python test_VideoMAE_run.py <run_id>            # or give the run id here (overrides RUN_ID)
    python test_VideoMAE_run.py <run_id> --test-dir /home/pc-008/videomae/Test
    python test_VideoMAE_run.py <run_id> --no-mlflow          # only save results locally

What it does
  1. Gets the model of training run <run_id> from MLflow (artifact best_model/). If the run
     never uploaded it (e.g. stopped with Ctrl+C), it uses the run's local output folder
     (tag out_dir)/best instead.
  2. Matches the test-set class folders to the model's classes (exact name, case-insensitive,
     then the same idNNN number). Test classes the model does not know are skipped and listed.
  3. Drops any test video whose file name was in the run's train/val/test split (leak check).
  4. Predicts every test video (16 evenly spaced frames, centre crop - same as validation).
  5. Saves + logs: accuracy, top-5 accuracy, macro precision/recall/f1, per-class report,
     every prediction, confusion matrix (csv + png), skipped classes, unreadable videos.

MLflow: results go to the experiment "VideoMAE-TestDataset" (files in
mlartifacts/VideoMAE-TestDataset/), NOT into the training run. The test run is linked with the
tags source_run_id / source_run_name, and the training run gets a tag external_test_run_id.

Layout of the test dataset: <test_dir>/<class_folder>/[<person_subfolder>/]*.mp4
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from decord import VideoReader, cpu
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from tqdm import tqdm
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_VideoMAE import (build_transforms, list_videos, mlflow_link_model,  # noqa: E402
                            mlflow_log_dataset)

# =========================
# Settings - change here or on the command line
# =========================
RUN_ID = "29f83a4d6ff8479b964078f51dd899c4"   # <-- put your MLflow training run id here
TEST_DIR = "/home/pc-008/videomae/Test"   # 52 exercises matching videomae/Train, no leaked videos
MLFLOW_URI = "http://127.0.0.1:5000"
TEST_EXPERIMENT = "VideoMAE-TestDataset"   # every VideoMAE test run goes here (MViT tests: test_MViT.py -> MViT-TestDataset)

ID_RE = re.compile(r"id[_\s-]?(\d+)", re.IGNORECASE)
HERE = os.path.dirname(os.path.abspath(__file__))


class TestVideos(Dataset):
    """Like the validation loader, but an unreadable video is reported, not replaced."""

    def __init__(self, samples, num_frames, transform):
        self.samples, self.num_frames, self.transform = samples, num_frames, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            vr = VideoReader(path, ctx=cpu(0))
            n = len(vr)
            ids = (np.linspace(0, n - 1, self.num_frames).astype(int) if n > self.num_frames else
                   np.concatenate([np.arange(n), np.full(self.num_frames - n, n - 1)]).astype(int))
            frames = vr.get_batch(ids).asnumpy()
            if frames.shape[-1] == 1:
                frames = np.repeat(frames, 3, axis=-1)
            video = self.transform(tv_tensors.Video(torch.from_numpy(frames).permute(0, 3, 1, 2)))
            return video.as_subclass(torch.Tensor), label, idx, True
        except Exception as e:
            print(f"[warn] cannot read {path}: {e}")
            size = self.transform.transforms[1].size  # CenterCrop size
            size = size[0] if isinstance(size, (list, tuple)) else size
            return torch.zeros(self.num_frames, 3, size, size), label, idx, False


def get_model_dir(client, run, work_dir):
    """best_model/ from MLflow, else the run's local <out_dir>/best."""
    import mlflow
    try:
        path = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="best_model",
                                                   dst_path=work_dir)
        if os.path.exists(os.path.join(path, "config.json")):
            return path, "mlflow:best_model"
    except Exception as e:
        print(f"[info] best_model not in MLflow ({str(e).splitlines()[0][:120]})")
    local = os.path.join(run.data.tags.get("out_dir", ""), "best")
    if os.path.exists(os.path.join(local, "config.json")):
        return local, f"local:{local}"
    raise SystemExit(f"No model found for run {run.info.run_id}: no best_model artifact and no {local}")


def get_split_names(run_id, work_dir):
    """Lower-case video file names the training run learned from or picked its checkpoint with
    (train/val), for the leak check. Its test list is not included: the model never trained on
    those videos, so testing on them again is fine (and is the normal case for videomae/Test)."""
    import mlflow
    names = set()
    for part in ("train", "val"):
        try:
            p = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f"split/{part}_list.txt",
                                                    dst_path=work_dir)
        except Exception:
            continue
        with open(p) as f:
            names |= {os.path.basename(l.rstrip("\n").split("\t")[-1]).lower() for l in f if l.strip()}
    return names


def match_classes(test_dir, label2id):
    """{test_folder: model label id} by exact name, then by idNNN. Returns (matched, skipped)."""
    by_name = {c.lower(): i for c, i in label2id.items()}
    by_num = defaultdict(list)
    for c, i in label2id.items():
        m = ID_RE.search(c)
        if m:
            by_num[int(m.group(1))].append(i)
    matched, skipped = {}, []
    for folder in sorted(os.listdir(test_dir)):
        if folder.startswith((".", "_")) or not os.path.isdir(os.path.join(test_dir, folder)):
            continue
        if folder.lower() in by_name:
            matched[folder] = by_name[folder.lower()]
            continue
        m = ID_RE.search(folder)
        hits = by_num.get(int(m.group(1)), []) if m else []
        if len(hits) == 1:
            matched[folder] = hits[0]
        else:
            skipped.append(folder)
    return matched, skipped


def training_metrics(client, run):
    """Train / val accuracy + f1 of the training run at its best epoch (= the model being tested),
    and its own held-out split test scores. Logged into the test run so one row shows both."""
    m = run.data.metrics
    best = int(m.get("best_epoch", 0))
    out = {}
    for key in ("train_accuracy", "train_f1", "val_accuracy", "val_f1"):
        hist = client.get_metric_history(run.info.run_id, key)
        at_best = [h.value for h in hist if h.step == best]
        if at_best or hist:
            out[key] = at_best[-1] if at_best else hist[-1].value
    for key in ("test_accuracy", "test_f1"):          # 15 % test split of the training data
        if key in m:
            out[f"split_{key}"] = m[key]
    if best:
        out["best_epoch"] = best
    return out


def link_test_model(client, test_run, source_model_id, src_run, metrics):
    """MLflow's runs table shows, in the "Models" column, models that live in the SAME experiment
    and were created by that run. The trained model lives in the training experiment, so a model
    record is made in the test experiment that points to the same weights, with the test scores."""
    import mlflow
    from mlflow.entities import LoggedModelInput, LoggedModelOutput
    if source_model_id:
        client.log_inputs(test_run.info.run_id, models=[LoggedModelInput(source_model_id)])
    name = src_run.data.tags.get("mlflow.runName", "VideoMAE")
    name = name.rsplit("-", 1)[0] if name.count("-") >= 2 else name      # VideoMAE-51cls
    rec = mlflow.create_external_model(
        name=name, source_run_id=test_run.info.run_id, experiment_id=test_run.info.experiment_id,
        model_type="VideoMAE",
        tags={"weights": f"runs:/{src_run.info.run_id}/best_model", "source_run_id": src_run.info.run_id,
              "source_model_id": source_model_id or ""})
    client.log_outputs(test_run.info.run_id, [LoggedModelOutput(rec.model_id, 0)])
    mlflow.log_metrics({k: v for k, v in metrics.items() if k.startswith("test_")},
                       run_id=test_run.info.run_id, model_id=rec.model_id)
    return rec.model_id


def save_confusion_png(cm, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(names)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), max(7, n * 0.33)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), names, rotation=90, fontsize=7)
    ax.set_yticks(range(n), names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id", nargs="?", default=RUN_ID,
                    help=f"MLflow run id of the training run (default: RUN_ID in the script = {RUN_ID})")
    ap.add_argument("--test-dir", default=TEST_DIR)
    ap.add_argument("--mlflow-uri", default=MLFLOW_URI)
    ap.add_argument("--experiment", default=TEST_EXPERIMENT, help="MLflow experiment for the test results")
    ap.add_argument("--out-dir", default=None, help="default: Models/test_results/<run name>_<time>/")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--keep-overlap", action="store_true",
                    help="do not drop test videos whose names were in the training run's split")
    ap.add_argument("--no-mlflow", action="store_true", help="read the run from MLflow but log nothing")
    args = ap.parse_args()
    args.run_id = (args.run_id or "").strip()
    if not args.run_id:
        ap.error("no run id: set RUN_ID at the top of the script or pass it: python test_VideoMAE_run.py <run_id>")
    args.test_dir = os.path.abspath(os.path.expanduser(args.test_dir))
    if not os.path.isdir(args.test_dir):
        raise SystemExit(f"Test folder not found: {args.test_dir}")

    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(args.mlflow_uri)
    client = MlflowClient()
    try:
        src = client.get_run(args.run_id)
    except Exception as e:
        raise SystemExit(f"Cannot read run {args.run_id} from {args.mlflow_uri} - is the MLflow server "
                         f"running and the id right? ({str(e).splitlines()[0]})")
    src_name = src.data.tags.get("mlflow.runName", args.run_id[:8])
    src_exp = client.get_experiment(src.info.experiment_id).name
    print(f"Training run: {src_name}  ({src_exp}, {src.info.status})")
    arch = (src.data.params.get("model.arch") or src.data.params.get("model") or src.data.tags.get("arch") or "").lower()
    if "mvit" in arch or "mvit" in src_exp.lower():
        raise SystemExit(f"Run {args.run_id} is an MViT model ({src_exp}). Test it with:\n"
                         f"    python test_MViT.py {args.run_id}\n(results go to MViT-TestDataset)")

    out_dir = args.out_dir or os.path.join(HERE, "Models", "test_results",
                                           f"{src_name}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_download")
    os.makedirs(work, exist_ok=True)

    # ---- model ----
    model_dir, model_source = get_model_dir(client, src, work)
    print(f"Model: {model_source}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoMAEForVideoClassification.from_pretrained(model_dir).to(device).eval()
    processor = VideoMAEImageProcessor.from_pretrained(model_dir)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    num_frames = model.config.num_frames
    size = processor.crop_size.get("height", 224) if hasattr(processor, "crop_size") else 224
    _, val_tf = build_transforms(size, processor.image_mean, processor.image_std)

    # ---- classes + videos ----
    matched, skipped_classes = match_classes(args.test_dir, label2id)
    if not matched:
        raise SystemExit("None of the test class folders match the model's classes.")
    samples = []
    for folder, lab in matched.items():
        samples += [(p, lab) for p in list_videos(os.path.join(args.test_dir, folder))]
    skipped_videos = sum(len(list_videos(os.path.join(args.test_dir, f))) for f in skipped_classes)
    tested_ids = sorted(set(matched.values()))
    not_in_test = [id2label[i] for i in sorted(id2label) if i not in tested_ids]
    print(f"[classes] model {len(id2label)} | tested {len(tested_ids)} | test folders skipped "
          f"(unknown to model) {len(skipped_classes)} ({skipped_videos} videos)")

    overlap = []
    if not args.keep_overlap:
        used = get_split_names(args.run_id, work)
        overlap = [(p, l) for p, l in samples if os.path.basename(p).lower() in used]
        if overlap:
            print(f"[leak] {len(overlap)} test videos were used by the training run - dropped")
            drop = set(overlap)
            samples = [s for s in samples if s not in drop]
    if not samples:
        raise SystemExit("No test videos left.")
    print(f"[data] {len(samples)} test videos")

    # ---- predict ----
    loader = DataLoader(TestVideos(samples, num_frames, val_tf), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    k = min(5, len(id2label))
    rows, failed = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y, idx, ok in tqdm(loader, desc="Test"):
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                probs = model(pixel_values=x.to(device, non_blocking=True)).logits.float().softmax(1).cpu()
            top_p, top_i = probs.topk(k, 1)
            for j in range(len(y)):
                path = samples[int(idx[j])][0]
                if not ok[j]:
                    failed.append(path)
                    continue
                rows.append({"video": path, "true": int(y[j]), "pred": int(top_i[j, 0]),
                             "conf": float(top_p[j, 0]), "topk": top_i[j].tolist(),
                             "topk_p": top_p[j].tolist()})
    secs = time.time() - t0
    if not rows:
        raise SystemExit("No test video could be read.")

    # ---- metrics ----
    y_true = [r["true"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    metrics = {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_top5_accuracy": float(np.mean([r["true"] in r["topk"] for r in rows])),
        # macro over the classes present in the test set
        "test_precision": precision_score(y_true, y_pred, labels=tested_ids, average="macro", zero_division=0),
        "test_recall": recall_score(y_true, y_pred, labels=tested_ids, average="macro", zero_division=0),
        "test_f1": f1_score(y_true, y_pred, labels=tested_ids, average="macro", zero_division=0),
        "test_mean_confidence": float(np.mean([r["conf"] for r in rows])),
        "test_videos": len(rows),
        "test_classes": len(tested_ids),
        "unreadable_videos": len(failed),
        "skipped_test_classes": len(skipped_classes),
        "dropped_overlap_videos": len(overlap),
        "seconds_per_video": secs / max(1, len(rows) + len(failed)),
    }

    # ---- files ----
    with open(os.path.join(out_dir, "test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "true_class", "pred_class", "confidence", "correct", "top5"])
        for r in rows:
            w.writerow([r["video"], id2label[r["true"]], id2label[r["pred"]], f"{r['conf']:.4f}",
                        int(r["true"] == r["pred"]),
                        " | ".join(f"{id2label[i]}:{p:.3f}" for i, p in zip(r["topk"], r["topk_p"]))])

    per_class = []
    for i in tested_ids:
        mine = [r for r in rows if r["true"] == i]
        ok = sum(r["pred"] == i for r in mine)
        wrong = Counter(id2label[r["pred"]] for r in mine if r["pred"] != i).most_common(1)
        per_class.append((id2label[i], len(mine), ok, ok / len(mine) if mine else 0.0,
                          f"{wrong[0][0]} ({wrong[0][1]})" if wrong else ""))
    per_class.sort(key=lambda t: t[3])
    with open(os.path.join(out_dir, "per_class_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "videos", "correct", "accuracy", "most_confused_with"])
        w.writerows([(c, n, ok, f"{a:.4f}", mc) for c, n, ok, a, mc in per_class])

    lines = [f"Training run : {src_name} ({args.run_id}, experiment {src_exp})",
             f"Model        : {model_source}",
             f"Test dataset : {args.test_dir}", ""]
    lines += [f"{k:<24} {v:.4f}" if isinstance(v, float) else f"{k:<24} {v}" for k, v in metrics.items()]
    lines += ["", f"{'class (worst first)':<50} {'videos':>6} {'correct':>7} {'acc':>7}  most confused with"]
    lines += [f"{c:<50} {n:>6} {ok:>7} {a:>7.3f}  {mc}" for c, n, ok, a, mc in per_class]
    with open(os.path.join(out_dir, "test_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    cm_ids = sorted(set(tested_ids) | set(y_pred))          # rows = tested classes, cols include wrong preds
    cm = confusion_matrix(y_true, y_pred, labels=cm_ids)
    names = [id2label[i] for i in cm_ids]
    with open(os.path.join(out_dir, "confusion_matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ pred", *names])
        for n, row in zip(names, cm):
            w.writerow([n, *row.tolist()])
    try:
        save_confusion_png(cm, names, os.path.join(out_dir, "confusion_matrix.png"))
    except Exception as e:
        print(f"[warn] confusion matrix image failed: {e}")

    with open(os.path.join(out_dir, "skipped_classes.txt"), "w") as f:
        f.write(f"Test folders skipped - class not known to the model ({len(skipped_classes)}, "
                f"{skipped_videos} videos)\n\n" + "".join(c + "\n" for c in skipped_classes))
        f.write(f"\nModel classes with no videos in the test set ({len(not_in_test)})\n\n"
                + "".join(c + "\n" for c in not_in_test))
        f.write(f"\nTest folder -> model class ({len(matched)})\n\n"
                + "".join(f"{t} -> {id2label[i]}\n" for t, i in matched.items()))
    with open(os.path.join(out_dir, "problem_videos.txt"), "w") as f:
        f.write(f"Unreadable videos ({len(failed)})\n" + "".join(p + "\n" for p in failed))
        f.write(f"\nDropped - already used by the training run ({len(overlap)})\n"
                + "".join(p + "\n" for p, _ in overlap))
    config = {"source_run_id": args.run_id, "source_run_name": src_name, "source_experiment": src_exp,
              "model_source": model_source, "test_dir": args.test_dir, "num_frames": num_frames,
              "img_size": size, "batch_size": args.batch_size, "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "keep_overlap": args.keep_overlap, "command": " ".join(sys.argv), "metrics": metrics}
    with open(os.path.join(out_dir, "test_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "\n".join(lines[4:4 + len(metrics)]))
    print("\nWorst classes:")
    for c, n, ok, a, mc in per_class[:5]:
        print(f"  {a:6.1%}  {c}  ({ok}/{n})" + (f"  -> mostly {mc}" if mc else ""))
    print(f"\nResults: {out_dir}")

    # ---- MLflow: separate experiment ----
    if not args.no_mlflow:
        if mlflow.get_experiment_by_name(args.experiment) is None:
            mlflow.create_experiment(args.experiment, artifact_location=f"mlflow-artifacts:/{args.experiment}")
        mlflow.set_experiment(args.experiment)
        model_id = None
        try:   # model record of the training run (created now for older runs) -> "Models" column
            model_id = mlflow_link_model(args.run_id, src_name.rsplit("-", 1)[0] if src_name.count("-") >= 2
                                         else src_name, params={"classes": len(id2label)})
        except Exception as e:
            print(f"[warn] MLflow model record failed: {e}")
        with mlflow.start_run(run_name=f"test-{src_name}-{time.strftime('%Y%m%d_%H%M%S')}") as run:
            mlflow.set_tags({"run_id": run.info.run_id, "model_id": model_id or "",
                             "source_run_id": args.run_id, "source_run_name": src_name,
                             "source_experiment": src_exp, "test_dir": args.test_dir,
                             "model_source": model_source, "gpu": config["gpu"],
                             "command": config["command"],
                             "mlflow.note.content": f"External test of training run {src_name} "
                                                    f"({args.run_id}) on {args.test_dir}"})
            mlflow.log_params({"source_run_id": args.run_id, "test_dir": args.test_dir,
                               "num_frames": num_frames, "img_size": size, "batch_size": args.batch_size,
                               "model_classes": len(id2label), "keep_overlap": args.keep_overlap})
            mlflow.log_metrics(metrics, model_id=model_id)
            try:   # train / val accuracy of the tested model, next to the test accuracy
                mlflow.log_metrics(training_metrics(client, src))
            except Exception as e:
                print(f"[warn] could not copy the training metrics: {e}")
            try:
                link_test_model(client, run, model_id, src, metrics)
            except Exception as e:
                print(f"[warn] could not add the model to the test run: {e}")
            try:   # "Dataset" column
                mlflow_log_dataset([(r["video"], r["true"]) for r in rows], id2label, args.test_dir, "testing")
            except Exception as e:
                print(f"[warn] MLflow dataset logging failed: {e}")
            for f in ("test_report.txt", "test_predictions.csv", "per_class_results.csv",
                      "confusion_matrix.csv", "confusion_matrix.png", "skipped_classes.txt",
                      "problem_videos.txt", "test_config.json"):
                p = os.path.join(out_dir, f)
                if os.path.exists(p):
                    mlflow.log_artifact(p)
            mlflow.log_artifact(os.path.abspath(__file__), artifact_path="code")
            try:   # link back from the training run
                client.set_tag(args.run_id, "external_test_run_id", run.info.run_id)
                client.set_tag(args.run_id, "external_test_accuracy", f"{metrics['test_accuracy']:.4f}")
            except Exception as e:
                print(f"[warn] could not tag the training run: {e}")
            print(f"MLflow: experiment '{args.experiment}', run {run.info.run_id}")
    import shutil
    shutil.rmtree(work, ignore_errors=True)       # downloaded model copy (~330 MB), no longer needed


if __name__ == "__main__":
    main()
