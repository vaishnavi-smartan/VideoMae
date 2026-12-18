#!/usr/bin/env python3
"""
Fine-tune VideoMAE (HuggingFace transformers) on an exercise video dataset.

Dataset path: change DATA_DIR in the "Settings" block below, or pass --data-dir.
Default: /home/pc-008/videomae/Train

Two ways to give the data:
  A) One unsplit dataset (default, DATA_DIR / --data-dir):
        <data_dir>/<class_folder>/[<person_subfolder>/]*.mp4
     Every class is split into train / val / test in memory (nothing is copied or moved),
     default 80 / 10 / 10 (--val-ratio, --test-ratio). The split is leak-safe like
     split_train_test.py: segments of one clip (--group clip) or one whole person
     (--group person) always stay on the same side.
       train -> used to train
       val   -> checked every epoch, picks the best checkpoint / early stopping
       test  -> used ONCE at the end on the best checkpoint (never seen while training)
  B) Already split folders:
        --train-dir <dir> --val-dir <dir> [--test-dir <dir>]   (each <dir>/<class_folder>/**/*.mp4)

Classes: by default every class folder is used (--num-classes 0). With --num-classes N the
N folders with the most videos are used, or pass --classes-file (one folder name per line).

MLflow: runs are logged to the "VideoMAE" experiment. Start the server first, from this folder:
    mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts \\
        --host 127.0.0.1 --port 5000

Usage:
    python train_VideoMAE.py                                         # videomae/Train, 80/10/10
    python train_VideoMAE.py --data-dir /path/to/other_dataset
    python train_VideoMAE.py --val-ratio 0.1 --test-ratio 0.1 --group person
    python train_VideoMAE.py --train-dir /p/train --val-dir /p/val --test-dir /p/test
    python train_VideoMAE.py --limit-per-class 3 --epochs 1 --no-mlflow   # quick smoke test

Output (--out-dir, default ./Models/VideoMAE_<N>cls_<timestamp>/):
    best/                  HuggingFace model dir (VideoMAEForVideoClassification.from_pretrained)
    best_state_dict.pt
    class_map.json         {index: class_folder}
    split.json             which videos went to train / val / test
    train_list.txt, val_list.txt, test_list.txt   <class>\t<video path>
    train_log.txt
    test_report.txt        test accuracy / precision / recall / f1 + per-class accuracy
    test_predictions.csv   every test video: true class, predicted class
"""
import argparse
import csv
import json
import math
import os
import random
import time
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from decord import VideoReader, cpu
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import (VideoMAEForVideoClassification, VideoMAEImageProcessor,
                          get_cosine_schedule_with_warmup)

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

# =========================
# Settings - change the dataset path / split here (or pass --data-dir etc. on the command line)
# =========================
DATA_DIR = "/home/pc-008/videomae/Train"   # <data_dir>/<class_folder>/[<person_subfolder>/]*.mp4
VAL_RATIO = 0.10                          # fraction of every class used for validation
TEST_RATIO = 0.10                         # fraction of every class used for the final test
NUM_CLASSES = 0                           # 0 = use every class folder in DATA_DIR
# Ready-made split folders. When TRAIN_DIR and VAL_DIR are set they are used as they are and
# DATA_DIR / VAL_RATIO / TEST_RATIO are ignored. Set them to None to split DATA_DIR instead.
TRAIN_DIR = "/home/pc-008/videomae/Train"
VAL_DIR = "/home/pc-008/videomae/Val"
TEST_DIR = "/home/pc-008/videomae/Test"


# =========================
# Utils
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_videos(folder):
    """All videos under folder, including person/date subfolders."""
    out = []
    for root, _, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files if f.lower().endswith(VIDEO_EXTS)]
    return sorted(out)


def find_duplicate_classes(roots):
    """Classes that contain the same video name (case-insensitive) more than once, inside one
    class or across the given folders (e.g. train/val/test dirs), or shared with another class.
    Such videos could land in train AND val/test, so the whole class is skipped.
    Returns {class: [relative paths of the duplicated videos]}."""
    where = {}                                   # video name -> [(class, rel path)]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for cls in sorted(os.listdir(root)):
            cdir = os.path.join(root, cls)
            if cls.startswith(".") or not os.path.isdir(cdir):
                continue
            for path in list_videos(cdir):
                rel = os.path.relpath(path, root)
                if len(roots) > 1:
                    rel = os.path.join(os.path.basename(os.path.normpath(root)), rel)
                where.setdefault(os.path.basename(path).lower(), []).append((cls, rel))
    dup = {}
    for hits in where.values():
        if len(hits) > 1:
            for cls, _ in hits:
                dup.setdefault(cls, []).extend(rel for _, rel in hits)
    return {c: sorted(set(v)) for c, v in sorted(dup.items())}


def select_classes(train_dir, num_classes, classes_file=None, exclude=()):
    all_classes = sorted(d for d in os.listdir(train_dir)
                         if os.path.isdir(os.path.join(train_dir, d)) and not d.startswith(".")
                         and d not in exclude)
    if classes_file:
        with open(classes_file) as f:
            chosen = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        missing = [c for c in chosen if c not in all_classes]
        if missing:
            raise SystemExit(f"Classes in {classes_file} not found in {train_dir} "
                             f"(or skipped for duplicates): {missing}")
    elif num_classes <= 0 or len(all_classes) <= num_classes:
        chosen = all_classes
    else:
        counts = {c: len(list_videos(os.path.join(train_dir, c))) for c in all_classes}
        chosen = sorted(all_classes, key=lambda c: (-counts[c], c))[:num_classes]
        print(f"[classes] {len(all_classes)} folders found, using top {num_classes} by video count "
              f"(min {counts[chosen[-1]]} videos).")
    if num_classes > 0 and len(chosen) != num_classes:
        why = f" ({len(exclude)} skipped for duplicate videos)" if exclude else ""
        raise SystemExit(f"Need {num_classes} classes, found {len(chosen)} in {train_dir}{why}. "
                         f"Set NUM_CLASSES = 0 (all usable classes) or {len(chosen)}, "
                         f"or pass --num-classes {len(chosen)}.")
    return sorted(chosen)


# =========================
# Dataset
# =========================
class VideoClipDataset(Dataset):
    def __init__(self, samples, num_frames, transform, train):
        self.samples = samples  # [(path, label)]
        self.num_frames = num_frames
        self.transform = transform
        self.train = train

    def __len__(self):
        return len(self.samples)

    def _indices(self, total):
        n = self.num_frames
        if total <= n:
            return np.concatenate([np.arange(total), np.full(n - total, total - 1)]).astype(int)
        if self.train:
            # segment-based sampling: one random frame from each of n equal segments
            edges = np.linspace(0, total, n + 1)
            return np.array([random.randint(int(edges[i]), max(int(edges[i]), int(edges[i + 1]) - 1))
                             for i in range(n)])
        return np.linspace(0, total - 1, n).astype(int)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            vr = VideoReader(path, ctx=cpu(0))
            frames = vr.get_batch(self._indices(len(vr))).asnumpy()  # (T,H,W,C) uint8
            if frames.shape[-1] == 1:
                frames = np.repeat(frames, 3, axis=-1)
            video = tv_tensors.Video(torch.from_numpy(frames).permute(0, 3, 1, 2))  # (T,C,H,W)
            video = self.transform(video)  # same random params for every frame
            return video.as_subclass(torch.Tensor), label
        except Exception as e:
            print(f"[warn] failed to load {path}: {e}")
            return self.__getitem__(random.randrange(len(self)))


def samples_from_dir(root_dir, classes):
    samples = []
    for idx, cls in enumerate(classes):
        cdir = os.path.join(root_dir, cls)
        if not os.path.isdir(cdir):
            print(f"[warn] {cdir} missing - class '{cls}' has no videos in {root_dir}")
            continue
        samples += [(p, idx) for p in list_videos(cdir)]
    return samples


def split_data_dir(data_dir, classes, val_ratio, test_ratio, group, seed):
    """Per-class leak-safe train/val/test split (grouping logic from split_train_test.py)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from split_train_test import split_class
    rng = random.Random(seed)
    train, val, test = [], [], []
    for idx, cls in enumerate(classes):
        cdir = os.path.join(data_dir, cls)
        vids, seen = [], set()
        for path in list_videos(cdir):
            name = os.path.basename(path).lower()
            if name in seen:            # same video copied into two folders (e.g. _id624_ vs _ID624_)
                print(f"[warn] duplicate video skipped: {os.path.relpath(path, data_dir)}")
                continue
            seen.add(name)
            rel = os.path.relpath(os.path.dirname(path), cdir)
            # lower-case so person folders differing only in case count as one person
            vids.append((path, "(class folder)" if rel == "." else rel.split(os.sep)[0].lower()))
        parts = split_class(vids, group, test_ratio, val_ratio, rng)
        train += [(p, idx) for p, _ in parts["train"]]
        val += [(p, idx) for p, _ in parts["val"]]
        test += [(p, idx) for p, _ in parts["test"]]
        for part in ("val", "test"):
            if not parts[part] and (val_ratio if part == "val" else test_ratio) > 0:
                print(f"[warn] class '{cls}' has no {part} videos")
    return train, val, test


def build_transforms(size, mean, std):
    train_tf = v2.Compose([
        v2.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True),
        v2.RandomHorizontalFlip(p=0.3),
        v2.RandomApply([v2.RandomRotation(15)], p=0.3),
        v2.RandomApply([v2.ColorJitter(0.3, 0.3, 0.2)], p=0.3),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])
    val_tf = v2.Compose([
        v2.Resize(size, antialias=True),
        v2.CenterCrop(size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])
    return train_tf, val_tf


# =========================
# Train / eval
# =========================
def run_epoch(model, loader, device, criterion, amp_dtype, optimizer=None, scheduler=None,
              scaler=None, grad_accum=1, desc="", return_preds=False):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, labels = 0.0, [], []
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(tqdm(loader, desc=desc)):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), \
                torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(pixel_values=x).logits
            loss = criterion(logits.float(), y)
        if train:
            scaler.scale(loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        total_loss += loss.item()
        preds += logits.argmax(1).tolist()
        labels += y.tolist()
    metrics = {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall": recall_score(labels, preds, average="macro", zero_division=0),
        "f1": f1_score(labels, preds, average="macro", zero_division=0),
    }
    return (metrics, preds, labels) if return_preds else metrics


def mlflow_link_model(run_id, name, artifact_path="best_model", params=None):
    """Make the run's model visible in MLflow's "Models" column: find (or create) a logged model
    record for training run <run_id> and attach it as the run's output. The weights stay in the
    run's <artifact_path>/ folder; the record only points to them. Returns the model id."""
    import mlflow
    from mlflow.entities import LoggedModelOutput
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    run = client.get_run(run_id)
    found = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id],
                                        filter_string=f"source_run_id = '{run_id}'", output_format="list")
    if found:
        return found[0].model_id
    model = mlflow.create_external_model(
        name=name, source_run_id=run_id, experiment_id=run.info.experiment_id, model_type="VideoMAE",
        params={k: str(v) for k, v in (params or {}).items()},
        tags={"weights": f"runs:/{run_id}/{artifact_path}", "source_run_id": run_id})
    client.log_outputs(run_id, [LoggedModelOutput(model.model_id, 0)])
    return model.model_id


def mlflow_log_dataset(samples, classes, root, context, split_names=None):
    """Fill MLflow's "Dataset" column: log the list of videos used (path, class[, split])."""
    import warnings
    import mlflow
    import pandas as pd
    rows = []
    for part, items in (split_names or {"all": samples}).items():
        rows += [{"video": os.path.relpath(p, root), "class": classes[l], "split": part} for p, l in items]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = mlflow.data.from_pandas(pd.DataFrame(rows), source=root,
                                     name=os.path.basename(os.path.normpath(root)))
        mlflow.log_input(ds, context=context)


def write_run_setup(out_dir, args, classes, splits, model, processor, extra):
    """Write everything that describes this run into <out_dir>/config/ (logged to MLflow as-is)."""
    import platform
    import subprocess
    import transformers
    cfg_dir = os.path.join(out_dir, "config")
    os.makedirs(cfg_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        git = ""
    config = {
        "args": vars(args),
        "script_defaults": {"DATA_DIR": DATA_DIR, "VAL_RATIO": VAL_RATIO, "TEST_RATIO": TEST_RATIO,
                            "NUM_CLASSES": NUM_CLASSES},
        "derived": extra,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "classes": classes,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "transformers": transformers.__version__,
                        "gpu": gpu, "git_commit": git, "command": " ".join(sys.argv)},
    }
    with open(os.path.join(cfg_dir, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)
    model.config.to_json_file(os.path.join(cfg_dir, "model_config.json"))
    processor.save_pretrained(cfg_dir)                       # preprocessor_config.json
    with open(os.path.join(cfg_dir, "data_summary.csv"), "w", newline="") as f:   # videos per class/split
        w = csv.writer(f)
        w.writerow(["class", *splits.keys(), "total"])
        for i, c in enumerate(classes):
            n = [sum(1 for _, l in v if l == i) for v in splits.values()]
            w.writerow([c, *n, sum(n)])
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                text=True, timeout=60).stdout
    except Exception as e:
        freeze = f"# pip freeze failed: {e}\n"
    with open(os.path.join(cfg_dir, "requirements_freeze.txt"), "w") as f:
        f.write(freeze)
    return config


def evaluate_test(model, loader, samples, classes, out_dir, device, criterion, amp_dtype, mlflow):
    """Load the best checkpoint, score the held-out test split, save + log the results."""
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_state_dict.pt"), map_location=device))
    te, preds, labels = run_epoch(model, loader, device, criterion, amp_dtype, desc="Test (best model)",
                                  return_preds=True)
    lines = ["TEST (best val checkpoint)  " + "  ".join(f"{k}={v:.4f}" for k, v in te.items()), "",
             f"{'class':<50} {'correct':>8} {'total':>6} {'acc':>7}"]
    for i, cls in enumerate(classes):
        tot = sum(1 for l in labels if l == i)
        ok = sum(1 for l, p in zip(labels, preds) if l == i and p == i)
        lines.append(f"{cls:<50} {ok:>8} {tot:>6} {ok / tot if tot else 0:>7.3f}")
    report = os.path.join(out_dir, "test_report.txt")
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    pred_csv = os.path.join(out_dir, "test_predictions.csv")
    with open(pred_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "true_class", "pred_class", "correct"])
        for (path, _), l, p in zip(samples, labels, preds):
            w.writerow([path, classes[l], classes[p], int(l == p)])
    print("\n" + lines[0] + f"\nPer-class results: {report}")
    if mlflow:
        mlflow.log_metrics({f"test_{k}": v for k, v in te.items()})
        mlflow.log_artifact(report)
        mlflow.log_artifact(pred_csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DATA_DIR,
                    help=f"unsplit dataset: <data_dir>/<class>/[<person>/]*.mp4 (default {DATA_DIR})")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="with --data-dir: val fraction per class")
    ap.add_argument("--test-ratio", type=float, default=TEST_RATIO, help="with --data-dir: test fraction per class")
    ap.add_argument("--group", choices=["clip", "person", "none"], default="clip",
                    help="with --data-dir: keep segments of a clip (or a whole person) on one side")
    ap.add_argument("--train-dir", default=TRAIN_DIR)
    ap.add_argument("--val-dir", default=VAL_DIR)
    ap.add_argument("--test-dir", default=TEST_DIR, help="optional, with --train-dir/--val-dir")
    ap.add_argument("--num-classes", type=int, default=NUM_CLASSES, help="0 = all class folders")
    ap.add_argument("--keep-duplicate-classes", action="store_true",
                    help="do not skip classes with duplicate videos (only drop the extra copies)")
    ap.add_argument("--classes-file", default=None, help="txt file, one class folder name per line")
    ap.add_argument("--model", default="MCG-NJU/videomae-base-finetuned-kinetics",
                    help="HF checkpoint, e.g. MCG-NJU/videomae-base, MCG-NJU/videomae-large-finetuned-kinetics")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size * grad-accum")
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone LR (head uses 10x)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--freeze-layers", type=int, default=0,
                    help="freeze patch embedding + first N encoder layers (0 = train everything)")
    ap.add_argument("--patience", type=int, default=8, help="early stop after N epochs w/o val acc gain")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--mlflow-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--mlflow-log-state-dict", action="store_true",
                    help="also upload best_state_dict.pt (~330 MB; best_model/ already has the weights)")
    ap.add_argument("--mlflow-experiment", default="VideoMAE",
                    help="MLflow experiment; its files go to mlartifacts/<name>/ on the server")
    ap.add_argument("--limit-per-class", type=int, default=0, help="debug: use only N videos per class per split")
    args = ap.parse_args()
    if bool(args.train_dir) != bool(args.val_dir):
        ap.error("give both --train-dir and --val-dir (or neither, to split --data-dir)")
    if args.train_dir:
        args.data_dir = None        # already split folders win over --data-dir
    elif args.val_ratio + args.test_ratio >= 1:
        ap.error("--val-ratio + --test-ratio must be below 1")
    for k in ("data_dir", "train_dir", "val_dir", "test_dir", "classes_file"):
        if getattr(args, k):
            setattr(args, k, os.path.abspath(os.path.expanduser(getattr(args, k))))

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("[warn] CUDA not available - training VideoMAE on CPU will be extremely slow.")

    src = args.data_dir or args.train_dir
    if not os.path.isdir(src):
        raise SystemExit(f"Dataset folder not found: {src}")
    print(f"Dataset: {src}")

    # ---- classes / data ----
    skipped = {} if args.keep_duplicate_classes else find_duplicate_classes(
        [args.data_dir] if args.data_dir else [args.train_dir, args.val_dir, args.test_dir])
    if skipped:
        print(f"[classes] skipping {len(skipped)} class(es) that contain duplicate videos:")
        for c, files in skipped.items():
            print(f"    {c}  ({len(files)} duplicated files)")
    classes = select_classes(src, args.num_classes, args.classes_file, exclude=set(skipped))
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Models",
                                           f"VideoMAE_{len(classes)}cls_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.txt")
    skipped_path = os.path.join(out_dir, "skipped_classes.txt")
    with open(skipped_path, "w") as f:
        f.write(f"Classes skipped because the same video appears more than once ({len(skipped)})\n\n")
        for c, files in skipped.items():
            f.write(f"{c}\n" + "".join(f"    {x}\n" for x in files) + "\n")
    if skipped:
        print(f"[classes] list saved: {skipped_path}")
    id2label = {i: c for i, c in enumerate(classes)}
    with open(os.path.join(out_dir, "class_map.json"), "w") as f:
        json.dump(id2label, f, indent=2)

    processor = VideoMAEImageProcessor.from_pretrained(args.model)
    size = processor.crop_size.get("height", 224) if hasattr(processor, "crop_size") else 224
    train_tf, val_tf = build_transforms(size, processor.image_mean, processor.image_std)

    model = VideoMAEForVideoClassification.from_pretrained(
        args.model,
        num_labels=len(classes),
        id2label=id2label,
        label2id={c: i for i, c in id2label.items()},
        ignore_mismatched_sizes=True,  # replace the 400-class Kinetics head
    )
    num_frames = model.config.num_frames  # VideoMAE position embeddings are fixed (16 for base)

    if args.data_dir:
        train_samples, val_samples, test_samples = split_data_dir(
            args.data_dir, classes, args.val_ratio, args.test_ratio, args.group, args.seed)
    else:
        train_samples, val_samples = samples_from_dir(args.train_dir, classes), samples_from_dir(args.val_dir, classes)
        test_samples = samples_from_dir(args.test_dir, classes) if args.test_dir else []
    if args.limit_per_class:
        def lim(s):
            seen = Counter()
            return [x for x in s if (seen.update([x[1]]) or seen[x[1]] <= args.limit_per_class)]
        train_samples, val_samples, test_samples = lim(train_samples), lim(val_samples), lim(test_samples)
    split = {"train": train_samples, "val": val_samples, "test": test_samples}
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(split, f)
    for part, samples in split.items():       # readable lists: <class>\t<video path>
        with open(os.path.join(out_dir, f"{part}_list.txt"), "w") as f:
            f.writelines(f"{classes[l]}\t{p}\n" for p, l in samples)
    print(f"[data] train {len(train_samples)}, val {len(val_samples)}, test {len(test_samples)} videos, "
          f"{len(classes)} classes  (lists saved in {out_dir})")

    train_ds = VideoClipDataset(train_samples, num_frames, train_tf, train=True)
    val_ds = VideoClipDataset(val_samples, num_frames, val_tf, train=False)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(VideoClipDataset(test_samples, num_frames, val_tf, train=False),
                             batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                             pin_memory=pin) if test_samples else None

    counts = Counter(l for _, l in train_ds.samples)
    print(f"[data] train videos per class: min {min(counts.values())}, max {max(counts.values())}")

    # ---- freeze (optional) ----
    if args.freeze_layers > 0:
        for p in model.videomae.embeddings.parameters():
            p.requires_grad = False
        for layer in model.videomae.encoder.layer[:args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_train:,}")

    # ---- optimizer: higher LR for the new classifier head ----
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("classifier", "fc_norm"))]
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * 10},
    ], weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)

    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    # ---- full run description -> <out_dir>/config/ ----
    run_config = write_run_setup(out_dir, args, classes,
                                 {"train": train_samples, "val": val_samples, "test": test_samples},
                                 model, processor, {
                                     "num_frames": num_frames, "img_size": size, "num_classes": len(classes),
                                     "trainable_params": n_train, "head_lr": args.lr * 10,
                                     "effective_batch": args.batch_size * args.grad_accum,
                                     "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                                     "warmup_steps": int(args.warmup_ratio * total_steps),
                                     "amp_dtype": str(amp_dtype), "device": str(device),
                                     "optimizer": "AdamW (head lr x10)", "scheduler": "cosine with warmup",
                                     "train_transforms": str(train_tf), "val_transforms": str(val_tf)})

    # ---- MLflow (optional) ----
    mlflow = None
    if not args.no_mlflow:
        try:
            import mlflow as _mlflow
            _mlflow.set_tracking_uri(args.mlflow_uri)
            if _mlflow.get_experiment_by_name(args.mlflow_experiment) is None:
                # own artifact folder: <server --artifacts-destination>/<experiment name>/
                _mlflow.create_experiment(args.mlflow_experiment,
                                          artifact_location=f"mlflow-artifacts:/{args.mlflow_experiment}")
            _mlflow.set_experiment(args.mlflow_experiment)
            _mlflow.start_run(run_name=f"VideoMAE-{len(classes)}cls-{time.strftime('%Y%m%d_%H%M%S')}",
                              log_system_metrics=True)          # GPU / CPU / RAM usage over time
            mlflow = _mlflow
            env = run_config["environment"]
            mlflow.set_tags({"model": args.model, "dataset": src, "group": args.group,
                             "gpu": env["gpu"], "git_commit": env["git_commit"],
                             "torch": env["torch"], "transformers": env["transformers"],
                             "out_dir": out_dir, "command": env["command"],
                             "run_id": mlflow.active_run().info.run_id})
            mlflow.log_params({**vars(args), **run_config["derived"],
                               **{f"{k}_videos": v for k, v in run_config["split_sizes"].items()}})
            mlflow.log_artifacts(os.path.join(out_dir, "config"), artifact_path="config")
            mlflow.log_artifact(os.path.join(out_dir, "class_map.json"), artifact_path="config")
            mlflow.log_artifact(os.path.join(out_dir, "split.json"), artifact_path="split")
            mlflow.log_artifact(skipped_path, artifact_path="split")
            mlflow.log_params({"skipped_classes_count": len(skipped)})
            try:
                mlflow_log_dataset(None, classes, src, "training",
                                   {"train": train_samples, "val": val_samples, "test": test_samples})
            except Exception as e:
                print(f"[warn] MLflow dataset logging failed: {e}")
            if skipped:
                mlflow.set_tag("skipped_classes", ", ".join(skipped)[:5000])
            for part in ("train", "val", "test"):
                mlflow.log_artifact(os.path.join(out_dir, f"{part}_list.txt"), artifact_path="split")
            here = os.path.dirname(os.path.abspath(__file__))
            for code in ("train_VideoMAE.py", "split_train_test.py"):
                if os.path.exists(os.path.join(here, code)):
                    mlflow.log_artifact(os.path.join(here, code), artifact_path="code")
        except Exception as e:
            print(f"[warn] MLflow disabled ({e})")
            if mlflow:
                mlflow.end_run(status="FAILED")
            mlflow = None

    best_acc, bad_epochs, best_epoch, status = -1.0, 0, 0, "FINISHED"
    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(model, train_loader, device, criterion, amp_dtype, optimizer, scheduler,
                           scaler, args.grad_accum, desc=f"Train {epoch}/{args.epochs}")
            va = run_epoch(model, val_loader, device, val_criterion, amp_dtype, desc=f"Val   {epoch}/{args.epochs}")

            improved = va["accuracy"] > best_acc
            if improved:
                best_acc, bad_epochs, best_epoch = va["accuracy"], 0, epoch
                model.save_pretrained(os.path.join(out_dir, "best"))
                processor.save_pretrained(os.path.join(out_dir, "best"))
                torch.save(model.state_dict(), os.path.join(out_dir, "best_state_dict.pt"))
            else:
                bad_epochs += 1

            lines = [
                f"Epoch {epoch}/{args.epochs}  ({time.time() - t0:.0f}s)  lr={optimizer.param_groups[0]['lr']:.2e}",
                "Train " + "  ".join(f"{k}={v:.4f}" for k, v in tr.items()),
                "Val   " + "  ".join(f"{k}={v:.4f}" for k, v in va.items()),
                f"*** best val acc {best_acc:.4f} - saved to {out_dir}/best" if improved else "no improvement",
                "-" * 60,
            ]
            print("\n".join(lines))
            with open(log_path, "a") as f:
                f.write("\n".join(lines) + "\n")
            if mlflow:
                mlflow.log_metrics({**{f"train_{k}": v for k, v in tr.items()},
                                    **{f"val_{k}": v for k, v in va.items()},
                                    "lr": optimizer.param_groups[0]["lr"], "best_val_acc": best_acc}, step=epoch)
                mlflow.log_artifact(log_path)

            if bad_epochs >= args.patience:
                print(f"Early stopping: no val accuracy gain for {args.patience} epochs.")
                break

        if test_loader is not None:
            evaluate_test(model, test_loader, test_samples, classes, out_dir, device, val_criterion,
                          amp_dtype, mlflow)
        if mlflow:
            mlflow.log_metrics({"best_val_acc": best_acc, "best_epoch": best_epoch})
            mlflow.log_artifacts(os.path.join(out_dir, "best"), artifact_path="best_model")
            if args.mlflow_log_state_dict:
                mlflow.log_artifact(os.path.join(out_dir, "best_state_dict.pt"), artifact_path="best_model")
            try:   # "Models" column
                model_id = mlflow_link_model(mlflow.active_run().info.run_id, f"VideoMAE-{len(classes)}cls",
                                             params={"classes": len(classes), "base": args.model})
                mlflow.log_metrics({"best_val_acc": best_acc}, model_id=model_id)
                mlflow.set_tag("model_id", model_id)
            except Exception as e:
                print(f"[warn] MLflow model record failed: {e}")
        print(f"\nDone. Best val accuracy {best_acc:.4f} (epoch {best_epoch}). Model: {os.path.join(out_dir, 'best')}")
    except KeyboardInterrupt:
        status = "KILLED"
        raise
    except BaseException:
        status = "FAILED"
        raise
    finally:
        if mlflow:
            try:   # whatever exists so far, also after a crash / Ctrl+C
                if os.path.exists(log_path):
                    mlflow.log_artifact(log_path)
                mlflow.set_tag("best_epoch", best_epoch)
            except Exception as e:
                print(f"[warn] MLflow final upload failed: {e}")
            mlflow.end_run(status=status)


if __name__ == "__main__":
    main()
