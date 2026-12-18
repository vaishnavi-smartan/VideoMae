#!/usr/bin/env python3
"""
VideoMAE training driven by YAML config files, for running many experiments.

Every setting lives in a config file (see configs/videomae/base.yaml, which lists all of
them with comments). An experiment file only lists what it changes:

    # configs/videomae/exp_lr1e-4.yaml
    _base_: base.yaml
    experiment: {run_name: lr1e-4, description: "higher learning rate"}
    optimizer: {lr: 1.0e-4}

Priority: built-in defaults < _base_ file < experiment file < --set on the command line.
Unknown keys are an error, so a typo never silently does nothing.

Usage (from /home/pc-008/Action/scripts, MLflow server running):
    python train_videomae_exp.py                                          # base.yaml
    python train_videomae_exp.py -c configs/videomae/exp_freeze8.yaml
    python train_videomae_exp.py -c configs/videomae/exp_a.yaml configs/videomae/exp_b.yaml   # one after another
    python train_videomae_exp.py --set optimizer.lr=1e-4 train.epochs=30 experiment.run_name=lr_test
    python train_videomae_exp.py -c configs/videomae/exp_freeze8.yaml --dry-run   # check config + data, no training
    python train_videomae_exp.py --print-config                           # show the resolved config

Data: train/val/test CSV files with lines "<class>/<video>.mp4 <label>" (paths relative to
the split folder, quoted if they contain spaces) and class_mapping.txt (CLASS_DICT = {...}).
Set a csv to null to scan the split folder instead (<root>/<class>/**/*.mp4).

MLflow (experiment from experiment.mlflow_experiment, default "VideoMAE") gets:
    params   every config value (dotted names, e.g. optimizer.lr) + derived values
    tags     config file, description, model, gpu, git commit, out_dir, run_id, your own tags
    metrics  per epoch: train_/val_ loss, accuracy, precision, recall, f1, lr, epoch_time_s,
             gpu_mem_gb; at the end: best_epoch, best_val_*, best_train_*, test_* (+ top5)
    files    config/ (resolved config.yaml, original yaml files, model/preprocessor config,
             data summary, pip freeze), split/ (video lists, leak report), code/, train_log.txt,
             test/ (report, predictions, per-class csv, confusion matrix csv + png),
             best_model/ (HF model dir, used by test_VideoMAE_run.py)
    Models / Dataset columns of the runs table are filled.
"""
import argparse
import ast
import copy
import csv
import json
import math
import os
import platform
import random
import shlex
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from decord import VideoReader, cpu
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor, get_scheduler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from split_train_test import clip_key  # noqa: E402

import warnings  # noqa: E402
warnings.filterwarnings("ignore", message="The number of unique classes is greater than 50%")  # tiny smoke runs

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
DEFAULT_CONFIG = os.path.join(HERE, "configs", "videomae", "base.yaml")

# Built-in defaults: the full list of settings. base.yaml repeats them with explanations.
DEFAULTS = {
    "experiment": {
        "mlflow_experiment": "VideoMAE",
        "run_name": None,            # None = <config name>-<N>cls-<time>
        "description": "",           # shown as the run description in MLflow
        "tags": {},                  # extra MLflow tags, e.g. {stage: baseline}
    },
    "data": {
        "root": "/home/pc-008/videomae",
        "train_dir": "Train", "val_dir": "Val", "test_dir": "Test",    # relative to root
        "train_csv": "train.csv", "val_csv": "val.csv", "test_csv": "test.csv",  # null = scan folder
        "class_mapping": "class_mapping.txt",                          # null = sorted train folders
        "limit_per_class": 0,        # debug: only N videos per class per split (0 = all)
        "leak_check": "warn",        # warn | error | off  (same file / same clip in two splits)
    },
    "model": {
        "arch": "videomae",          # videomae | mvit_v1_b | mvit_v2_s (torchvision, Kinetics-400)
        "checkpoint": "MCG-NJU/videomae-base-finetuned-kinetics",   # videomae only
        "num_frames": 16,            # frames per clip (pretrained: 16; MViT needs exactly 16)
        "image_size": 224,           # pretrained: 224 (MViT needs exactly 224)
        "freeze_layers": 0,          # freeze patch embedding + first N blocks (VideoMAE 12, MViT 16)
        "head_dropout": 0.1,         # dropout before the classifier
        "hidden_dropout": 0.0,       # videomae only: dropout inside the transformer
        "attention_dropout": 0.0,    # videomae only
        "drop_path": None,           # mvit only: stochastic depth (None = model default 0.2)
    },
    "sampling": {
        "train": "segment",          # segment (1 random frame per equal part) | uniform | random_window
        "eval": "uniform",           # uniform (evenly spaced over the video) | center_window
        "frame_stride": 2,           # step between frames for *_window modes
    },
    "augment": {
        "random_resized_crop": {"p": 1.0, "scale": [0.6, 1.0], "ratio": [0.8, 1.25]},
        "hflip_p": 0.3,
        "rotation": {"p": 0.3, "degrees": 15},
        "color_jitter": {"p": 0.3, "brightness": 0.3, "contrast": 0.3, "saturation": 0.2, "hue": 0.0},
        "grayscale_p": 0.0,
    },
    "train": {
        "epochs": 25,
        "batch_size": 4,
        "grad_accum": 4,             # effective batch = batch_size * grad_accum
        "label_smoothing": 0.1,
        "class_weights": "none",     # none | balanced
        "grad_clip": 1.0,            # 0 = off
        "amp": True,                 # mixed precision (bf16 if supported, else fp16)
        "num_workers": 8,
        "seed": 42,
        "monitor": "val_accuracy",   # best checkpoint + early stopping: val_accuracy | val_f1 | val_loss
        "patience": 8,               # stop after N epochs without improvement (0 = never)
        "min_delta": 0.0,
    },
    "optimizer": {
        "name": "adamw",             # adamw | adam | sgd
        "lr": 5.0e-5,                # backbone learning rate
        "head_lr_mult": 10.0,        # classifier lr = lr * head_lr_mult
        "layer_decay": 1.0,          # <1: lower layers learn slower (e.g. 0.75); 1 = off
        "weight_decay": 0.05,
        "betas": [0.9, 0.999],
        "momentum": 0.9,             # sgd only
    },
    "scheduler": {
        "name": "cosine",            # cosine | linear | constant | constant_with_warmup | cosine_with_restarts | polynomial
        "warmup_ratio": 0.1,
    },
    "mlflow": {
        "enabled": True,
        "tracking_uri": "http://127.0.0.1:5000",
        "log_system_metrics": True,
        "log_model": True,           # upload best_model/ (~330 MB, needed by test_VideoMAE_run.py)
        "log_state_dict": False,     # also upload best_state_dict.pt
    },
    "output": {
        "root": os.path.join(HERE, "Models"),
        "save_last": False,          # also keep the last epoch's weights
    },
}


# =========================
# Config
# =========================
def deep_merge(base, over, path=""):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        key = f"{path}{k}"
        if k not in out:
            raise SystemExit(f"[config] unknown setting '{key}'. Valid: {sorted(out)}")
        if isinstance(out[k], dict) and k != "tags":
            if not isinstance(v, dict):
                raise SystemExit(f"[config] '{key}' must be a section (key: value pairs)")
            out[k] = deep_merge(out[k], v, key + ".")
        else:
            out[k] = v
    return out


def load_yaml_chain(path, seen=()):
    """Load a yaml file; a `_base_:` entry (relative to the file) is loaded first."""
    path = os.path.abspath(path)
    if path in seen:
        raise SystemExit(f"[config] _base_ loop at {path}")
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    files = [path]
    base = data.pop("_base_", None)
    if base:
        base_data, base_files = load_yaml_chain(os.path.join(os.path.dirname(path), base), seen + (path,))
        files = base_files + files
        merged = deep_merge(deep_merge(DEFAULTS, base_data), data)
        return {k: merged[k] for k in merged}, files
    return data, files


def resolve_config(config_path, sets):
    cfg, files = copy.deepcopy(DEFAULTS), []
    if config_path:
        data, files = load_yaml_chain(config_path)
        cfg = deep_merge(cfg, data)
    for s in sets or []:
        if "=" not in s:
            raise SystemExit(f"[config] --set needs key=value, got '{s}'")
        key, val = s.split("=", 1)
        node = {}
        cur = node
        parts = key.split(".")
        for p in parts[:-1]:
            cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = yaml.safe_load(val)
        cfg = deep_merge(cfg, node)
    validate(cfg)
    return cfg, files


def validate(cfg):
    def choice(key, val, options):
        if val not in options:
            raise SystemExit(f"[config] {key}={val!r}, must be one of {options}")
    choice("sampling.train", cfg["sampling"]["train"], ["segment", "uniform", "random_window"])
    choice("sampling.eval", cfg["sampling"]["eval"], ["uniform", "center_window"])
    choice("train.monitor", cfg["train"]["monitor"], ["val_accuracy", "val_f1", "val_loss"])
    choice("train.class_weights", cfg["train"]["class_weights"], ["none", "balanced"])
    choice("optimizer.name", cfg["optimizer"]["name"], ["adamw", "adam", "sgd"])
    choice("data.leak_check", cfg["data"]["leak_check"], ["warn", "error", "off"])
    m = cfg["model"]
    choice("model.arch", m["arch"], list(ARCHS))
    if m["arch"] == "videomae":
        if m["num_frames"] % 2:
            raise SystemExit("[config] model.num_frames must be even (VideoMAE tubelet size is 2)")
        if m["image_size"] % 16:
            raise SystemExit("[config] model.image_size must be a multiple of 16")
        if m["drop_path"] is not None:
            raise SystemExit("[config] model.drop_path is for MViT only; set it to null for videomae")
    else:
        if (m["num_frames"], m["image_size"]) != (16, 224):
            raise SystemExit(f"[config] {m['arch']} only accepts num_frames 16 and image_size 224")
        if m["hidden_dropout"] or m["attention_dropout"]:
            raise SystemExit(f"[config] hidden_dropout / attention_dropout are VideoMAE only; "
                             f"use model.drop_path for {m['arch']}")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "tags":
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


# =========================
# Data
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def data_path(cfg, key):
    v = cfg["data"][key]
    if v is None:
        return None
    return v if os.path.isabs(v) else os.path.join(cfg["data"]["root"], v)


def load_class_mapping(path):
    with open(path) as f:
        text = f.read()
    mapping = ast.literal_eval(text.split("=", 1)[1].strip() if "=" in text.split("{", 1)[0] else text)
    classes = [c for c, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    if [mapping[c] for c in classes] != list(range(len(classes))):
        raise SystemExit(f"{path}: labels must be 0..N-1 without gaps")
    return classes


def read_split(root, csv_path, classes):
    """[(abs video path, label)] from a csv, or by scanning <root>/<class>/**."""
    idx = {c: i for i, c in enumerate(classes)}
    out, problems = [], []
    if csv_path:
        with open(csv_path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                parts = shlex.split(line)
                rel, label = " ".join(parts[:-1]), int(parts[-1])
                path = os.path.join(root, rel)
                cls = rel.replace("\\", "/").split("/")[0]
                if cls in idx and idx[cls] != label:
                    problems.append(f"{csv_path}:{n} label {label} but folder '{cls}' is {idx[cls]}")
                if not 0 <= label < len(classes):
                    problems.append(f"{csv_path}:{n} label {label} not in class_mapping")
                if not os.path.isfile(path):
                    problems.append(f"{csv_path}:{n} file not found: {path}")
                out.append((path, label))
    else:
        for cls in classes:
            cdir = os.path.join(root, cls)
            for r, _, files in os.walk(cdir):
                out += [(os.path.join(r, f), idx[cls]) for f in sorted(files) if f.lower().endswith(VIDEO_EXTS)]
    if problems:
        raise SystemExit("[data] problems:\n  " + "\n  ".join(problems[:20]) +
                         (f"\n  ... {len(problems) - 20} more" if len(problems) > 20 else ""))
    return sorted(out)


def leak_report(splits):
    """Same file name or same recording (other _segNNN) in two splits."""
    names = {k: {os.path.splitext(os.path.basename(p))[0].lower() for p, _ in v} for k, v in splits.items()}
    clips = {k: Counter(clip_key(os.path.basename(p)).lower() for p, _ in v) for k, v in splits.items()}
    rows, lines = {}, []
    keys = [k for k in splits if splits[k]]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            same_file = names[a] & names[b]
            same_clip = set(clips[a]) & set(clips[b])
            rows[f"{a}_{b}"] = {"same_file": len(same_file), "same_clip": len(same_clip),
                                f"{b}_videos_affected": sum(clips[b][c] for c in same_clip)}
            lines.append(f"{a} vs {b}: same file {len(same_file)}, same recording {len(same_clip)} "
                         f"({rows[f'{a}_{b}'][f'{b}_videos_affected']} {b} videos)")
            lines += [f"    clip: {c}" for c in sorted(same_clip)[:200]]
    return rows, lines


class VideoClipDataset(Dataset):
    def __init__(self, samples, num_frames, transform, mode, stride):
        self.samples, self.num_frames, self.transform = samples, num_frames, transform
        self.mode, self.stride = mode, stride
        self.failed = Counter()

    def __len__(self):
        return len(self.samples)

    def _indices(self, total):
        n = self.num_frames
        if total <= n:
            return np.concatenate([np.arange(total), np.full(n - total, total - 1)]).astype(int)
        if self.mode == "segment":
            edges = np.linspace(0, total, n + 1)
            return np.array([random.randint(int(edges[i]), max(int(edges[i]), int(edges[i + 1]) - 1))
                             for i in range(n)])
        if self.mode in ("random_window", "center_window"):
            stride = max(1, min(self.stride, (total - 1) // (n - 1)))
            span = (n - 1) * stride + 1
            start = random.randint(0, total - span) if self.mode == "random_window" else (total - span) // 2
            return np.arange(start, start + span, stride)[:n]
        return np.linspace(0, total - 1, n).astype(int)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            vr = VideoReader(path, ctx=cpu(0))
            frames = vr.get_batch(self._indices(len(vr))).asnumpy()
            if frames.shape[-1] == 1:
                frames = np.repeat(frames, 3, axis=-1)
            video = tv_tensors.Video(torch.from_numpy(frames).permute(0, 3, 1, 2))   # (T,C,H,W)
            return self.transform(video).as_subclass(torch.Tensor), label
        except Exception as e:
            print(f"[warn] failed to load {path}: {e}")
            self.failed[path] += 1
            return self.__getitem__(random.randrange(len(self)))


def build_transforms(aug, size, mean, std):
    t = []
    rrc = aug["random_resized_crop"]
    if rrc["p"] > 0:
        crop = v2.RandomResizedCrop(size, scale=tuple(rrc["scale"]), ratio=tuple(rrc["ratio"]), antialias=True)
        t.append(crop if rrc["p"] >= 1 else v2.RandomChoice(
            [crop, v2.Compose([v2.Resize(size, antialias=True), v2.CenterCrop(size)])], p=[rrc["p"], 1 - rrc["p"]]))
    else:
        t += [v2.Resize(size, antialias=True), v2.CenterCrop(size)]
    if aug["hflip_p"] > 0:
        t.append(v2.RandomHorizontalFlip(p=aug["hflip_p"]))
    if aug["rotation"]["p"] > 0 and aug["rotation"]["degrees"] > 0:
        t.append(v2.RandomApply([v2.RandomRotation(aug["rotation"]["degrees"])], p=aug["rotation"]["p"]))
    cj = aug["color_jitter"]
    if cj["p"] > 0:
        t.append(v2.RandomApply([v2.ColorJitter(cj["brightness"], cj["contrast"], cj["saturation"], cj["hue"])],
                                p=cj["p"]))
    if aug["grayscale_p"] > 0:
        t.append(v2.RandomGrayscale(p=aug["grayscale_p"]))
    t += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    val = v2.Compose([v2.Resize(size, antialias=True), v2.CenterCrop(size),
                      v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])
    return v2.Compose(t), val


# =========================
# Models: one small adapter per architecture, everything else is shared
# =========================
class VideoMAEAdapter:
    """HuggingFace VideoMAE. Input (B,T,C,H,W). Saved as a HF model dir (from_pretrained)."""
    kind = "VideoMAE"

    def __init__(self, mc, classes):
        self.processor = VideoMAEImageProcessor.from_pretrained(mc["checkpoint"])
        size = mc["image_size"]
        self.processor.size = {"shortest_edge": size}
        self.processor.crop_size = {"height": size, "width": size}
        self.mean, self.std = self.processor.image_mean, self.processor.image_std
        id2label = {i: c for i, c in enumerate(classes)}
        net = VideoMAEForVideoClassification.from_pretrained(
            mc["checkpoint"], num_labels=len(classes), id2label=id2label,
            label2id={c: i for i, c in id2label.items()}, ignore_mismatched_sizes=True,
            num_frames=mc["num_frames"], image_size=size,
            hidden_dropout_prob=mc["hidden_dropout"], attention_probs_dropout_prob=mc["attention_dropout"])
        if mc["head_dropout"] > 0:   # hook keeps the HF weight names, so the saved model loads normally
            p = mc["head_dropout"]
            net.classifier.register_forward_pre_hook(lambda m, inp: (F.dropout(inp[0], p, m.training),))
        self.net = net
        self.n_layers = net.config.num_hidden_layers
        self.stem = list(net.videomae.embeddings.parameters())
        self.blocks = list(net.videomae.encoder.layer)
        self.source = mc["checkpoint"]

    @staticmethod
    def forward(net, x):
        return net(pixel_values=x).logits

    @staticmethod
    def layer_id(name):
        if name.startswith("videomae.embeddings"):
            return 0
        if name.startswith("videomae.encoder.layer."):
            return int(name.split(".")[3]) + 1
        return None                                   # classifier, fc_norm, final layernorm = head

    def save(self, out):
        self.net.save_pretrained(out)
        self.processor.save_pretrained(out)

    def save_config(self, cfg_dir):
        self.net.config.to_json_file(os.path.join(cfg_dir, "model_config.json"))
        self.processor.save_pretrained(cfg_dir)


class MViTAdapter:
    """torchvision MViT (v1-B / v2-S, Kinetics-400). Input (B,C,T,H,W). Saved as state dict + info json."""
    kind = "MViT"

    def __init__(self, mc, classes):
        from torchvision.models import video as tvv
        fn, weights = {"mvit_v1_b": (tvv.mvit_v1_b, tvv.MViT_V1_B_Weights.DEFAULT),
                       "mvit_v2_s": (tvv.mvit_v2_s, tvv.MViT_V2_S_Weights.DEFAULT)}[mc["arch"]]
        kw = {} if mc["drop_path"] is None else {"stochastic_depth_prob": mc["drop_path"]}
        net = fn(weights=weights, **kw)
        in_f = net.head[-1].in_features
        net.head = nn.Sequential(nn.Dropout(mc["head_dropout"]), nn.Linear(in_f, len(classes)))
        t = weights.transforms()
        self.mean, self.std = list(t.mean), list(t.std)
        self.net, self.classes, self.mc = net, classes, mc
        self.n_layers = len(net.blocks)
        self.stem = list(net.conv_proj.parameters()) + list(net.pos_encoding.parameters())
        self.blocks = list(net.blocks)
        self.source = f"torchvision {mc['arch']} {weights}"
        self.info = {"arch": mc["arch"], "pretrained": str(weights), "num_classes": len(classes),
                     "id2label": {i: c for i, c in enumerate(classes)}, "num_frames": mc["num_frames"],
                     "image_size": mc["image_size"], "mean": self.mean, "std": self.std,
                     "head_dropout": mc["head_dropout"], "drop_path": mc["drop_path"],
                     "input_layout": "(B, C, T, H, W), RGB float, resize short side + center crop",
                     "load": "net = torchvision.models.video.<arch>(); net.head = Sequential(Dropout, "
                             "Linear(768, num_classes)); net.load_state_dict(torch.load('model_state_dict.pt'))"}

    @staticmethod
    def forward(net, x):
        return net(x.permute(0, 2, 1, 3, 4))           # (B,T,C,H,W) -> (B,C,T,H,W)

    @staticmethod
    def layer_id(name):
        if name.startswith(("conv_proj", "pos_encoding")):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return None                                   # norm, head = head

    def save(self, out):
        os.makedirs(out, exist_ok=True)
        torch.save(self.net.state_dict(), os.path.join(out, "model_state_dict.pt"))
        with open(os.path.join(out, "model_info.json"), "w") as f:
            json.dump(self.info, f, indent=2)
        with open(os.path.join(out, "class_map.json"), "w") as f:
            json.dump(self.info["id2label"], f, indent=2)

    def save_config(self, cfg_dir):
        with open(os.path.join(cfg_dir, "model_config.json"), "w") as f:
            json.dump({**self.info, "architecture": str(self.net)}, f, indent=2)


ARCHS = {"videomae": VideoMAEAdapter, "mvit_v1_b": MViTAdapter, "mvit_v2_s": MViTAdapter}


def build_adapter(mc, classes):
    ad = ARCHS[mc["arch"]](mc, classes)
    if mc["freeze_layers"] > 0:
        for prm in ad.stem:
            prm.requires_grad = False
        for block in ad.blocks[:mc["freeze_layers"]]:
            for prm in block.parameters():
                prm.requires_grad = False
    return ad


def build_optimizer(adapter, ocfg):
    n_layers = adapter.n_layers
    groups = {}
    for name, prm in adapter.net.named_parameters():
        if not prm.requires_grad:
            continue
        layer_id = adapter.layer_id(name)
        if layer_id is None:
            lr, kind = ocfg["lr"] * ocfg["head_lr_mult"], "head"
        else:
            lr, kind = ocfg["lr"] * ocfg["layer_decay"] ** (n_layers + 1 - layer_id), f"layer{layer_id}"
        wd = 0.0 if prm.ndim == 1 or name.endswith(".bias") else ocfg["weight_decay"]
        g = groups.setdefault((kind, wd), {"params": [], "lr": lr, "weight_decay": wd, "name": f"{kind}_wd{wd}"})
        g["params"].append(prm)
    params = list(groups.values())
    if ocfg["name"] == "adamw":
        return torch.optim.AdamW(params, betas=tuple(ocfg["betas"]))
    if ocfg["name"] == "adam":
        return torch.optim.Adam(params, betas=tuple(ocfg["betas"]))
    return torch.optim.SGD(params, momentum=ocfg["momentum"], nesterov=True)


# =========================
# Train / eval
# =========================
def run_epoch(model, fwd, loader, device, criterion, amp_dtype, optimizer=None, scheduler=None, scaler=None,
              grad_accum=1, grad_clip=0.0, desc=""):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, labels, probs = 0.0, [], [], []
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False)):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), \
                torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            logits = fwd(model, x)
            loss = criterion(logits.float(), y)
        if train:
            scaler.scale(loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        else:
            probs.append(logits.float().softmax(1).cpu())
        total_loss += loss.item()
        preds += logits.argmax(1).tolist()
        labels += y.tolist()
    m = {"loss": total_loss / max(1, len(loader)),
         "accuracy": accuracy_score(labels, preds),
         "precision": precision_score(labels, preds, average="macro", zero_division=0),
         "recall": recall_score(labels, preds, average="macro", zero_division=0),
         "f1": f1_score(labels, preds, average="macro", zero_division=0)}
    return m, preds, labels, (torch.cat(probs) if probs else None)


def evaluate_test(model, fwd, loader, samples, classes, out_dir, device, amp_dtype, test_root):
    m, preds, labels, probs = run_epoch(model, fwd, loader, device, nn.CrossEntropyLoss(), amp_dtype, desc="Test")
    k = min(5, len(classes))
    topk = probs.topk(k, dim=1).indices
    lab = torch.tensor(labels)
    m["top5_accuracy"] = (topk == lab[:, None]).any(1).float().mean().item()
    m["mean_confidence"] = probs.max(1).values.mean().item()
    tdir = os.path.join(out_dir, "test")
    os.makedirs(tdir, exist_ok=True)
    present = sorted(set(labels))
    with open(os.path.join(tdir, "per_class_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "videos", "correct", "accuracy", "precision", "recall", "f1"])
        p_, r_, f_ = (precision_score(labels, preds, labels=present, average=None, zero_division=0),
                      recall_score(labels, preds, labels=present, average=None, zero_division=0),
                      f1_score(labels, preds, labels=present, average=None, zero_division=0))
        for j, i in enumerate(present):
            tot = sum(1 for l in labels if l == i)
            ok = sum(1 for l, p in zip(labels, preds) if l == i == p)
            w.writerow([classes[i], tot, ok, f"{ok / tot:.4f}", f"{p_[j]:.4f}", f"{r_[j]:.4f}", f"{f_[j]:.4f}"])
    with open(os.path.join(tdir, "test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "true_class", "pred_class", "confidence", "correct"])
        for (path, _), l, p, pr in zip(samples, labels, preds, probs):
            w.writerow([os.path.relpath(path, test_root), classes[l], classes[p], f"{pr.max():.4f}", int(l == p)])
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    with open(os.path.join(tdir, "confusion_matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *classes])
        for i, row in enumerate(cm):
            w.writerow([classes[i], *row])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(classes)
        fig, ax = plt.subplots(figsize=(max(8, n * 0.28), max(7, n * 0.26)))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n), classes, rotation=90, fontsize=6)
        ax.set_yticks(range(n), classes, fontsize=6)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Test confusion matrix (row-normalised), acc {m['accuracy']:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(tdir, "confusion_matrix.png"), dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] confusion matrix plot failed: {e}")
    lines = ["TEST (best checkpoint)  " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()),
             f"videos {len(labels)}, classes with test videos {len(present)}/{len(classes)}",
             "classes without test videos: " + (", ".join(c for i, c in enumerate(classes) if i not in present) or "none"),
             "", f"{'class':<55} {'correct':>7} {'total':>6} {'acc':>6}"]
    for i in present:
        tot = sum(1 for l in labels if l == i)
        ok = sum(1 for l, p in zip(labels, preds) if l == i == p)
        lines.append(f"{classes[i]:<55} {ok:>7} {tot:>6} {ok / tot:>6.3f}")
    with open(os.path.join(tdir, "test_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:3]))
    return m


def mlflow_setup(cfg, run_name):
    import mlflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    name = cfg["experiment"]["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=f"mlflow-artifacts:/{name}")
    mlflow.set_experiment(name)
    mlflow.start_run(run_name=run_name, log_system_metrics=cfg["mlflow"]["log_system_metrics"],
                     description=cfg["experiment"]["description"] or None)
    return mlflow


def link_model(mlflow, run_name, kind, params):
    """Model record for the runs table "Models" column; the weights stay in best_model/."""
    from mlflow.entities import LoggedModelOutput
    from mlflow.tracking import MlflowClient
    run = mlflow.active_run()
    model = mlflow.create_external_model(
        name=run_name, source_run_id=run.info.run_id, experiment_id=run.info.experiment_id, model_type=kind,
        params={k: str(v) for k, v in params.items()},
        tags={"weights": f"runs:/{run.info.run_id}/best_model", "source_run_id": run.info.run_id})
    MlflowClient().log_outputs(run.info.run_id, [LoggedModelOutput(model.model_id, 0)])
    return model.model_id


def env_info():
    import transformers
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True,
                             timeout=10).stdout.strip()
    except Exception:
        git = ""
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": str(torch.version.cuda),
            "transformers": transformers.__version__, "git_commit": git, "command": " ".join(sys.argv),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


# =========================
# One experiment
# =========================
def run_experiment(cfg, config_files, dry_run=False):
    d, t, mc = cfg["data"], cfg["train"], cfg["model"]
    set_seed(t["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- data ----
    roots = {s: data_path(cfg, f"{s}_dir") for s in ("train", "val", "test")}
    csvs = {s: data_path(cfg, f"{s}_csv") for s in ("train", "val", "test")}
    cmap = data_path(cfg, "class_mapping")
    classes = load_class_mapping(cmap) if cmap else sorted(
        c for c in os.listdir(roots["train"]) if os.path.isdir(os.path.join(roots["train"], c)))
    splits = {}
    for s in ("train", "val", "test"):
        if roots[s] and os.path.isdir(roots[s]):
            splits[s] = read_split(roots[s], csvs[s], classes)
        elif s == "test":
            print(f"[data] no test folder ({roots[s]}) - test step skipped")
            splits[s] = []
        else:
            raise SystemExit(f"[data] {s} folder not found: {roots[s]}")
    if d["limit_per_class"]:
        for s, v in splits.items():
            seen = Counter()
            splits[s] = [x for x in v if (seen.update([x[1]]) or seen[x[1]] <= d["limit_per_class"])]
    leaks, leak_lines = leak_report(splits) if d["leak_check"] != "off" else ({}, [])
    leaked = sum(v["same_file"] + v["same_clip"] for v in leaks.values())
    for s, v in splits.items():
        c = Counter(l for _, l in v)
        print(f"[data] {s:5s} {len(v):5d} videos, {len(c)}/{len(classes)} classes"
              + (f", per class {min(c.values())}-{max(c.values())}" if c else ""))
    for line in leak_lines:
        if not line.startswith("    "):
            print(f"[leak] {line}")
    if leaked and d["leak_check"] == "error":
        raise SystemExit("[leak] overlap between splits (set data.leak_check: warn to train anyway)")
    if leaked:
        print("[leak] WARNING: overlapping splits make val/test scores look better than they are")
    missing_test = [c for i, c in enumerate(classes) if splits["test"] and i not in {l for _, l in splits["test"]}]
    if missing_test:
        print(f"[data] {len(missing_test)} classes have no test videos: {', '.join(missing_test)}")

    stem = os.path.splitext(os.path.basename(config_files[-1]))[0] if config_files else "defaults"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    arch = mc["arch"]
    run_name = cfg["experiment"]["run_name"] or f"{arch}-{stem}-{len(classes)}cls-{stamp}"
    out_dir = os.path.join(cfg["output"]["root"], run_name if not cfg["experiment"]["run_name"]
                           else f"{arch}-{run_name}-{stamp}")
    if dry_run:
        print(f"[dry-run] run name: {run_name}\n[dry-run] output: {out_dir}\n[dry-run] config OK, nothing trained.")
        return None

    # ---- model ----
    adapter = build_adapter(mc, classes)
    size = mc["image_size"]
    train_tf, val_tf = build_transforms(cfg["augment"], size, adapter.mean, adapter.std)
    model, fwd = adapter.net.to(device), adapter.forward
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    s = cfg["sampling"]
    nf = mc["num_frames"]
    train_ds = VideoClipDataset(splits["train"], nf, train_tf, s["train"], s["frame_stride"])
    val_ds = VideoClipDataset(splits["val"], nf, val_tf, s["eval"], s["frame_stride"])
    pin, nw = device.type == "cuda", t["num_workers"]
    g = torch.Generator()
    g.manual_seed(t["seed"])
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, generator=g,
                              num_workers=nw, pin_memory=pin, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False, num_workers=nw,
                            pin_memory=pin, persistent_workers=nw > 0)
    test_loader = DataLoader(VideoClipDataset(splits["test"], nf, val_tf, s["eval"], s["frame_stride"]),
                             batch_size=t["batch_size"], shuffle=False, num_workers=nw,
                             pin_memory=pin) if splits["test"] else None

    optimizer = build_optimizer(adapter, cfg["optimizer"])
    steps_per_epoch = math.ceil(len(train_loader) / t["grad_accum"])
    total_steps = steps_per_epoch * t["epochs"]
    warmup = int(cfg["scheduler"]["warmup_ratio"] * total_steps)
    scheduler = get_scheduler(cfg["scheduler"]["name"], optimizer, num_warmup_steps=warmup,
                              num_training_steps=total_steps)
    amp_dtype = None
    if device.type == "cuda" and t["amp"]:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    weight = None
    if t["class_weights"] == "balanced":
        cnt = Counter(l for _, l in splits["train"])
        weight = torch.tensor([len(splits["train"]) / (len(classes) * max(cnt[i], 1)) for i in range(len(classes))],
                              dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=t["label_smoothing"])
    val_criterion = nn.CrossEntropyLoss()

    derived = {"num_classes": len(classes), "trainable_params": n_trainable,
               "effective_batch": t["batch_size"] * t["grad_accum"], "steps_per_epoch": steps_per_epoch,
               "total_steps": total_steps, "warmup_steps": warmup, "amp_dtype": str(amp_dtype),
               "device": str(device), "train_videos": len(splits["train"]), "val_videos": len(splits["val"]),
               "test_videos": len(splits["test"]), "leaked_clips": leaked,
               "classes_without_test": len(missing_test)}

    # ---- write run description ----
    cfg_dir, split_dir = os.path.join(out_dir, "config"), os.path.join(out_dir, "split")
    os.makedirs(cfg_dir, exist_ok=True)
    os.makedirs(split_dir, exist_ok=True)
    env = env_info()
    with open(os.path.join(cfg_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(os.path.join(cfg_dir, "run_info.json"), "w") as f:
        json.dump({"derived": derived, "environment": env, "config_files": config_files,
                   "train_transforms": str(train_tf), "eval_transforms": str(val_tf)}, f, indent=2)
    for i, p in enumerate(config_files):
        import shutil
        shutil.copy2(p, os.path.join(cfg_dir, f"source_{i}_{os.path.basename(p)}"))
    adapter.save_config(cfg_dir)
    with open(os.path.join(out_dir, "class_map.json"), "w") as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, indent=2)
    with open(os.path.join(cfg_dir, "data_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "train", "val", "test"])
        for i, c in enumerate(classes):
            w.writerow([c, *(sum(1 for _, l in splits[s_] if l == i) for s_ in ("train", "val", "test"))])
    for s_, v in splits.items():                 # same format test_VideoMAE_run.py reads
        with open(os.path.join(split_dir, f"{s_}_list.txt"), "w") as f:
            f.writelines(f"{classes[l]}\t{p}\n" for p, l in v)
    with open(os.path.join(split_dir, "leak_report.txt"), "w") as f:
        f.write("\n".join(leak_lines or ["leak check off"]) + "\n")
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                timeout=60).stdout
        with open(os.path.join(cfg_dir, "requirements_freeze.txt"), "w") as f:
            f.write(freeze)
    except Exception:
        pass
    log_path = os.path.join(out_dir, "train_log.txt")
    print(f"[run] {run_name}\n[run] output: {out_dir}\n[run] trainable params {n_trainable:,}, "
          f"{steps_per_epoch} steps/epoch, amp {amp_dtype}")

    # ---- MLflow ----
    mlflow = None
    if cfg["mlflow"]["enabled"]:
        try:
            mlflow = mlflow_setup(cfg, run_name)
            from train_VideoMAE import mlflow_log_dataset
            run_id = mlflow.active_run().info.run_id
            mlflow.set_tags({**{k: str(v) for k, v in cfg["experiment"]["tags"].items()},
                             "config_file": config_files[-1] if config_files else "defaults",
                             "model": adapter.source, "arch": arch, "dataset": d["root"], "gpu": env["gpu"],
                             "git_commit": env["git_commit"], "torch": env["torch"],
                             "transformers": env["transformers"], "out_dir": out_dir,
                             "command": env["command"], "run_id": run_id,
                             "leak_check": "clean" if not leaked else f"{leaked} overlaps"})
            params = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in flatten(cfg).items()
                      if not k.startswith("experiment.")}
            mlflow.log_params({**params, **{f"derived.{k}": v for k, v in derived.items()}})
            mlflow.log_artifacts(cfg_dir, artifact_path="config")
            mlflow.log_artifact(os.path.join(out_dir, "class_map.json"), artifact_path="config")
            mlflow.log_artifacts(split_dir, artifact_path="split")
            for code in ("train_videomae_exp.py", "train_mvit_exp.py", "split_train_test.py"):
                if not os.path.exists(os.path.join(HERE, code)):
                    continue
                mlflow.log_artifact(os.path.join(HERE, code), artifact_path="code")
            try:
                mlflow_log_dataset(None, classes, d["root"], "training", splits)
            except Exception as e:
                print(f"[warn] MLflow dataset logging failed: {e}")
        except Exception as e:
            print(f"[warn] MLflow disabled ({e})")
            if mlflow and mlflow.active_run():
                mlflow.end_run(status="FAILED")
            mlflow = None

    # ---- train ----
    mon = t["monitor"]
    lower_better = mon == "val_loss"
    best, best_epoch, bad, status, history = (math.inf if lower_better else -math.inf), 0, 0, "FINISHED", {}
    try:
        for epoch in range(1, t["epochs"] + 1):
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            tr, *_ = run_epoch(model, fwd, train_loader, device, criterion, amp_dtype, optimizer, scheduler, scaler,
                               t["grad_accum"], t["grad_clip"], desc=f"Train {epoch}/{t['epochs']}")
            va, *_ = run_epoch(model, fwd, val_loader, device, val_criterion, amp_dtype, desc=f"Val   {epoch}/{t['epochs']}")
            score = va[mon.split("_", 1)[1]]
            improved = (score < best - t["min_delta"]) if lower_better else (score > best + t["min_delta"])
            if improved:
                best, best_epoch, bad = score, epoch, 0
                adapter.save(os.path.join(out_dir, "best"))
                torch.save(model.state_dict(), os.path.join(out_dir, "best_state_dict.pt"))
                history["best"] = {"train": tr, "val": va}
            else:
                bad += 1
            ep_time = time.time() - t0
            gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            lines = [f"Epoch {epoch}/{t['epochs']}  {ep_time:.0f}s  lr={optimizer.param_groups[-1]['lr']:.2e}  "
                     f"gpu {gpu_gb:.1f} GB",
                     "Train " + "  ".join(f"{k}={v:.4f}" for k, v in tr.items()),
                     "Val   " + "  ".join(f"{k}={v:.4f}" for k, v in va.items()),
                     f"*** best {mon} {best:.4f} (saved)" if improved else f"no improvement ({bad}/{t['patience']})",
                     "-" * 70]
            print("\n".join(lines))
            with open(log_path, "a") as f:
                f.write("\n".join(lines) + "\n")
            if mlflow:
                lrs = {f"lr_{g_['name'].split('_wd')[0]}": g_["lr"] for g_ in optimizer.param_groups}
                mlflow.log_metrics({**{f"train_{k}": v for k, v in tr.items()},
                                    **{f"val_{k}": v for k, v in va.items()},
                                    "lr": optimizer.param_groups[0]["lr"], **{k: v for k, v in lrs.items()
                                                                               if k in ("lr_head", "lr_layer12")},
                                    "epoch_time_s": ep_time, "gpu_mem_gb": gpu_gb, f"best_{mon}": best},
                                   step=epoch)
                mlflow.log_artifact(log_path)
            if t["patience"] and bad >= t["patience"]:
                print(f"Early stopping: {mon} did not improve for {t['patience']} epochs.")
                break
        if cfg["output"]["save_last"]:
            adapter.save(os.path.join(out_dir, "last"))

        final = {"best_epoch": best_epoch, "epochs_run": epoch}
        if "best" in history:
            final.update({f"best_val_{k}": v for k, v in history["best"]["val"].items()})
            final.update({f"best_train_{k}": v for k, v in history["best"]["train"].items()})
        if test_loader is not None and best_epoch:
            model.load_state_dict(torch.load(os.path.join(out_dir, "best_state_dict.pt"), map_location=device))
            te = evaluate_test(model, fwd, test_loader, splits["test"], classes, out_dir, device, amp_dtype, roots["test"])
            final.update({f"test_{k}": v for k, v in te.items()})
        with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
            json.dump(final, f, indent=2)
        if mlflow:
            mlflow.log_metrics({k: float(v) for k, v in final.items()})
            mlflow.log_metric("best_val_acc", final.get("best_val_accuracy", 0.0))   # name used by older runs
            mlflow.log_artifact(os.path.join(out_dir, "final_metrics.json"))
            if os.path.isdir(os.path.join(out_dir, "test")):
                mlflow.log_artifacts(os.path.join(out_dir, "test"), artifact_path="test")
            if cfg["mlflow"]["log_model"] and best_epoch:
                mlflow.log_artifacts(os.path.join(out_dir, "best"), artifact_path="best_model")
                if cfg["mlflow"]["log_state_dict"]:
                    mlflow.log_artifact(os.path.join(out_dir, "best_state_dict.pt"), artifact_path="best_model")
                try:
                    model_id = link_model(mlflow, run_name, adapter.kind,
                                          {"classes": len(classes), "arch": arch, "base": adapter.source,
                                           "num_frames": nf, "image_size": size})
                    mlflow.log_metrics({k: float(v) for k, v in final.items()
                                        if k.startswith(("best_val_", "test_"))}, model_id=model_id)
                    mlflow.set_tag("model_id", model_id)
                except Exception as e:
                    print(f"[warn] MLflow model record failed: {e}")
        print(f"\nDone: {run_name}. Best {mon} {best:.4f} at epoch {best_epoch}. Output: {out_dir}")
        if mlflow:
            print(f"MLflow run id: {mlflow.active_run().info.run_id}")
        return final
    except KeyboardInterrupt:
        status = "KILLED"
        raise
    except BaseException:
        status = "FAILED"
        raise
    finally:
        if mlflow:
            try:
                if os.path.exists(log_path):
                    mlflow.log_artifact(log_path)
                mlflow.set_tag("best_epoch", best_epoch)
            except Exception as e:
                print(f"[warn] MLflow final upload failed: {e}")
            mlflow.end_run(status=status)
        del model, optimizer, adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", nargs="+", default=None,
                    help=f"one or more yaml files, run one after another (default {DEFAULT_CONFIG})")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override settings, e.g. optimizer.lr=1e-4 train.epochs=30")
    ap.add_argument("--dry-run", action="store_true", help="check config and data, do not train")
    ap.add_argument("--print-config", action="store_true", help="print the resolved config and exit")
    args = ap.parse_args()

    configs = args.config or ([DEFAULT_CONFIG] if os.path.exists(DEFAULT_CONFIG) else [None])
    results = []
    for path in configs:
        cfg, files = resolve_config(path, args.set)
        print("=" * 70 + f"\nConfig: {path or 'built-in defaults'}" + (f"  --set {' '.join(args.set)}" if args.set else ""))
        if args.print_config:
            print(yaml.safe_dump(cfg, sort_keys=False))
            continue
        try:
            results.append((path, run_experiment(cfg, files, args.dry_run)))
        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as e:
            if len(configs) == 1:
                raise
            import traceback
            traceback.print_exc()
            print(f"[error] {path} failed ({e}); continuing with the next config")
            results.append((path, None))
    if len(configs) > 1 and not args.print_config:
        print("\nSummary")
        for p, r in results:
            print(f"  {os.path.basename(p or 'defaults'):40s} " + (
                "FAILED" if r is None and not args.dry_run else
                "ok" if r is None else f"best_val_acc {r.get('best_val_accuracy', 0):.4f}  "
                f"test_acc {r.get('test_accuracy', float('nan')):.4f}"))


if __name__ == "__main__":
    main()
