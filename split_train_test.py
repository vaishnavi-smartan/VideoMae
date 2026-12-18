#!/usr/bin/env python3
"""
Split a class-folder dataset into train / test (and optionally val), in the
flat layout train_MViT.py / test_MViT.py read:

  input : <src>/<class_folder>/<person_subfolder>/<video>.mp4
          (videos directly inside <class_folder> are used too)
  output: <dst>/train/<class_folder>/<video>.mp4
          <dst>/test/<class_folder>/<video>.mp4
          <dst>/val/<class_folder>/<video>.mp4      (only with --val > 0)
          <dst>/split_report.xlsx                   per-class counts + file list

Every class is split separately (stratified), so each class keeps the same
train/test ratio.

Leakage protection (--group):
  clip   (default) all segments cut from the same clip stay together, e.g.
         ..._clip10_10157_10381_seg001.mp4 and ..._seg002.mp4, or
         ..._Person01_part_00.mp4 / _part_01.mp4. Near-identical segments can
         therefore never end up in both train and test.
  person every person subfolder goes entirely to one side, so the test set
         has people the model never saw (harder, more honest test). A class
         needs at least 2 persons; with few persons the ratio is approximate.
  none   plain random split of individual videos.

The source folder is never modified. Videos are copied (or hard-linked with
--link, which uses no extra disk space; this works only on the same disk).
The destination folder must not exist yet, so an old split is never mixed
with a new one.

Usage:
  python split_train_test.py --dry-run
  python split_train_test.py                                   # 80/20, clip groups
  python split_train_test.py --src ~/DataSet_50plus/All_50plus --dst ~/DataSet_50plus_split \
      --test 0.2 --val 0.1 --group person --seed 42 --link
"""
import argparse
import os
import random
import re
import shutil
from collections import OrderedDict, defaultdict

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
# trailing segment markers produced when clips were cut into pieces
SEG_RE = re.compile(r"(_seg\d+|_part_\d+|_Person\d+_part_\d+)$", re.IGNORECASE)


def clip_key(fname):
    stem = os.path.splitext(fname)[0]
    prev = None
    while prev != stem:            # strip e.g. "_Person01_part_00" or "_seg002"
        prev, stem = stem, SEG_RE.sub("", stem)
    return stem


def collect(src):
    """{class: [(path, person)]}"""
    data = OrderedDict()
    for cls in sorted(os.listdir(src)):
        cdir = os.path.join(src, cls)
        if not os.path.isdir(cdir) or cls.startswith("."):
            continue
        vids = []
        for root, _, files in os.walk(cdir):
            rel = os.path.relpath(root, cdir)
            person = "(class folder)" if rel == "." else rel.split(os.sep)[0]
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                    vids.append((os.path.join(root, f), person))
        data[cls] = vids
    return data


def split_class(vids, group, test_r, val_r, rng):
    """Return {'train': [...], 'test': [...], 'val': [...]} of (path, person)."""
    groups = defaultdict(list)
    for path, person in vids:
        if group == "person":
            key = person
        elif group == "clip":
            key = (person, clip_key(os.path.basename(path)))
        else:
            key = path
        groups[key].append((path, person))
    keys = sorted(groups, key=str)
    rng.shuffle(keys)

    n = len(vids)
    want = {"test": round(n * test_r), "val": round(n * val_r)}
    out = {"train": [], "test": [], "val": []}
    # Fill test then val group by group until each reaches its target size;
    # everything left goes to train. Always keep at least one group in train.
    for k in keys:
        items = groups[k]
        placed = False
        for part in ("test", "val"):
            # take the group if that lands closer to the target than skipping it
            # (the first group always goes, so every split gets something)
            if want[part] and (not out[part] or
                               len(out[part]) + len(items) / 2 <= want[part]):
                out[part].extend(items)
                placed = True
                break
        if not placed:
            out["train"].extend(items)
    if not out["train"]:            # tiny class: move one group back to train
        for part in ("val", "test"):
            if out[part]:
                k = next(kk for kk in keys if groups[kk][0] in out[part])
                for it in groups[k]:
                    out[part].remove(it)
                out["train"].extend(groups[k])
                break
    return out


def place(src_path, dst_dir, person, link, used):
    """Copy/link into dst_dir; on a filename clash prefix the person name."""
    name = os.path.basename(src_path)
    if name in used:
        name = f"{person}__{name}"
    used.add(name)
    dst = os.path.join(dst_dir, name)
    if link:
        try:
            os.link(src_path, dst)
            return dst
        except OSError:
            pass                    # different disk -> fall back to copying
    shutil.copy2(src_path, dst)
    return dst


def write_report(path, rows, files):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Per Class"
    hdr = ["Class", "Total", "Train", "Test", "Val", "Test %", "Train persons", "Test persons"]
    ws.append(hdr)
    for r in rows:
        ws.append(r)
    ws2 = wb.create_sheet("Files")
    ws2.append(["Split", "Class", "Person", "File", "Source path"])
    for f in files:
        ws2.append(list(f))
    for w in (ws, ws2):
        for c in w[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="305496")
        w.freeze_panes = "A2"
        w.auto_filter.ref = w.dimensions
    ws.column_dimensions["A"].width = 55
    ws2.column_dimensions["B"].width = 45
    ws2.column_dimensions["D"].width = 70
    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.expanduser("~/DataSet_50plus/All_50plus"))
    ap.add_argument("--dst", default=None, help="default: <src>_split")
    ap.add_argument("--test", type=float, default=0.2, help="test fraction (default 0.2)")
    ap.add_argument("--val", type=float, default=0.0, help="val fraction (default 0)")
    ap.add_argument("--group", choices=["clip", "person", "none"], default="clip")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", action="store_true", help="hard-link instead of copy")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.abspath(os.path.expanduser(args.src))
    dst = os.path.abspath(os.path.expanduser(args.dst or src.rstrip("/") + "_split"))
    if not 0 < args.test + args.val < 1:
        raise SystemExit("--test + --val must be between 0 and 1")
    if dst == src or dst.startswith(src + os.sep):
        raise SystemExit("Destination must be outside the source folder.")
    if os.path.exists(dst) and not args.dry_run:
        raise SystemExit(f"{dst} already exists - delete it or choose another --dst.")

    rng = random.Random(args.seed)
    data = collect(src)
    parts = ["train", "test"] + (["val"] if args.val > 0 else [])
    rows, files, totals = [], [], defaultdict(int)
    warnings = []

    for cls, vids in data.items():
        if not vids:
            warnings.append(f"{cls}: no videos, skipped")
            continue
        sp = split_class(vids, args.group, args.test, args.val, rng)
        if not sp["test"]:
            warnings.append(f"{cls}: too few {args.group} groups - no test videos")
        for part in parts:
            ddir = os.path.join(dst, part, cls)
            if not args.dry_run:
                os.makedirs(ddir, exist_ok=True)
            used = set()
            for path, person in sp[part]:
                name = (place(path, ddir, person, args.link, used) if not args.dry_run
                        else os.path.basename(path))
                files.append((part, cls, person, os.path.basename(name), path))
            totals[part] += len(sp[part])
        persons = lambda p: ", ".join(sorted({x[1] for x in sp[p]}))
        rows.append([cls, len(vids), len(sp["train"]), len(sp["test"]), len(sp["val"]),
                     round(100 * len(sp["test"]) / len(vids), 1),
                     persons("train"), persons("test")])

    total = sum(totals.values())
    print(f"Source      : {src}")
    print(f"Destination : {dst}")
    print(f"Grouping    : {args.group}   seed: {args.seed}   "
          f"{'hard links' if args.link else 'copy'}")
    print(f"Classes     : {len(rows)}   Videos: {total}")
    for part in parts:
        print(f"  {part:<5}: {totals[part]:>6} videos ({100 * totals[part] / max(total, 1):.1f}%)")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print("  - " + w)
    # least balanced classes
    worst = sorted(rows, key=lambda r: abs(r[5] - 100 * args.test), reverse=True)[:5]
    print("\nClasses furthest from the target test %:")
    for r in worst:
        print(f"  {r[0]:<55} total {r[1]:>4}  train {r[2]:>4}  test {r[3]:>4}  ({r[5]}%)")

    if args.dry_run:
        print("\nDry run - nothing was copied.")
    else:
        write_report(os.path.join(dst, "split_report.xlsx"), rows, files)
        print(f"\nDone. Report: {os.path.join(dst, 'split_report.xlsx')}")
        print(f"Set in config.py:\n  train_datapath = \"{os.path.join(dst, 'train')}/\"\n"
              f"  val_datapath   = \"{os.path.join(dst, 'test')}/\"")


if __name__ == "__main__":
    main()
