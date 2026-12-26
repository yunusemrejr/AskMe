"""Dataset preparation for AskMe's from-scratch tiny object detector.

Downloads a balanced COCO-2017 subset (CC-BY licensed images) and caches
letterboxed 160x160 RGB images plus normalized boxes. The shipped application
never downloads anything; this is dev-only training tooling.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import random
import time
import urllib.request

import numpy as np
from PIL import Image

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog",
    "horse", "sheep", "cow", "bottle", "chair", "potted plant", "tv", "laptop",
    "cell phone", "book", "clock",
]
INPUT_SIZE = 160


def select(split: str, n_total: int, seed: int, ann_dir: str) -> list[dict]:
    d = json.load(open(f"{ann_dir}/instances_{split}.json"))
    id2idx = {c["id"]: CLASSES.index(c["name"]) for c in d["categories"] if c["name"] in CLASSES}
    by_img: dict[int, list] = collections.defaultdict(list)
    for a in d["annotations"]:
        if a.get("iscrowd") or a["category_id"] not in id2idx:
            continue
        x, y, w, h = a["bbox"]
        if w < 3 or h < 3:
            continue
        by_img[a["image_id"]].append((id2idx[a["category_id"]], x, y, w, h))
    images = {im["id"]: im for im in d["images"] if im["id"] in by_img}
    rng = random.Random(seed)
    cls_imgs: dict[int, list[int]] = collections.defaultdict(list)
    for iid, anns in by_img.items():
        for c in set(a[0] for a in anns):
            cls_imgs[c].append(iid)
    chosen: list[int] = []
    chosen_set: set[int] = set()
    per_cls = max(1, int(n_total * 0.55 / len(CLASSES)))
    for c in range(len(CLASSES)):
        pool = cls_imgs[c][:]
        rng.shuffle(pool)
        got = 0
        for iid in pool:
            if iid in chosen_set:
                got += 1
                continue
            if got >= per_cls or len(chosen) >= n_total:
                break
            chosen.append(iid)
            chosen_set.add(iid)
            got += 1
    rest = [iid for iid in images if iid not in chosen_set]
    rng.shuffle(rest)
    for iid in rest:
        if len(chosen) >= n_total:
            break
        chosen.append(iid)
        chosen_set.add(iid)
    out = []
    for iid in chosen:
        im = images[iid]
        out.append({
            "id": iid,
            "split": split,
            "file": im["file_name"],
            "url": f"http://images.cocodataset.org/{split}/{im['file_name']}",
            "width": im["width"],
            "height": im["height"],
            "boxes": by_img[iid],
        })
    return out


def download_one(item: dict, root: str) -> str:
    split = "train2017" if item["split"] == "train2017" else "val2017"
    dst_dir = f"{root}/{split}"
    os.makedirs(dst_dir, exist_ok=True)
    dst = f"{dst_dir}/{item['file']}"
    if not os.path.exists(dst):
        req = urllib.request.Request(item["url"], headers={"User-Agent": "AskMeDatasetPrep/1.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read()
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)
    return dst


def prepare_subset(root: str, n_train: int, n_val: int, ann_dir: str | None = None) -> dict:
    ann_dir = ann_dir or f"{root}/annotations"
    train = select("train2017", n_train, 1701, ann_dir)
    val = select("val2017", n_val, 1702, ann_dir)
    items = train + val
    done = fails = 0
    failed_keys: set[tuple[str, int]] = set()
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        fut_to_item = {ex.submit(download_one, it, root): it for it in items}
        for fut in concurrent.futures.as_completed(fut_to_item):
            it = fut_to_item[fut]
            try:
                fut.result()
                done += 1
            except Exception as e:
                fails += 1
                failed_keys.add((it["split"], it["id"]))
                if fails <= 5:
                    print("download failed:", e, flush=True)
            if done and done % 500 == 0:
                print(f"downloaded {done}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"download complete: {done}/{len(items)} ok, {fails} failed", flush=True)
    if failed_keys:
        train = [it for it in train if (it["split"], it["id"]) not in failed_keys]
        val = [it for it in val if (it["split"], it["id"]) not in failed_keys]
    meta = {"classes": CLASSES, "train": train, "val": val}
    with open(f"{root}/subset.json", "w") as f:
        json.dump(meta, f)
    return meta


def bilinear_resize_nhwc(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Half-pixel bilinear resize matching torch.nn.functional.interpolate(align_corners=False)."""
    h, w, _ = img.shape
    if h == out_h and w == out_w:
        return img.astype(np.float32, copy=False)
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (h / out_h) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (w / out_w) - 0.5
    ys = np.clip(ys, 0.0, h - 1.0)
    xs = np.clip(xs, 0.0, w - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    a = img[y0[:, None], x0[None, :]].astype(np.float32)
    b = img[y0[:, None], x1[None, :]].astype(np.float32)
    c = img[y1[:, None], x0[None, :]].astype(np.float32)
    d = img[y1[:, None], x1[None, :]].astype(np.float32)
    top = a * (1.0 - wx) + b * wx
    bot = c * (1.0 - wx) + d * wx
    return np.rint(top * (1.0 - wy) + bot * wy).clip(0, 255).astype(np.uint8)


def letterbox_into(img: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, float]:
    h, w, _ = img.shape
    scale = min(size / w, size / h)
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))
    resized = bilinear_resize_nhwc(img, new_h, new_w)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, pad_x, pad_y, new_w / w, new_h / h


def build_cache(meta: dict, root: str, out_prefix: str):
    train_items = meta["train"]
    val_items = meta["val"]
    valid_imgs = []
    boxes_all = []
    bad = 0
    train_count = 0
    val_count = 0
    total = len(train_items) + len(val_items)
    seen = 0
    for is_val, items in ((False, train_items), (True, val_items)):
        for it in items:
            seen += 1
            split = "train2017" if it["split"] == "train2017" else "val2017"
            path = f"{root}/{split}/{it['file']}"
            try:
                raw = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            except Exception:
                bad += 1
                continue
            canvas, pad_x, pad_y, sx, sy = letterbox_into(raw, INPUT_SIZE)
            valid_imgs.append(canvas)
            out_boxes = []
            for cid, x, y, w, h in it["boxes"]:
                x0 = (x * sx + pad_x) / INPUT_SIZE
                y0 = (y * sy + pad_y) / INPUT_SIZE
                x1 = ((x + w) * sx + pad_x) / INPUT_SIZE
                y1 = ((y + h) * sy + pad_y) / INPUT_SIZE
                x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
                y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
                if x1 - x0 > 0.015 and y1 - y0 > 0.015:
                    out_boxes.append((cid, x0, y0, x1, y1))
            boxes_all.append(out_boxes)
            if is_val:
                val_count += 1
            else:
                train_count += 1
            if seen % 500 == 0:
                print(f"cached {seen}/{total}", flush=True)
    imgs = (
        np.stack(valid_imgs, axis=0)
        if valid_imgs
        else np.zeros((0, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    )
    np.save(f"{out_prefix}_imgs.npy", imgs)
    with open(f"{out_prefix}_boxes.json", "w") as f:
        json.dump({"classes": meta["classes"], "train_count": train_count,
                   "val_count": val_count, "boxes": boxes_all, "bad": bad}, f)
    print(f"cache written: {out_prefix}_imgs.npy ({imgs.shape}), bad={bad}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/askme-data")
    ap.add_argument("--annotations", default=None, help="dir containing instances_{split}.json")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    ann_dir = args.annotations or f"{args.root}/annotations"
    if not args.skip_download:
        if not os.path.exists(f"{args.root}/subset.json") or args.annotations:
            os.makedirs(ann_dir, exist_ok=True)
            meta = prepare_subset(args.root, args.train, args.val, ann_dir=ann_dir)
        else:
            meta = json.load(open(f"{args.root}/subset.json"))
    else:
        meta = json.load(open(f"{args.root}/subset.json"))
    build_cache(meta, args.root, f"{args.root}/cache160")


if __name__ == "__main__":
    main()
