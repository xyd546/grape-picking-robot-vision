from pathlib import Path
import random
import shutil

import yaml
from ultralytics.data.converter import convert_coco

# ===== 你自己的工程根目录 =====
ROOT = Path(r"D:\YOLO_Projects\grape_dataset\grape.v1i.yolov8")

# ===== WGISD 解压后的根目录 =====
WGISD_ROOT = ROOT / "datasets" / "wgisd_raw" / "wgisd-1.0.0"

# ===== 输出成 YOLOv8-seg 的目录 =====
OUT_ROOT = ROOT / "datasets" / "wgisd_yoloseg"

# ===== 临时转换目录 =====
TMP_ROOT = ROOT / "datasets" / "_wgisd_convert_tmp"


def read_split_list(txt_path: Path):
    names = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        # 兼容：有些 split 文件可能一行只有文件名，也可能前面带路径
        first = line.split()[0].replace("\\", "/")
        names.append(Path(first).stem)
    return names


def build_image_index(search_root: Path):
    idx = {}
    for p in search_root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            idx[p.stem] = p
    return idx


def build_label_index(search_root: Path):
    idx = {}
    for p in search_root.rglob("*.txt"):
        idx[p.stem] = p
    return idx


def copy_split(stems, split_name, image_idx, label_idx):
    img_dir = OUT_ROOT / "images" / split_name
    lbl_dir = OUT_ROOT / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    kept = []
    for stem in stems:
        img = image_idx.get(stem)
        lbl = label_idx.get(stem)
        if img is None or lbl is None:
            print(f"[跳过] {stem} -> image={img is not None}, label={lbl is not None}")
            continue

        shutil.copy2(img, img_dir / img.name)
        shutil.copy2(lbl, lbl_dir / f"{stem}.txt")
        kept.append(stem)

    return kept


def main():
    coco_dir = WGISD_ROOT / "coco_annotations"
    data_dir = WGISD_ROOT / "data"
    train_masked_txt = WGISD_ROOT / "train_masked.txt"
    test_masked_txt = WGISD_ROOT / "test_masked.txt"

    if not coco_dir.exists():
        raise FileNotFoundError(f"没找到 coco_annotations: {coco_dir}")
    if not data_dir.exists():
        raise FileNotFoundError(f"没找到 data 目录: {data_dir}")
    if not train_masked_txt.exists():
        raise FileNotFoundError(f"没找到 train_masked.txt: {train_masked_txt}")
    if not test_masked_txt.exists():
        raise FileNotFoundError(f"没找到 test_masked.txt: {test_masked_txt}")

    # 1) 先用 Ultralytics 官方方法，把 COCO 转成 YOLO segmentation txt
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    convert_coco(
        labels_dir=str(coco_dir),
        save_dir=str(TMP_ROOT),
        use_segments=True,
        cls91to80=False,   # 自定义数据集必须 False
    )

    # 2) 建立图片和标签索引
    image_idx = build_image_index(data_dir)
    label_idx = build_label_index(TMP_ROOT / "labels")

    # 3) 读取 WGISD 自带的“有 mask 的 split”
    train_masked = read_split_list(train_masked_txt)
    test_masked = read_split_list(test_masked_txt)

    # 4) 从 train_masked 里再切 10% 做 val
    random.seed(42)
    random.shuffle(train_masked)
    n_val = max(1, int(len(train_masked) * 0.1))
    val_masked = train_masked[:n_val]
    train_masked = train_masked[n_val:]

    # 5) 清理输出目录
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_kept = copy_split(train_masked, "train", image_idx, label_idx)
    val_kept = copy_split(val_masked, "val", image_idx, label_idx)
    test_kept = copy_split(test_masked, "test", image_idx, label_idx)

    # 6) 生成 data yaml
    yaml_obj = {
        "path": str(OUT_ROOT).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": ["grape_cluster"],
    }

    yaml_path = ROOT / "data_wgisd_seg.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_obj, f, sort_keys=False, allow_unicode=True)

    print("\n===== WGISD -> YOLOv8-seg 转换完成 =====")
    print(f"train: {len(train_kept)}")
    print(f"val  : {len(val_kept)}")
    print(f"test : {len(test_kept)}")
    print(f"dataset yaml: {yaml_path}")
    print(f"dataset root: {OUT_ROOT}")


if __name__ == "__main__":
    main()