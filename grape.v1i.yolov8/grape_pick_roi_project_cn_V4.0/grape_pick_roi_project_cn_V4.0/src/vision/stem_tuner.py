from __future__ import annotations
"""
ROI 内果梗精定位滑块调参工具。

用途：
- 不改主流程
- 不需要每次改代码再重新跑全部离线图片
- 直接读取输出目录中的“04_tuning_pack.npz”
- 一次加载两张样本
- 用滑块调参数，实时看两张样本的精定位结果变化

使用方式（推荐）：
1. 先运行 run_offline.py，确保 outputs/offline 里已经生成了很多
   *_04_tuning_pack.jpg 和 *_04_tuning_pack.npz
2. 再运行：
   python run_stem_tuner.py
   或者
   python run_stem_tuner.py pathA.npz pathB.npz

按键：
- q / ESC：退出
- s：保存当前两张样本的调参结果图
"""

from pathlib import Path
from typing import List, Tuple
import argparse
import cv2
import numpy as np

from .stem_extract import StemTuningParams, run_stem_extract_on_prepared_roi, depth_to_colormap
from .. import config


WINDOW_CTRL = "Stem Tuner Controls"
WINDOW_A = "Stem Tuner Sample A"
WINDOW_B = "Stem Tuner Sample B"


def _safe_load_npz(npz_path: Path) -> dict:
    data = np.load(str(npz_path), allow_pickle=True)
    out = {k: data[k] for k in data.files}
    return out


def _normalize_depth(depth_arr: np.ndarray, has_depth_flag: bool):
    if not has_depth_flag or depth_arr.size == 0:
        return None
    return depth_arr.astype(np.float32)


def _build_params_from_trackbars() -> StemTuningParams:
    cut_mode_idx = cv2.getTrackbarPos("cut_mode 0mid 1up 2out", WINDOW_CTRL)
    cut_mode = {0: "midpoint", 1: "upper_endpoint", 2: "outer_endpoint"}.get(cut_mode_idx, "upper_endpoint")

    return StemTuningParams(
        use_depth_gate=bool(cv2.getTrackbarPos("use_depth_gate", WINDOW_CTRL)),
        depth_gate_mm=float(cv2.getTrackbarPos("depth_gate_mm", WINDOW_CTRL)),
        clahe_clip_limit=max(0.1, cv2.getTrackbarPos("clahe_x10", WINDOW_CTRL) / 10.0),
        clahe_grid_size=max(2, cv2.getTrackbarPos("clahe_grid", WINDOW_CTRL)),
        blackhat_kernel_size=max(3, cv2.getTrackbarPos("blackhat_k", WINDOW_CTRL)),
        blur_kernel_size=max(3, cv2.getTrackbarPos("blur_k", WINDOW_CTRL)),
        morph_kernel_size=max(1, cv2.getTrackbarPos("morph_k", WINDOW_CTRL)),
        hough_threshold=max(1, cv2.getTrackbarPos("hough_th", WINDOW_CTRL)),
        hough_min_line_length=max(1, cv2.getTrackbarPos("min_line_len", WINDOW_CTRL)),
        hough_max_line_gap=max(0, cv2.getTrackbarPos("max_line_gap", WINDOW_CTRL)),
        score_w_align=cv2.getTrackbarPos("w_align", WINDOW_CTRL) / 100.0,
        score_w_close=cv2.getTrackbarPos("w_close", WINDOW_CTRL) / 100.0,
        score_w_top=cv2.getTrackbarPos("w_top", WINDOW_CTRL) / 100.0,
        score_w_len=cv2.getTrackbarPos("w_len", WINDOW_CTRL) / 100.0,
        close_ref_ratio=max(0.05, cv2.getTrackbarPos("close_ref_x100", WINDOW_CTRL) / 100.0),
        cut_point_mode=cut_mode,
    )


def _add_info_text(img: np.ndarray, title: str, params: StemTuningParams) -> np.ndarray:
    out = img.copy()
    lines = [
        title,
        f"cut={params.cut_point_mode} depth_gate={int(params.use_depth_gate)} gate={params.depth_gate_mm:.0f}mm",
        f"clahe={params.clahe_clip_limit:.1f}/{params.clahe_grid_size}  bh={params.blackhat_kernel_size} blur={params.blur_kernel_size} morph={params.morph_kernel_size}",
        f"hough th={params.hough_threshold} minL={params.hough_min_line_length} maxGap={params.hough_max_line_gap}",
        f"w_align={params.score_w_align:.2f} w_close={params.score_w_close:.2f} w_top={params.score_w_top:.2f} w_len={params.score_w_len:.2f}",
    ]
    y = 24
    for t in lines:
        cv2.putText(out, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        y += 24
    return out


def _make_display_panel(sample: dict, params: StemTuningParams) -> np.ndarray:
    roi_color = sample["roi_color"]
    roi_depth = sample["roi_depth_m"]
    axis_down = sample["axis_down"]
    coarse_center_roi = sample["coarse_center_roi"]
    search_point_roi = sample["search_point_roi"]
    center_depth_m = sample["center_depth_m"]

    core = run_stem_extract_on_prepared_roi(
        roi_color=roi_color,
        roi_depth_m=roi_depth,
        axis_down=axis_down,
        coarse_center_roi=coarse_center_roi,
        search_point_roi=search_point_roi,
        center_depth_m=center_depth_m,
        params=params,
    )

    # 左上：RGB + 搜索点 + 粗中心 + 轴
    rgb_vis = roi_color.copy()
    sp = tuple(np.round(search_point_roi).astype(int))
    cc = tuple(np.round(coarse_center_roi).astype(int))
    axis_len = int(max(20, min(roi_color.shape[0], roi_color.shape[1]) * 0.35))
    p2 = (int(sp[0] + axis_down[0] * axis_len), int(sp[1] + axis_down[1] * axis_len))
    cv2.circle(rgb_vis, sp, 4, (255, 0, 255), -1)
    cv2.circle(rgb_vis, cc, 4, (0, 165, 255), -1)
    cv2.line(rgb_vis, sp, p2, (255, 255, 0), 2)

    # 右上：深度
    depth_vis = depth_to_colormap(roi_depth)
    if depth_vis is None:
        depth_vis = np.zeros_like(rgb_vis)

    # 左下：Binary
    binary_bgr = cv2.cvtColor(core["binary"], cv2.COLOR_GRAY2BGR) if core["binary"] is not None else np.zeros_like(rgb_vis)

    # 右下：Best Line
    line_vis = roi_color.copy()
    best_line = core.get("best_line", None)
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line
        cv2.line(line_vis, (lx1, ly1), (lx2, ly2), (0, 0, 255), 2)
    cp = core.get("candidate_cut_point_roi", None)
    if cp is not None:
        cv2.circle(line_vis, cp, 4, (255,255,255), -1)

    top_row = np.hstack([rgb_vis, depth_vis])
    bottom_row = np.hstack([binary_bgr, line_vis])
    panel = np.vstack([top_row, bottom_row])

    h, w = roi_color.shape[:2]
    cv2.putText(panel, "ROI RGB", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(panel, "ROI Depth", (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(panel, "Binary", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(panel, "Best Line", (w + 10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return panel


def _resize_for_screen(img: np.ndarray, max_w: int = 1100, max_h: int = 850) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def _create_trackbars():
    cv2.namedWindow(WINDOW_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_CTRL, 520, 700)
    noop = lambda x: None
    cv2.createTrackbar("use_depth_gate", WINDOW_CTRL, 1, 1, noop)
    cv2.createTrackbar("depth_gate_mm", WINDOW_CTRL, 80, 300, noop)
    cv2.createTrackbar("clahe_x10", WINDOW_CTRL, 20, 80, noop)
    cv2.createTrackbar("clahe_grid", WINDOW_CTRL, 8, 32, noop)
    cv2.createTrackbar("blackhat_k", WINDOW_CTRL, 9, 31, noop)
    cv2.createTrackbar("blur_k", WINDOW_CTRL, 5, 21, noop)
    cv2.createTrackbar("morph_k", WINDOW_CTRL, 3, 15, noop)
    cv2.createTrackbar("hough_th", WINDOW_CTRL, 18, 100, noop)
    cv2.createTrackbar("min_line_len", WINDOW_CTRL, 12, 100, noop)
    cv2.createTrackbar("max_line_gap", WINDOW_CTRL, 8, 50, noop)
    cv2.createTrackbar("w_align", WINDOW_CTRL, 45, 100, noop)
    cv2.createTrackbar("w_close", WINDOW_CTRL, 30, 100, noop)
    cv2.createTrackbar("w_top", WINDOW_CTRL, 15, 100, noop)
    cv2.createTrackbar("w_len", WINDOW_CTRL, 10, 100, noop)
    cv2.createTrackbar("close_ref_x100", WINDOW_CTRL, 35, 100, noop)
    cv2.createTrackbar("cut_mode 0mid 1up 2out", WINDOW_CTRL, 1, 2, noop)


def _resolve_default_npz_pair() -> List[Path]:
    all_npz = sorted(Path(config.OUTPUT_OFFLINE_DIR).glob("*_04_tuning_pack.npz"))
    if len(all_npz) < 2:
        raise RuntimeError(f"输出目录里少于 2 个调参包：{config.OUTPUT_OFFLINE_DIR}")
    return [all_npz[0], all_npz[1]]


def _load_sample(npz_path: Path) -> dict:
    data = _safe_load_npz(npz_path)
    has_depth = bool(int(data["has_depth"][0]))
    sample = {
        "name": npz_path.stem,
        "npz_path": npz_path,
        "roi_color": data["roi_color"],
        "roi_depth_m": _normalize_depth(data["roi_depth_m"], has_depth),
        "axis_down": data["axis_down"].astype(np.float32),
        "coarse_center_roi": data["coarse_center_roi"].astype(np.float32),
        "search_point_roi": data["search_point_roi"].astype(np.float32),
        "center_depth_m": None if float(data["center_depth_m"][0]) < 0 else float(data["center_depth_m"][0]),
    }
    return sample


def main(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(description="ROI 内果梗精定位滑块调参工具")
    parser.add_argument("npz", nargs="*", help="两个 *_04_tuning_pack.npz 路径；不填就默认取 outputs/offline 里的前两个")
    args = parser.parse_args(argv)

    if len(args.npz) >= 2:
        npz_paths = [Path(args.npz[0]), Path(args.npz[1])]
    else:
        npz_paths = _resolve_default_npz_pair()

    sample_a = _load_sample(npz_paths[0])
    sample_b = _load_sample(npz_paths[1])

    _create_trackbars()
    cv2.namedWindow(WINDOW_A, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_B, cv2.WINDOW_NORMAL)

    last_signature = None
    last_panels: Tuple[np.ndarray, np.ndarray] | None = None

    while True:
        params = _build_params_from_trackbars()
        signature = tuple(vars(params).items())

        if signature != last_signature or last_panels is None:
            panel_a = _make_display_panel(sample_a, params)
            panel_b = _make_display_panel(sample_b, params)
            panel_a = _add_info_text(panel_a, sample_a["name"], params)
            panel_b = _add_info_text(panel_b, sample_b["name"], params)
            last_panels = (panel_a, panel_b)
            last_signature = signature

        show_a = _resize_for_screen(last_panels[0])
        show_b = _resize_for_screen(last_panels[1])
        cv2.imshow(WINDOW_A, show_a)
        cv2.imshow(WINDOW_B, show_b)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('s'):
            out_dir = Path(config.OUTPUT_OFFLINE_DIR) / "tuner_snapshots"
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"{sample_a['name']}_tuned.jpg"), last_panels[0])
            cv2.imwrite(str(out_dir / f"{sample_b['name']}_tuned.jpg"), last_panels[1])
            print(f"已保存当前调参结果到：{out_dir}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
