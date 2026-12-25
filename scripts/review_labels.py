"""SortSense Human-in-the-Loop Label Verification Tool.

Rolls through all auto-labeled images in `dataset/campus_v2/to_label/` with
their bounding boxes drawn from `dataset/campus_v2/auto_labels/` so you can
rapidly approve or flag every label before packaging for Colab training.

Controls (keyboard OR clickable buttons at bottom):
  - Right Arrow / D     : Next image
  - Left Arrow  / A     : Previous image
  - Y / Space / Enter   : Tick (Correct) & advance to next
  - N / X               : No Tick (Wrong / Needs Fix) & advance to next
  - U / Backspace       : Clear mark on current image
  - Q / Esc             : Quit & print full human-verification summary

Progress is auto-saved after every vote to `dataset/campus_v2/review_results.json`.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Automatically switch to project virtual environment if available (Windows & POSIX).
# Use subprocess.call instead of os.execv so Windows PowerShell never detaches.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_DIR = _REPO_ROOT / ".venv"
_VENV_PYTHON = _VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PYTHON), *sys.argv]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CATEGORIES = ("plastic", "paper", "metal", "general")
ID_TO_NAME = {0: "plastic", 1: "paper", 2: "metal", 3: "general"}
CLASS_COLORS = {
    "plastic": (255, 165, 40),  # Blue-cyan (BGR)
    "paper": (75, 225, 95),  # Green
    "metal": (0, 215, 255),  # Gold
    "general": (220, 120, 255),  # Magenta
}

# Cross-platform OpenCV waitKeyEx codes for arrow keys
LEFT_KEYS = {2424832, 65361, 63234, ord("a"), ord("A")}
RIGHT_KEYS = {2555904, 65363, 63235, ord("d"), ord("D")}
TICK_KEYS = {ord("y"), ord("Y"), ord(" "), 13}
NO_TICK_KEYS = {ord("n"), ord("N"), ord("x"), ord("X")}
CLEAR_KEYS = {ord("u"), ord("U"), 8}
QUIT_KEYS = {ord("q"), ord("Q"), 27}


def load_items(base_dir: Path, include_backgrounds: bool = False) -> list[dict]:
    """Discover all images and their matching YOLO label files."""
    items: list[dict] = []
    for cat in CATEGORIES:
        img_dir = base_dir / "to_label" / cat
        lbl_dir = base_dir / "auto_labels" / cat
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            items.append(
                {
                    "key": f"{cat}/{img_path.name}",
                    "category": cat,
                    "filename": img_path.name,
                    "img_path": img_path,
                    "lbl_path": lbl_path,
                }
            )
    if include_backgrounds:
        bg_img_dir = base_dir / "backgrounds" / "images"
        bg_lbl_dir = base_dir / "backgrounds" / "labels"
        if bg_img_dir.exists():
            for img_path in sorted(bg_img_dir.glob("*.jpg")):
                items.append(
                    {
                        "key": f"backgrounds/{img_path.name}",
                        "category": "backgrounds",
                        "filename": img_path.name,
                        "img_path": img_path,
                        "lbl_path": bg_lbl_dir / f"{img_path.stem}.txt",
                    }
                )
    return items


def read_yolo_boxes(lbl_path: Path, img_w: int, img_h: int) -> list[tuple[int, int, int, int, int]]:
    """Parse YOLO .txt labels into [(cls_id, x1, y1, x2, y2), ...]."""
    boxes: list[tuple[int, int, int, int, int]] = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        x1 = int(round((cx - bw / 2.0) * img_w))
        y1 = int(round((cy - bh / 2.0) * img_h))
        x2 = int(round((cx + bw / 2.0) * img_w))
        y2 = int(round((cy + bh / 2.0) * img_h))
        boxes.append((cls_id, max(0, x1), max(0, y1), min(img_w - 1, x2), min(img_h - 1, y2)))
    return boxes


def load_results(results_path: Path) -> dict[str, str]:
    """Load saved review verdicts {'cat/file.jpg': 'correct' | 'wrong'}."""
    if not results_path.exists():
        return {}
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
        return dict(data.get("verdicts", {}))
    except Exception:
        return {}


def save_results(results_path: Path, items: list[dict], verdicts: dict[str, str]) -> dict:
    """Persist structured human-verification report to JSON."""
    correct = [it["key"] for it in items if verdicts.get(it["key"]) == "correct"]
    wrong = [it["key"] for it in items if verdicts.get(it["key"]) == "wrong"]
    unreviewed = [it["key"] for it in items if it["key"] not in verdicts]

    per_category: dict[str, dict[str, int]] = {}
    for it in items:
        cat = it["category"]
        stats = per_category.setdefault(
            cat, {"total": 0, "correct": 0, "wrong": 0, "unreviewed": 0}
        )
        stats["total"] += 1
        v = verdicts.get(it["key"])
        if v == "correct":
            stats["correct"] += 1
        elif v == "wrong":
            stats["wrong"] += 1
        else:
            stats["unreviewed"] += 1

    payload = {
        "summary": {
            "total": len(items),
            "correct": len(correct),
            "wrong": len(wrong),
            "unreviewed": len(unreviewed),
            "per_category": per_category,
        },
        "wrong_files": wrong,
        "unreviewed_files": unreviewed,
        "verdicts": verdicts,
    }
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def render_review_canvas(
    item: dict,
    idx: int,
    total: int,
    verdicts: dict[str, str],
    scale: float = 1.35,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Render review UI frame + clickable button hitboxes."""
    raw = cv2.imread(str(item["img_path"]))
    if raw is None:
        raw = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            raw, "UNREADABLE IMAGE", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
        )

    img_h, img_w = raw.shape[:2]
    disp_w, disp_h = int(round(img_w * scale)), int(round(img_h * scale))
    img = cv2.resize(raw, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)

    # Draw bounding boxes on the image
    boxes = read_yolo_boxes(item["lbl_path"], disp_w, disp_h)
    cat = item["category"]
    col = CLASS_COLORS.get(cat, (180, 190, 185))
    for cls_id, x1, y1, x2, y2 in boxes:
        area_pct = ((x2 - x1) * (y2 - y1)) / float(disp_w * disp_h) * 100.0
        lbl_name = ID_TO_NAME.get(cls_id, str(cls_id))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        tag = f"{lbl_name.upper()} ({cls_id})  {area_pct:.1f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        ty = y1 - 8 if y1 > th + 14 else y2 + th + 12
        cv2.rectangle(img, (x1, ty - th - 6), (min(disp_w - 1, x1 + tw + 12), ty + 6), col, -1)
        cv2.putText(
            img, tag, (x1 + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 18, 15), 2, cv2.LINE_AA
        )

    if not boxes and cat != "backgrounds":
        cv2.putText(
            img,
            "NO LABEL FOUND!",
            (disp_w // 2 - 140, disp_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
        )

    # Compose top header + image + bottom button bar
    top_h = 62
    bot_h = 84
    canvas = np.full((top_h + disp_h + bot_h, disp_w, 3), (22, 26, 24), dtype=np.uint8)
    canvas[top_h : top_h + disp_h, :] = img

    # Header bar
    n_ok = sum(1 for v in verdicts.values() if v == "correct")
    n_bad = sum(1 for v in verdicts.values() if v == "wrong")
    n_left = max(0, total - n_ok - n_bad)

    cv2.putText(
        canvas,
        f"{idx + 1} / {total}   |   {cat.upper()}   |   {item['filename']}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 240, 236),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"TICK: {n_ok}    NO TICK: {n_bad}    REMAINING: {n_left}",
        (16, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (165, 180, 172),
        1,
        cv2.LINE_AA,
    )

    # Current status badge on top-right
    verdict = verdicts.get(item["key"])
    if verdict == "correct":
        badge_txt, badge_bg, badge_fg = "TICK (OK)", (50, 185, 85), (15, 20, 15)
    elif verdict == "wrong":
        badge_txt, badge_bg, badge_fg = "NO TICK (WRONG)", (60, 70, 230), (255, 255, 255)
    else:
        badge_txt, badge_bg, badge_fg = "UNREVIEWED", (68, 76, 72), (220, 226, 222)

    (bw, bh), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    bx1, by1 = disp_w - bw - 34, 14
    bx2, by2 = disp_w - 14, 48
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), badge_bg, -1)
    cv2.putText(
        canvas,
        badge_txt,
        (bx1 + 10, by2 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        badge_fg,
        2,
        cv2.LINE_AA,
    )

    # Bottom interactive button bar
    by_top = top_h + disp_h + 10
    by_bot = top_h + disp_h + 52
    margin = 16
    gap = 12
    btn_w = (disp_w - 2 * margin - 3 * gap) // 4
    btn_specs = [
        ("prev", "< PREV (Left)", (58, 66, 62), (235, 240, 236)),
        ("correct", "TICK - OK (Y / Space)", (45, 165, 78), (15, 20, 15)),
        ("wrong", "NO TICK - FIX (X / N)", (55, 65, 215), (255, 255, 255)),
        ("next", "NEXT (Right) >", (58, 66, 62), (235, 240, 236)),
    ]
    hitboxes: dict[str, tuple[int, int, int, int]] = {}
    for b_i, (action, label, bg, fg) in enumerate(btn_specs):
        x1 = margin + b_i * (btn_w + gap)
        x2 = x1 + btn_w
        cv2.rectangle(canvas, (x1, by_top), (x2, by_bot), bg, -1)
        cv2.rectangle(canvas, (x1, by_top), (x2, by_bot), (110, 120, 115), 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tx = x1 + max(4, (btn_w - tw) // 2)
        ty = by_top + (by_bot - by_top + th) // 2
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, fg, 1, cv2.LINE_AA)
        hitboxes[action] = (x1, by_top, x2, by_bot)

    hint = "Arrows / A,D: Navigate  |  Y / Space / Enter: Tick  |  X / N: No Tick  |  U: Clear  |  Q / Esc: Finish & Summary"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(
        canvas,
        hint,
        (max(10, (disp_w - hw) // 2), top_h + disp_h + 73),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (160, 172, 165),
        1,
        cv2.LINE_AA,
    )
    return canvas, hitboxes


def print_summary(payload: dict, results_path: Path) -> None:
    """Print clean human-verification summary to terminal."""
    s = payload["summary"]
    print("\n" + "=" * 68)
    print("SortSense Human Label Verification Summary")
    print("=" * 68)
    print(f"Total Images   : {s['total']}")
    print(f"Correct (Tick) : {s['correct']}")
    print(f"Wrong (No Tick): {s['wrong']}")
    print(f"Unreviewed     : {s['unreviewed']}")
    print("-" * 68)
    print(f"{'Category':12s} | {'Total':>5s} | {'Tick':>6s} | {'Wrong':>6s} | {'Left':>5s}")
    print("-" * 68)
    for cat, st in s["per_category"].items():
        print(
            f"{cat:12s} | {st['total']:5d} | {st['correct']:6d} | {st['wrong']:6d} | {st['unreviewed']:5d}"
        )
    print("-" * 68)
    if payload["wrong_files"]:
        print(f"\nFlagged WRONG ({len(payload['wrong_files'])} files to fix):")
        for f in payload["wrong_files"]:
            print(f"  [X] {f}")
    else:
        print("\nFlagged WRONG: None (0 boxes need fixing!)")

    if payload["unreviewed_files"]:
        print(f"\nStill UNREVIEWED ({len(payload['unreviewed_files'])} files) - re-run to resume.")
    print(f"\nSaved report to: {results_path.resolve()}")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SortSense Interactive Human Label Verification Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=str(_REPO_ROOT / "dataset" / "campus_v2"),
        help="Campus v2 dataset folder.",
    )
    parser.add_argument(
        "--include-backgrounds",
        action="store_true",
        help="Also roll through empty background images.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear previous review_results.json and start from image 1.",
    )
    parser.add_argument(
        "--only-wrong",
        action="store_true",
        help="Review only images previously marked as wrong.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.35,
        help="Display window zoom factor over 640x480.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    results_path = base_dir / "review_results.json"

    all_items = load_items(base_dir, include_backgrounds=args.include_backgrounds)
    if not all_items:
        print(f"No images found under {base_dir / 'to_label'}")
        return

    verdicts = {} if args.reset else load_results(results_path)
    if args.only_wrong:
        items = [it for it in all_items if verdicts.get(it["key"]) == "wrong"]
        if not items:
            print("No images are currently marked as wrong!")
            return
    else:
        items = all_items

    # Resume at the first unreviewed image if resuming a previous session
    idx = 0
    for i, it in enumerate(items):
        if it["key"] not in verdicts:
            idx = i
            break

    win_name = "SortSense Label Review"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    pending_action: list[str] = []
    current_hitboxes: dict[str, tuple[int, int, int, int]] = {}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for act, (x1, y1, x2, y2) in current_hitboxes.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                pending_action.append(act)
                break

    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while True:
            item = items[idx]
            canvas, hitboxes = render_review_canvas(
                item, idx, len(items), verdicts, scale=args.scale
            )
            current_hitboxes.clear()
            current_hitboxes.update(hitboxes)
            cv2.imshow(win_name, canvas)

            # Poll briefly so mouse clicks respond immediately without needing a keypress
            action = ""
            while not action:
                if pending_action:
                    action = pending_action.pop(0)
                    break
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    action = "quit"
                    break
                key = cv2.waitKeyEx(30)
                if key == -1:
                    continue
                if key in QUIT_KEYS:
                    action = "quit"
                elif key in LEFT_KEYS:
                    action = "prev"
                elif key in RIGHT_KEYS:
                    action = "next"
                elif key in TICK_KEYS:
                    action = "correct"
                elif key in NO_TICK_KEYS:
                    action = "wrong"
                elif key in CLEAR_KEYS:
                    action = "clear"

            if action == "quit":
                break
            elif action == "prev":
                idx = max(0, idx - 1)
            elif action == "next":
                idx = min(len(items) - 1, idx + 1)
            elif action == "clear":
                verdicts.pop(item["key"], None)
                save_results(results_path, all_items, verdicts)
            elif action in ("correct", "wrong"):
                verdicts[item["key"]] = action
                save_results(results_path, all_items, verdicts)
                if idx < len(items) - 1:
                    idx += 1
                else:
                    # Reached the final photo — check if all items are reviewed!
                    if all(it["key"] in verdicts for it in items):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        payload = save_results(results_path, all_items, verdicts)
        print_summary(payload, results_path)


if __name__ == "__main__":
    main()
