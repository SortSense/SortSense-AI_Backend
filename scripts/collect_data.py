"""SortSense Round-2 Campus Dataset Collector (Webcam).

Rapid 1-keystroke webcam photo collector that saves 640x480 JPEG frames
(quality=80, matching ESP32-S3 CAM_JPEG_QUALITY=12) directly into the
gitignored `dataset/campus_v2/` folder:

  - Press '0' -> dataset/campus_v2/to_label/plastic/
  - Press '1' -> dataset/campus_v2/to_label/paper/
  - Press '2' -> dataset/campus_v2/to_label/metal/
  - Press '3' -> dataset/campus_v2/to_label/general/
  - Press 'n' -> dataset/campus_v2/backgrounds/images/ (+ auto empty .txt label!)
  - Press 'z' -> Undo (delete the most recently saved photo)
  - Press 'q' -> Quit
"""

import argparse
import io
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Automatically switch to project virtual environment if available (Windows & POSIX)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_DIR = _REPO_ROOT / ".venv"
_VENV_PYTHON = _VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    os.execv(str(_VENV_PYTHON), [str(_VENV_PYTHON)] + sys.argv)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CLASSES = {
    ord("0"): ("plastic", (255, 140, 30), 40),
    ord("1"): ("paper", (70, 210, 90), 40),
    ord("2"): ("metal", (0, 215, 255), 40),
    ord("3"): ("general", (235, 235, 235), 45),
    ord("n"): ("backgrounds", (175, 185, 180), 60),
    ord("N"): ("backgrounds", (175, 185, 180), 60),
}

DISPLAY_ORDER = [
    ("0", "plastic", (255, 140, 30), 40),
    ("1", "paper", (70, 210, 90), 40),
    ("2", "metal", (0, 215, 255), 40),
    ("3", "general", (235, 235, 235), 45),
    ("N", "backgrounds", (175, 185, 180), 60),
]


def ensure_dirs(base_dir: Path) -> dict[str, Path]:
    """Create output folders under dataset/campus_v2 and return image dir map."""
    dirs = {
        "plastic": base_dir / "to_label" / "plastic",
        "paper": base_dir / "to_label" / "paper",
        "metal": base_dir / "to_label" / "metal",
        "general": base_dir / "to_label" / "general",
        "backgrounds": base_dir / "backgrounds" / "images",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    (base_dir / "backgrounds" / "labels").mkdir(parents=True, exist_ok=True)
    return dirs


def count_existing(dirs: dict[str, Path]) -> dict[str, int]:
    """Count already-saved JPEG files so sessions can resume seamlessly."""
    return {name: len(list(path.glob("*.jpg"))) for name, path in dirs.items()}


def encode_jpeg(bgr_frame: np.ndarray, width: int, height: int, quality: int) -> bytes:
    """Resize to target dimensions and encode as standard RGB JPEG."""
    resized = cv2.resize(bgr_frame, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def save_sample(
    category: str,
    jpeg_bytes: bytes,
    base_dir: Path,
    dirs: dict[str, Path],
) -> list[Path]:
    """Save JPEG image (and auto empty .txt label for backgrounds). Returns saved paths."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    stem = f"{category}_{ts}"
    img_path = dirs[category] / f"{stem}.jpg"
    img_path.write_bytes(jpeg_bytes)
    created = [img_path]

    if category == "backgrounds":
        lbl_path = base_dir / "backgrounds" / "labels" / f"{stem}.txt"
        lbl_path.write_text("", encoding="utf-8")
        created.append(lbl_path)

    return created


def draw_collector_hud(
    frame: np.ndarray,
    counts: dict[str, int],
    toast_text: str,
    toast_color: tuple[int, int, int],
    show_toast: bool,
) -> np.ndarray:
    """Render clean minimalist collector overlay with per-class progress counters."""
    out = frame.copy()
    h, w, _ = out.shape

    # Top counter bar
    overlay = out.copy()
    cv2.rectangle(overlay, (8, 8), (w - 8, 56), (20, 24, 20), -1)
    cv2.addWeighted(overlay, 0.80, out, 0.20, 0, out)
    cv2.rectangle(out, (8, 8), (w - 8, 56), (60, 72, 64), 1)

    col_w = (w - 28) // len(DISPLAY_ORDER)
    for idx, (key_lbl, name, color, target) in enumerate(DISPLAY_ORDER):
        cx = 16 + idx * col_w
        short = "EMPTY" if name == "backgrounds" else name.upper()
        n = counts.get(name, 0)
        done_mark = " *" if n >= target else ""
        cv2.putText(
            out,
            f"[{key_lbl}] {short}",
            (cx, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"{n}/{target}{done_mark}",
            (cx, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (140, 235, 160) if n >= target else (220, 226, 222),
            1,
            cv2.LINE_AA,
        )

    # Subtle center scan-zone corner brackets
    x1, y1, x2, y2 = (
        int(0.18 * w),
        max(70, int(0.18 * h)),
        int(0.82 * w),
        min(h - 36, int(0.88 * h)),
    )
    bcol = toast_color if show_toast else (160, 170, 165)
    cl = 20
    cv2.line(out, (x1, y1), (x1 + cl, y1), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x1, y1), (x1, y1 + cl), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x2, y1), (x2 - cl, y1), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x2, y1), (x2, y1 + cl), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1 + cl, y2), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1, y2 - cl), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2 - cl, y2), bcol, 2, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2, y2 - cl), bcol, 2, cv2.LINE_AA)

    # Flash toast message after each capture or undo
    if show_toast and toast_text:
        (tw, th), _ = cv2.getTextSize(toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        tx = (w - tw) // 2
        ty = y1 + 28
        ov2 = out.copy()
        cv2.rectangle(ov2, (tx - 12, ty - th - 8), (tx + tw + 12, ty + 8), (20, 24, 20), -1)
        cv2.addWeighted(ov2, 0.82, out, 0.18, 0, out)
        cv2.rectangle(out, (tx - 12, ty - th - 8), (tx + tw + 12, ty + 8), toast_color, 1)
        cv2.putText(
            out, toast_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, toast_color, 1, cv2.LINE_AA
        )

    # Bottom hotkey bar
    hint = "0 Plastic | 1 Paper | 2 Metal | 3 General | N Empty | Z Undo | Q Quit"
    (hw, hh), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    hx = (w - hw) // 2
    hy = h - 12
    ov3 = out.copy()
    cv2.rectangle(ov3, (hx - 12, hy - hh - 6), (hx + hw + 12, hy + 6), (20, 24, 20), -1)
    cv2.addWeighted(ov3, 0.75, out, 0.25, 0, out)
    cv2.putText(
        out, hint, (hx, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 205), 1, cv2.LINE_AA
    )

    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SortSense Round-2 Webcam Dataset Collector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--width", type=int, default=640, help="Saved JPEG width.")
    parser.add_argument("--height", type=int, default=480, help="Saved JPEG height.")
    parser.add_argument(
        "--quality",
        type=int,
        default=80,
        help="Pillow JPEG quality (80 matches ESP32 CAM_JPEG_QUALITY=12).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(_REPO_ROOT / "dataset" / "campus_v2"),
        help="Output folder (gitignored under dataset/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.out_dir)
    dirs = ensure_dirs(base_dir)
    counts = count_existing(dirs)
    history: list[tuple[str, list[Path]]] = []

    print("=" * 68)
    print("SortSense Round-2 Campus Dataset Collector")
    print(f"Output Folder : {base_dir.resolve()}")
    print(f"Capture Spec  : {args.width}x{args.height} JPEG (quality={args.quality})")
    print(f"Existing Pics : {counts}")
    print("Controls      : 0=Plastic, 1=Paper, 2=Metal, 3=General, N=Empty, Z=Undo, Q=Quit")
    print("=" * 68)

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"Error: Could not open webcam index {args.device}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    toast_text = ""
    toast_color = (140, 235, 160)
    toast_until = 0.0
    last_sync = time.monotonic()

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            now = time.monotonic()
            if now - last_sync >= 1.0:
                counts = count_existing(dirs)
                last_sync = now

            resized = cv2.resize(raw_frame, (args.width, args.height), interpolation=cv2.INTER_AREA)
            show_toast = now < toast_until
            display = draw_collector_hud(resized, counts, toast_text, toast_color, show_toast)
            cv2.imshow("SortSense Round-2 Collector", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in CLASSES:
                cat, color, _target = CLASSES[key]
                jpeg_bytes = encode_jpeg(raw_frame, args.width, args.height, args.quality)
                saved = save_sample(cat, jpeg_bytes, base_dir, dirs)
                history.append((cat, saved))
                counts[cat] += 1
                lbl = "EMPTY BG" if cat == "backgrounds" else cat.upper()
                toast_text = f"Saved {lbl} #{counts[cat]}"
                toast_color = color
                toast_until = time.monotonic() + 0.9
                print(f"[+] {toast_text} -> {saved[0]}")
            elif key in (ord("z"), ord("Z")):
                if history:
                    last_cat, last_files = history.pop()
                    for p in last_files:
                        if p.exists():
                            p.unlink()
                    counts[last_cat] = max(0, counts[last_cat] - 1)
                    lbl = "EMPTY BG" if last_cat == "backgrounds" else last_cat.upper()
                    toast_text = f"Undid {lbl} (now {counts[last_cat]})"
                    toast_color = (90, 140, 255)
                    toast_until = time.monotonic() + 1.2
                    print(f"[-] {toast_text}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nSession complete! Current totals:", counts)
        print(f"Trash photos to label in Roboflow : {(base_dir / 'to_label').resolve()}")
        print(f"Auto-labeled empty backgrounds    : {(base_dir / 'backgrounds').resolve()}")


if __name__ == "__main__":
    main()
