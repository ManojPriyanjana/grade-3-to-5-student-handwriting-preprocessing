from pathlib import Path

import cv2
import numpy as np


# =========================
# Tuning Parameters
# =========================
# 1) Text extraction
MIN_TEXT_AREA = 10
ADAPTIVE_BLOCK_SIZE = 41  # must be odd
ADAPTIVE_C = 8

# 2) Blue/cyan dropout and enhancement
CLAHE_CLIP_LIMIT = 2.5
CLAHE_GRID_SIZE = (8, 8)
USE_INPAINT_FOR_COLOR_LINES = True
INPAINT_RADIUS = 2

# 3) Blue/cyan line prior (from color differences)
BLUE_RED_DIFF = 6
GREEN_RED_DIFF = 2
BLUE_EXCESS_THRESHOLD = 6  # ((B + G)/2 - R)
LINE_LIGHTNESS_MIN = 125
LINE_PRIOR_DILATE_ITER = 1

# 4) Stroke protection (to avoid breaking handwriting)
PROTECT_NEUTRAL_TOL = 20
PROTECT_DARK_OFFSET = 10
PROTECT_DILATE_ITER = 1

# 5) Residual long-line detection from binary
LINE_LENGTH_RATIO = 0.03
MIN_LINE_LENGTH_PX = 60
MAX_LINE_THICKNESS = 7
MIN_LINE_ASPECT = 8.0
MIN_LINE_FILL_RATIO = 0.15
FINAL_LINE_MASK_DILATE_ITER = 1

# 5b) Cleanup for short broken line fragments
REMOVE_THIN_FRAGMENTS = True
FRAGMENT_MAX_THICKNESS = 3
FRAGMENT_MIN_LENGTH = 10
FRAGMENT_MIN_ASPECT = 4.0
FRAGMENT_MAX_AREA = 240
FRAGMENT_MAX_PROTECT_OVERLAP = 0.25

# 6) Optional crop extraction
ENABLE_WORD_CROPS = False
CROP_COMPONENT_MIN_AREA = 40
CROP_COMPONENT_MIN_SIDE = 3
CROP_IGNORE_TOP_RATIO = 0.06
CROP_ROW_GAP_RATIO = 0.026
CROP_COLUMN_GAP_RATIO = 0.11
CROP_MIN_AREA = 300
CROP_MIN_WIDTH = 60
CROP_MIN_HEIGHT = 35
CROP_PAD = 8


def _safe_odd(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def ensure_output_dirs(base_output_dir: Path) -> None:
    (base_output_dir / "cleaned").mkdir(parents=True, exist_ok=True)
    (base_output_dir / "words_only").mkdir(parents=True, exist_ok=True)
    (base_output_dir / "line_masks").mkdir(parents=True, exist_ok=True)
    if ENABLE_WORD_CROPS:
        (base_output_dir / "crops").mkdir(parents=True, exist_ok=True)


def remove_small_components(binary_inv: np.ndarray, min_area: int = 8) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    cleaned = np.zeros_like(binary_inv)

    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == label_idx] = 255

    return cleaned


def blue_dropout_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img_bgr)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Max-channel dropout suppresses cyan/blue ruling while keeping gray pencil strokes darker.
    dropout = np.maximum(np.maximum(b, g), r)
    dropout = cv2.addWeighted(dropout, 0.85, gray, 0.15, 0)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    return clahe.apply(dropout)


def build_blue_line_prior(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img_bgr)
    b16 = b.astype(np.int16)
    g16 = g.astype(np.int16)
    r16 = r.astype(np.int16)

    blue_excess = ((b16 + g16) // 2) - r16
    bright = np.maximum(np.maximum(b16, g16), r16) >= LINE_LIGHTNESS_MIN

    line_mask = (
        (b16 - r16 >= BLUE_RED_DIFF)
        & (g16 - r16 >= GREEN_RED_DIFF)
        & (blue_excess >= BLUE_EXCESS_THRESHOLD)
        & bright
    )

    line_mask = (line_mask.astype(np.uint8) * 255)
    if LINE_PRIOR_DILATE_ITER > 0:
        line_mask = cv2.dilate(
            line_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=LINE_PRIOR_DILATE_ITER,
        )

    return line_mask


def build_stroke_protection_mask(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img_bgr)

    b16 = b.astype(np.int16)
    g16 = g.astype(np.int16)
    r16 = r.astype(np.int16)

    color_spread = np.maximum(np.maximum(b16, g16), r16) - np.minimum(np.minimum(b16, g16), r16)
    neutral = color_spread <= PROTECT_NEUTRAL_TOL

    otsu_value, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_threshold = max(0, int(otsu_value) - PROTECT_DARK_OFFSET)
    dark = gray <= dark_threshold

    protect = ((neutral & dark).astype(np.uint8) * 255)
    if PROTECT_DILATE_ITER > 0:
        protect = cv2.dilate(
            protect,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=PROTECT_DILATE_ITER,
        )

    return protect


def filter_line_like_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)

    for label_idx in range(1, num_labels):
        x = stats[label_idx, cv2.CC_STAT_LEFT]
        y = stats[label_idx, cv2.CC_STAT_TOP]
        w = stats[label_idx, cv2.CC_STAT_WIDTH]
        h = stats[label_idx, cv2.CC_STAT_HEIGHT]
        area = stats[label_idx, cv2.CC_STAT_AREA]

        long_side = max(w, h)
        short_side = max(1, min(w, h))
        aspect = float(long_side) / float(short_side)
        fill_ratio = float(area) / float(max(1, w * h))

        if long_side < MIN_LINE_LENGTH_PX:
            continue
        if short_side > MAX_LINE_THICKNESS:
            continue
        if aspect < MIN_LINE_ASPECT:
            continue
        if fill_ratio < MIN_LINE_FILL_RATIO:
            continue

        filtered[labels == label_idx] = 255

    return filtered


def detect_residual_long_lines(binary_inv: np.ndarray) -> np.ndarray:
    h, w = binary_inv.shape[:2]
    horizontal_len = max(MIN_LINE_LENGTH_PX, int(w * LINE_LENGTH_RATIO))
    vertical_len = max(MIN_LINE_LENGTH_PX, int(h * LINE_LENGTH_RATIO))

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_len, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_len))

    horizontal_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, vertical_kernel)

    residual = cv2.bitwise_or(horizontal_lines, vertical_lines)
    residual = filter_line_like_components(residual)

    if FINAL_LINE_MASK_DILATE_ITER > 0:
        residual = cv2.dilate(
            residual,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=FINAL_LINE_MASK_DILATE_ITER,
        )

    return residual


def remove_thin_rule_fragments(binary_inv: np.ndarray, protect_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not REMOVE_THIN_FRAGMENTS:
        return binary_inv.copy(), np.zeros_like(binary_inv)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    cleaned = binary_inv.copy()
    removed = np.zeros_like(binary_inv)

    for label_idx in range(1, num_labels):
        x = stats[label_idx, cv2.CC_STAT_LEFT]
        y = stats[label_idx, cv2.CC_STAT_TOP]
        w = stats[label_idx, cv2.CC_STAT_WIDTH]
        h = stats[label_idx, cv2.CC_STAT_HEIGHT]
        area = stats[label_idx, cv2.CC_STAT_AREA]

        long_side = max(w, h)
        short_side = max(1, min(w, h))
        aspect = float(long_side) / float(short_side)

        if short_side > FRAGMENT_MAX_THICKNESS:
            continue
        if long_side < FRAGMENT_MIN_LENGTH:
            continue
        if aspect < FRAGMENT_MIN_ASPECT:
            continue
        if area > FRAGMENT_MAX_AREA:
            continue

        component = labels == label_idx
        protect_overlap = float(np.count_nonzero(protect_mask[component])) / float(max(1, area))
        if protect_overlap > FRAGMENT_MAX_PROTECT_OVERLAP:
            continue

        cleaned[component] = 0
        removed[component] = 255

    return cleaned, removed


def build_words_binary(dropout_gray: np.ndarray) -> np.ndarray:
    words_inv = cv2.adaptiveThreshold(
        dropout_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _safe_odd(ADAPTIVE_BLOCK_SIZE),
        ADAPTIVE_C,
    )
    return remove_small_components(words_inv, MIN_TEXT_AREA)


def create_cleaned_page(
    original_bgr: np.ndarray,
    dropout_gray: np.ndarray,
    words_inv_clean: np.ndarray,
    removed_line_mask: np.ndarray,
) -> np.ndarray:
    original_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    cleaned_gray = dropout_gray.copy()

    cleaned_gray[removed_line_mask > 0] = 255
    ink_pixels = words_inv_clean > 0
    cleaned_gray[ink_pixels] = np.minimum(cleaned_gray[ink_pixels], original_gray[ink_pixels])

    return cv2.cvtColor(cleaned_gray, cv2.COLOR_GRAY2BGR)


def crop_word_entries(words_only: np.ndarray, crops_dir: Path, stem: str) -> int:
    crops_dir.mkdir(parents=True, exist_ok=True)

    text_inv = cv2.bitwise_not(words_only)
    h, w = words_only.shape[:2]
    top_ignore_px = int(h * CROP_IGNORE_TOP_RATIO)
    row_gap = max(20, int(h * CROP_ROW_GAP_RATIO))
    column_gap = max(50, int(w * CROP_COLUMN_GAP_RATIO))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(text_inv, connectivity=8)
    components = []
    for label_idx in range(1, num_labels):
        x = stats[label_idx, cv2.CC_STAT_LEFT]
        y = stats[label_idx, cv2.CC_STAT_TOP]
        bw = stats[label_idx, cv2.CC_STAT_WIDTH]
        bh = stats[label_idx, cv2.CC_STAT_HEIGHT]
        area = stats[label_idx, cv2.CC_STAT_AREA]

        if y + bh < top_ignore_px:
            continue
        if area < CROP_COMPONENT_MIN_AREA:
            continue
        if bw < CROP_COMPONENT_MIN_SIDE or bh < CROP_COMPONENT_MIN_SIDE:
            continue

        short_side = max(1, min(bw, bh))
        long_side = max(bw, bh)
        if short_side <= 3 and long_side >= 12 and (float(long_side) / float(short_side)) >= 4.0:
            continue

        components.append((x, y, bw, bh, x + (bw / 2.0), y + (bh / 2.0)))

    if not components:
        return 0

    # 1) Group components into text rows by vertical proximity.
    components.sort(key=lambda c: c[5])
    rows: list[list[tuple[int, int, int, int, float, float]]] = []
    for comp in components:
        if not rows:
            rows.append([comp])
            continue

        prev_row_center_y = sum(item[5] for item in rows[-1]) / float(len(rows[-1]))
        if abs(comp[5] - prev_row_center_y) <= row_gap:
            rows[-1].append(comp)
        else:
            rows.append([comp])

    # 2) Inside each row, split by large x-gaps (left/right columns or separate entries).
    raw_boxes = []
    for row in rows:
        row = sorted(row, key=lambda c: c[0])
        current_cluster = [row[0]]
        current_x1 = row[0][0] + row[0][2]

        for comp in row[1:]:
            gap = comp[0] - current_x1
            if gap > column_gap:
                raw_boxes.append(current_cluster)
                current_cluster = [comp]
            else:
                current_cluster.append(comp)
            current_x1 = max(current_x1, comp[0] + comp[2])

        raw_boxes.append(current_cluster)

    boxes = []
    for cluster in raw_boxes:
        x0 = min(item[0] for item in cluster)
        y0 = min(item[1] for item in cluster)
        x1 = max(item[0] + item[2] for item in cluster)
        y1 = max(item[1] + item[3] for item in cluster)

        bw = x1 - x0
        bh = y1 - y0
        if bw < CROP_MIN_WIDTH or bh < CROP_MIN_HEIGHT:
            continue
        if (bw * bh) < CROP_MIN_AREA:
            continue

        x0 = max(0, x0 - CROP_PAD)
        y0 = max(0, y0 - CROP_PAD)
        x1 = min(w, x1 + CROP_PAD)
        y1 = min(h, y1 + CROP_PAD)
        boxes.append((x0, y0, x1, y1))

    boxes = sorted(set(boxes), key=lambda b: (b[1], b[0]))

    for idx, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        crop = words_only[y0:y1, x0:x1]
        crop_path = crops_dir / f"{stem}_crop_{idx:03d}.png"
        cv2.imwrite(str(crop_path), crop)

    return len(boxes)


def remove_ruled_lines_from_image(image_path: Path, output_base_dir: Path) -> None:
    image_path = Path(image_path)
    output_base_dir = Path(output_base_dir)
    ensure_output_dirs(output_base_dir)

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Skipped unreadable file: {image_path}")
        return

    blue_line_prior = build_blue_line_prior(img)
    stroke_protect = build_stroke_protection_mask(img)

    dropout_gray = blue_dropout_grayscale(img)

    # Inpaint only likely blue ruling regions, excluding protected dark strokes.
    inpaint_mask = cv2.bitwise_and(blue_line_prior, cv2.bitwise_not(stroke_protect))
    if USE_INPAINT_FOR_COLOR_LINES and int(np.count_nonzero(inpaint_mask)) > 0:
        dropout_gray = cv2.inpaint(dropout_gray, inpaint_mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)

    words_inv = build_words_binary(dropout_gray)

    residual_lines = detect_residual_long_lines(words_inv)
    color_lines_in_binary = cv2.bitwise_and(words_inv, blue_line_prior)
    line_candidates = cv2.bitwise_or(residual_lines, color_lines_in_binary)

    # Remove only unprotected candidate-line pixels.
    line_to_remove = cv2.bitwise_and(line_candidates, cv2.bitwise_not(stroke_protect))

    words_inv_clean = words_inv.copy()
    words_inv_clean[line_to_remove > 0] = 0
    second_pass = cv2.bitwise_and(detect_residual_long_lines(words_inv_clean), cv2.bitwise_not(stroke_protect))
    words_inv_clean[second_pass > 0] = 0
    line_to_remove = cv2.bitwise_or(line_to_remove, second_pass)

    words_inv_clean, thin_fragment_mask = remove_thin_rule_fragments(words_inv_clean, stroke_protect)
    line_to_remove = cv2.bitwise_or(line_to_remove, thin_fragment_mask)
    words_inv_clean = remove_small_components(words_inv_clean, MIN_TEXT_AREA)

    words_only = cv2.bitwise_not(words_inv_clean)
    cleaned = create_cleaned_page(img, dropout_gray, words_inv_clean, line_to_remove)

    stem = image_path.stem
    cleaned_path = output_base_dir / "cleaned" / f"{stem}_cleaned.png"
    words_only_path = output_base_dir / "words_only" / f"{stem}_words_only.png"
    line_mask_path = output_base_dir / "line_masks" / f"{stem}_line_mask.png"

    cv2.imwrite(str(cleaned_path), cleaned)
    cv2.imwrite(str(words_only_path), words_only)
    cv2.imwrite(str(line_mask_path), line_to_remove)

    if ENABLE_WORD_CROPS:
        crop_count = crop_word_entries(words_only, output_base_dir / "crops", stem)
        print(f"Processed: {image_path.name} | crops: {crop_count}")
    else:
        print(f"Processed: {image_path.name}")


def process_all_images(input_dir="data/raw", output_dir="data/processed") -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        print(f"Input folder not found: {input_dir}")
        return

    allowed_suffixes = {".jpg", ".jpeg", ".png"}
    image_files = sorted(
        [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed_suffixes]
    )

    if not image_files:
        print(f"No images found in: {input_dir}")
        return

    for image_file in image_files:
        remove_ruled_lines_from_image(image_file, output_dir)

    print("\nDone.")
    print(f"Cleaned images:    {output_dir / 'cleaned'}")
    print(f"Words-only images: {output_dir / 'words_only'}")
    print(f"Line masks:        {output_dir / 'line_masks'}")
    if ENABLE_WORD_CROPS:
        print(f"Crops:             {output_dir / 'crops'}")
