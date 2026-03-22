# Handwriting Ruled-Line Removal (Sinhala Word Pages)

This project removes notebook ruling lines from scanned handwritten Sinhala word pages while preserving pencil handwriting as much as possible.

## Features

- Blue/cyan dropout style preprocessing for ruled paper
- Stroke-protection logic to avoid damaging pencil writing
- Residual long-line cleanup (horizontal and vertical)
- Outputs:
  - cleaned grayscale page
  - words-only binary page
  - line/debug mask
- Optional crop extraction of individual handwritten entries

## Project Structure

```text
handwriting_dataset_project/
  run.py
  requirements.txt
  src/
    remove_ruled_lines.py
  data/
    raw/
    processed/
      cleaned/
      words_only/
      line_masks/
      crops/            # optional (created only if enabled)
```

## Requirements

- Python 3
- `opencv-python`
- `numpy`

Install dependencies:

```powershell
pip install -r requirements.txt
```

## How To Run

From PowerShell:

```powershell
cd "c:\Users\Manoj Priyanjana\Desktop\GG 3-9\handwriting_dataset_project"
python run.py
```

`run.py` will:

1. Create missing output folders
2. Process all `.jpg`, `.jpeg`, `.png` files in `data/raw`
3. Save outputs to `data/processed`

## Output Files

For each input image like `01.jpg`, the script saves:

- `data/processed/cleaned/01_cleaned.png`
- `data/processed/words_only/01_words_only.png`
- `data/processed/line_masks/01_line_mask.png`

## Optional: Entry/Word Crops

If you also want cropped entry images:

1. Open `src/remove_ruled_lines.py`
2. Set:

```python
ENABLE_WORD_CROPS = True
```

3. Run again:

```powershell
python run.py
```

Crops will be saved in:

- `data/processed/crops`

## Tuning (Most Important First)

All tuning constants are at the top of `src/remove_ruled_lines.py`.

If faint ruled lines remain:

1. Decrease `BLUE_EXCESS_THRESHOLD`
2. Decrease `BLUE_RED_DIFF`
3. Decrease `MIN_LINE_LENGTH_PX` or `LINE_LENGTH_RATIO`
4. Increase `ADAPTIVE_C` slightly

If handwriting gets damaged:

1. Increase `PROTECT_NEUTRAL_TOL`
2. Decrease `PROTECT_DARK_OFFSET`
3. Increase `MIN_LINE_LENGTH_PX` (to be less aggressive)
4. Set `REMOVE_THIN_FRAGMENTS = False` (if needed)

## Notes

- Large scans can take noticeable time per page.
- Keep original files in `data/raw` unchanged and re-run after tuning.
