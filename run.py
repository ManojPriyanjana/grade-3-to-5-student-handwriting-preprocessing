from pathlib import Path
from src.remove_ruled_lines import process_all_images


def create_project_folders():
    folders = [
        Path("data/raw"),
        Path("data/processed/cleaned"),
        Path("data/processed/words_only"),
        Path("data/processed/line_masks"),
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)

    print("Folder structure is ready.")


if __name__ == "__main__":
    create_project_folders()
    process_all_images("data/raw", "data/processed")