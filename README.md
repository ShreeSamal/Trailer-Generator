# Trailer Generator

AI-powered trailer/video generator built with Flask.

## Project Structure

- `app.py` – main Flask application (earlier iterations kept as `app2.py` – `app5.py`)
- `model.py` – model utilities/training logic
- `templates/` – HTML templates for the web UI
- `test.html` – static test page
- `requirements.txt` – Python dependencies
- `yolov5s.pt` – pre-trained YOLOv5s object detection weights
- `saved_vocabulary/` – tokenizer/vocabulary files used by the captioning models

## Setup

```bash
python -m venv env
env\Scripts\activate      # Windows
pip install -r requirements.txt
python app.py
```

## Notes

The large image-captioning weights in `saved_models/`
(`image_captioning_coco_weights.h5`, `image_captioning_transformer_weights_2.h5`)
are **not included** in this repository because they exceed GitHub's 100 MB file
limit. Re-train them via `model.py` or host them separately (e.g., cloud storage,
Git LFS) and place them in `saved_models/`.
