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

## Model Weights

The trained image-captioning weights are too large for git (>100 MB), so they
are attached to the [`model-weights` release](https://github.com/ShreeSamal/Trailer-Generator/releases/tag/model-weights)
of this repository:

- `saved_models/image_captioning_coco_weights.h5` (~204 MB)
- `saved_models/image_captioning_transformer_weights_2.h5` (~192 MB)

After cloning, fetch them once with:

```bash
python download_models.py
```

This places them in `saved_models/` automatically (no extra dependencies needed).

