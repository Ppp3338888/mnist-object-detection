# MNIST Object Detection (Classification + Bounding Box Localization)

Each MNIST digit (28x28) is randomly pasted onto a 75x75 blank canvas. The model
learns to:
1. Classify which digit (0–9) it is
2. Regress the bounding box (xmin, ymin, xmax, ymax) around it

## Requirements

- Python **3.11** (TensorFlow 2.18.0 does not support Python 3.13+)
- See `requirements.txt` for pinned package versions

## Setup

```bash
# Create a virtual environment with Python 3.11
python3.11 -m venv mnist_env
source mnist_env/bin/activate   # on Windows: mnist_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Run

```bash
python mnist_object_detection.py
```

On first run, the MNIST dataset (~11MB) will download automatically to
`~/tensorflow_datasets/`. Training runs for 20 epochs and may take a while on
CPU (no GPU required, just slower).

## Outputs

The script saves three PNG files to the working directory:

- `sanity_check_training.png` — sample of training digits with true bounding boxes
- `training_curves.png` — loss / accuracy / MSE curves over training
- `final_predictions.png` — validation digits with true (green) vs predicted (red) boxes and IoU scores

## Results

After training for 20 epochs, the model reaches near-perfect classification
accuracy and low bounding box error on validation data:

![Training curves](training_curves.png)

- **Classification accuracy** climbs to ~0.98+ for both train and validation,
  with no overfitting (the two lines track closely).
- **Classification loss** drops sharply and flattens near 0.
- **Bounding box MSE** stays very low — normalized coordinates are in the
  0–1 range, so the curve looks flat near zero on this scale.

Sample training digits with their true bounding boxes (sanity check before training):

![Sanity check](sanity_check_training.png)

Final predictions on validation data — predicted labels in black (red if
wrong), true boxes in green, predicted boxes in red, with IoU (box overlap)
scores per example:

![Final predictions](final_predictions.png)

Most predicted labels match the true digit, and IoU scores mostly land
between 0.55 and 0.88 — a couple below the 0.6 threshold (shown in red),
which is a normal spread for a simple CNN trained this briefly.

## Notes

- If you see a Google Cloud authentication warning on startup, it's harmless —
  TFDS attempts to check for cloud-hosted data (`try_gcs=True`) and silently
  falls back to a normal download. No credentials or tokens are needed.
- Dependency versions are pinned deliberately (especially `protobuf` and
  `tensorflow-metadata`) to avoid resolver conflicts with `tensorflow-datasets`.
