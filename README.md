# Real-Time Face Emotion Detection

An end-to-end pipeline that trains a CNN on FER2013 to classify 7
emotions and runs it live on a webcam feed with OpenCV.

## Project structure

```
emotion-detector/
├── data/                  # put fer2013.csv here
├── models/                # trained models get saved here
├── src/
│   ├── data_loader.py     # loads FER2013, computes class weights
│   ├── model.py           # CNN architecture
│   ├── train.py           # training loop w/ class weighting + early stopping
│   └── realtime_app.py    # webcam demo
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Get the dataset

Download `fer2013.csv` from Kaggle:
https://www.kaggle.com/datasets/msambare/fer2013

Place it at `data/fer2013.csv`. It has 35,887 rows: 48x48 grayscale
faces labeled with one of 7 emotions (Angry, Disgust, Fear, Happy,
Sad, Surprise, Neutral), and is already split into Training /
PublicTest / PrivateTest.

FER2013 is famously imbalanced — Happy has roughly 16x more examples
than Disgust — which is why `train.py` uses `class_weight="balanced"`
by default (see `data_loader.get_class_weights`).

## Trained model included

`models/emotion_model.h5` in this package is an **already-trained**
model — trained on your uploaded FER2013 dataset (folder-of-images
format), 17 epochs, lightweight CNN (`build_emotion_cnn_light` in
`model.py`, ~685K params, tuned for CPU-only training).

**Test set results (7,178 held-out images):**
- Overall accuracy: **49.2%**
- Macro F1: 0.45

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Angry | 0.38 | 0.38 | 0.38 | 958 |
| Disgust | 0.26 | 0.49 | 0.34 | 111 |
| Fear | 0.31 | 0.22 | 0.26 | 1024 |
| Happy | 0.73 | 0.71 | 0.72 | 1774 |
| Sad | 0.45 | 0.29 | 0.35 | 1247 |
| Surprise | 0.48 | 0.81 | 0.60 | 831 |
| Neutral | 0.44 | 0.48 | 0.46 | 1233 |

Class weighting is doing real work here: Disgust has only 111 test
images (16.6x fewer than Happy) yet still gets 49% recall instead of
being predicted away entirely, which is what happens without weighting.
Happy and Surprise are the strongest classes; Fear and Sad are the
hardest, which is typical for FER2013 since those two are the most
visually confusable with each other and with Neutral.

You can retrain from scratch or continue past epoch 17 with the
resumable training script:
```bash
python run_training_chunk.py 2   # trains 2 more epochs, checkpoints, exits
```
Run it repeatedly to keep extending training — it resumes from
`models/emotion_model.h5` and `models/state.json` each time, and
automatically halves the learning rate after 2 non-improving epochs.
Full history is appended to `models/log.jsonl`.

## 2. Train from scratch (CSV format)

```bash
python src/train.py --epochs 60 --batch_size 64 --patience 8
```

Key flags:
- `--patience` — early stopping patience on validation loss
- `--no_class_weights` — disable class weighting, useful for an
  ablation run to see how much it's actually helping
- `--output` — where to save the `.h5` model (default `models/emotion_model.h5`)

The script prints per-class precision/recall/F1 at the end, which is
the number to watch for minority classes like Fear and Disgust — plain
accuracy alone will hide whether the model has just learned to
predict "Happy" and "Neutral" most of the time.

Roughly what to expect on a from-scratch CNN like this one:
overall accuracy in the mid-50s to low-60s%. Human agreement on
FER2013 labels is itself only around 65%, so that's close to the
practical ceiling without transfer learning or ensembling.

## 3. Run the live demo

```bash
python src/realtime_app.py --model models/emotion_model.h5
```

This opens your default webcam, detects faces with a Haar cascade,
crops + resizes each detected face to 48x48, and overlays:
- a bounding box colored per predicted emotion
- the top prediction with confidence %
- a live bar chart of all 7 class probabilities

Press `q` to quit. Use `--camera 1` if you have multiple webcams and
need to select a different index.

## Notes on iterating

If you're following the same "hypothesis test per run" approach
described in the write-up, the parts of this codebase worth varying
between iterations are:
- `--patience` and `--lr` in `train.py` (learning rate / early stopping)
- the class weights themselves — try scaling `get_class_weights`
  output, or hand-tuning specific classes like Fear/Disgust upward
- augmentation strength in `train.py`'s `ImageDataGenerator` block
- model depth/width in `model.py` if you have GPU budget to spare

Log each run's config + resulting per-class F1 somewhere (a CSV or
even just commit messages) so you can actually compare iterations
instead of just remembering the last one that felt better.

---

## 👩‍💻 Author

**Midhuna Varshini S.P.**  
Final Year Student | Machine Learning Enthusiast  
