# Devpost Submission Draft

Copy each section into the Devpost form. The required elements from problem
statement §5.5.1 (approach, tools, models, libraries, datasets) are all here.
Replace the video link placeholder before submitting.

---

## Inspiration / The problem as we found it

The problem statement asks for AIGC detection that survives compression, blur,
cropping and rescaling — because that's what actually happens to an image
between generation and your feed. But when we measured our own training data
before writing a single line of model code, we found the real enemy wasn't the
transforms. It was **shortcuts**.

Two of them, both measured, not assumed:

1. **Synthetic images are smoother.** FLUX outputs carry 41% less
   high-frequency energy than real photos. Cheap signal on clean data — and
   Gaussian blur erases it, which is exactly the failure mode the judges test.
2. **Compression history leaks the label.** SID_Set's real images are
   Flickr-sourced (already JPEG-compressed); its fakes are pristine PNGs. A
   single hand-crafted 8×8 blockiness feature — no learning at all — separates
   the classes at **AUROC 0.830**. A network trained naively on this data
   would report ~99% validation accuracy while having learned nothing but
   "JPEG artifacts ⇒ real", then invert the moment anyone compresses a fake.

We also audited the reference evaluation set and found its `default` config is
separable by image size alone (every real is exactly 200×200; no fake is —
AUROC 1.000 with no model). So we report our headline numbers on the
resolution-matched `laion_matched` config, where nothing but the actual
detection signal can score.

## What it does

`predict.py` takes any directory of images and outputs, for each one, a
calibrated confidence in [0,1] that it is AI-generated — as the required JSON
(`image_path`, `pred`). It never crashes on a corrupt file (that image gets
0.5 and a warning), handles EXIF rotation, greyscale/CMYK, alpha channels and
animated formats, and runs on CPU if no GPU is present.

A Gradio demo lets you upload an image and apply any of the 16 judged
transforms (JPEG q30–90, blur σ0.5–2.0, resize 0.25–0.5×, noise σ0.02–0.10,
±20% colour jitter, 80% crop) to watch the prediction hold steady.

## How we built it

**One model, ~1,000 trained parameters.** A frozen CLIP ViT-L/14 vision tower
(303M params — well under the 2B limit, asserted in code) turns each image
into a 1024-d feature; a linear SVM draws one hyperplane through that space.
The backbone never receives a gradient — deliberately. Following Ojha et al.
(CVPR 2023) and Cozzolino et al. (CVPRW 2024), a fine-tuned network becomes
asymmetrically tuned to its training generator and dumps unseen generators
into the "real" class; a frozen general-purpose feature space stays linearly
separable across generators. Our train→test gap is FLUX → DALL·E 3, so this
property is the whole ballgame.

**Augmentation is the engineering, not a garnish.** Every training image —
both classes equally — is randomly JPEG re-encoded (QF 30–95), resized,
cropped, jittered, noised, and occasionally blurred, composed rather than
applied in isolation. This is what neutralises the compression-history
shortcut: our blockiness probe drops from AUROC 0.830 to **0.498** (chance)
after augmentation. We verified that *before* training, so the robustness is
designed in, not discovered by accident.

**Evaluation is pre-registered.** We fixed a 16-cell transform grid, four
metrics (AUROC, accuracy at a threshold calibrated once on clean validation
and never re-tuned, TPR@1%FPR, TPR@5%FPR), and numeric targets *in advance*,
anchored to published results — then ran the ablation.

## Results

| Metric | Pre-registered target | Achieved |
|---|---|---|
| Clean in-distribution AUROC | > 0.95 | **1.000** |
| Worst cell of the 16-transform grid | > 0.85 | **0.995** |
| `laion_matched` (unseen generator, headline) | > 0.80 | **0.952** |
| `cross_generator` (4 unseen generators) | > 0.75 | **0.845** |
| Augmentation ablation delta | > +0.05 | **+0.060** |

The ablation is the result we're proudest of: identical architecture, identical
data, one head trained with the augmentation pipeline and one without. The
augmented head wins by +0.060 AUROC on unseen generators, and on the harshest
grid cells at the fixed threshold the gap is dramatic — noise σ0.10 accuracy
**0.772 → 0.967**, JPEG q30 **0.939 → 0.982**. That is quantified evidence the
robustness was engineered, not incidental. Our 0.952 on the unseen-generator
condition also exceeds the comparable published reference (Cozzolino et al.,
0.821).

We report TPR at 1% FPR because that's the operational number: a platform
cannot flag one in twenty real photos. At 1% false positives on unseen
generators we still catch 46.5% of fakes (76.9% at 5% FPR) — and we state that
plainly rather than hiding behind accuracy.

Full per-cell table: `docs/RESULTS.md`. Representative false positives and
negatives with rendered contact sheets: `docs/error_analysis/`.

## Real-world feasibility

- **Training costs ~15 minutes of T4 time, total.** The frozen backbone runs
  once per image; everything downstream operates on cached 1024-d vectors.
- **The deployed artifact is a 9 KB weight vector** on top of a standard,
  widely-served backbone. Retraining for a new generator is a linear fit —
  seconds — so the response cycle to a new image generator is bounded by data
  collection, not engineering.
- Thresholds are a deployment-surface decision (strict for ranking demotion,
  lenient for user-facing labels); we expose the raw confidence for exactly
  that reason.
- What we did *not* build, stated honestly: no serving infrastructure, no
  video modality, no A/B framework.

## Development tools

VSCode (WSL2/Ubuntu) for development · Kaggle Notebooks (T4 GPU) for feature
extraction and training · Git/GitHub for collaboration.

## Models and APIs

`openai/clip-vit-large-patch14` (vision tower only, frozen, 303M params) via
Hugging Face · scikit-learn `LinearSVC` head (~1K trained params). Total well
under the 2B-parameter limit, asserted at model load.

## Libraries and frameworks

PyTorch · Hugging Face `transformers` + `datasets` + `huggingface_hub` ·
scikit-learn · Pillow · NumPy · Gradio · joblib · Matplotlib.

## Datasets and assets

- **Training:** 12,000-image balanced subset of
  [SID_Set](https://huggingface.co/datasets/saberzl/SID_Set) (6,000 real from
  OpenImages, 6,000 FLUX-generated; the tampered class excluded as a
  localization task). Saved PNG, centre-cropped, never resampled.
- **Evaluation only, never trained on:**
  [`techjam-aigc/wildfake-eval-subset`](https://huggingface.co/datasets/techjam-aigc/wildfake-eval-subset)
  (`laion_matched` and `cross_generator` configs — DALL·E 3, Midjourney v5,
  SDXL, GigaGAN vs real photos).

## Challenges we ran into

- Discovering that PNG-converting the dataset does **not** remove compression
  history — JPEG blocking lives in the pixels, not the container. The fix
  (random re-encode of both classes) came from measuring, not guessing.
- Kaggle's `transformers` build silently ignores `output_hidden_states`, so we
  capture the penultimate CLIP layer with a forward pre-hook instead —
  verified bit-identical, and now version-independent.
- The reference eval's `default` config being trivially gameable by image size
  — which turned into one of our sharpest findings rather than a bug in our
  numbers.

## What's next

Late fusion with a pretrained low-level forensic detector (published gain:
+3.6 AUC on top of CLIP features) · larger frozen backbones (ViT-H/14 at 986M
still fits the budget) · per-surface threshold calibration against a live
false-positive budget.

## Links

- **GitHub:** https://github.com/Gohkusan/5alaphas
- **Demo video:** [YOUTUBE LINK — replace before submitting]
