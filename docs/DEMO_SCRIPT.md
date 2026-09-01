# Demo Video Script — Kaggle Notebook Walkthrough

Target length: **3–4 minutes**. Timings below are guides, not rules.

Delivery notes:
- Have the notebook **already run** before recording. Narrate over completed
  output rather than waiting on a 15-minute training cell.
- Speak to *why* each cell exists, not what the code literally says. Judges can
  read code; they cannot read your reasoning.
- The two moments that win points are **Cell 5's result** and **the ablation
  comparison**. Everything before those is setup — keep it brisk.

---

## 0. Cold open (0:00–0:20)

> "Most AI-image detectors score beautifully on clean benchmarks and fall apart
> on real uploads — because by the time an image reaches a feed it's been
> re-compressed, cropped and auto-enhanced.
>
> This is VerifAI. It holds 0.995 AUROC across every transform we tested, and
> 0.952 on a generator it has never seen. Here's how it runs, end to end."

*On screen: the notebook, scrolled to the top.*

---

## 1. Setup cells — Cells 1, 1b, 2 (0:20–0:50)

Move quickly. This is plumbing, and dwelling on it costs you time you need later.

> "First three cells are environment. We clone the repo, install dependencies,
> and point the HuggingFace cache at Kaggle's scratch disk so a multi-gigabyte
> model download doesn't eat our 20GB working quota.
>
> Then we copy in the training data — 12,000 images we prepared earlier: 6,000
> real photographs, 6,000 AI-generated. Balanced on purpose."

*Highlight: the `HF_HOME` line, and the `copytree` from `/kaggle/input`.*

---

## 2. GPU + data sanity checks — Cells 3, 4 (0:50–1:10)

> "Two checks before we spend any GPU time. First, confirm CUDA is actually
> visible — a T4 in this case. Second, confirm the data copied correctly: 6,000
> and 6,000.
>
> These take two seconds and they've each saved us a wasted run."

*On screen: `cuda available: True`, then the two counts.*

**Optional beat if you want to show engineering judgment:**

> "We learned this the hard way — Kaggle's `transformers` build silently ignores
> the flag that exposes CLIP's intermediate layers, so our first run crashed
> after loading every image. We now capture that layer with a forward hook
> instead, which works regardless of library version."

---

## 3. Training — Cell 5 (1:10–2:00) ← **the important one**

This is where you explain the architecture. Slow down here.

> "Now the model. And the surprising thing is how little of it is trained.
>
> We use CLIP ViT-Large as a **frozen** feature extractor — 303 million
> parameters, none of which receive a gradient. Each image becomes a 1024-dimensional
> vector. The only thing we train is a linear SVM on top: about a thousand
> parameters, one hyperplane.
>
> That's deliberate, not a shortcut. A network fine-tuned end-to-end becomes
> tuned to *its own* training generator — and dumps anything unfamiliar into the
> 'real' bucket. Our training fakes come from FLUX; the evaluation set uses
> DALL·E 3. A frozen, general-purpose feature space never learned that bias, so
> real and fake stay separable across generators it's never seen.
>
> Practically, it means the backbone runs **once per image**, we cache the
> vectors, and fitting the classifier takes seconds. Total GPU cost for this
> entire project: about fifteen minutes."

*On screen: `backbone params=303,179,776 device=cuda`, then the `val_acc` lines.*

**Then the ablation setup — this is the payoff, flag it clearly:**

> "Notice it trains **two** heads. Identical architecture, identical data — one
> with our augmentation pipeline, one without. That comparison is the core
> experiment, and you'll see why in a moment."

---

## 4. Why augmentation — the shortcut story (2:00–2:40)

Best told over the training cell output or a slide. This is your Problem Insight
material and it's the most distinctive thing in the submission.

> "Before we trained anything, we measured our own data — and found it leaked
> the answer twice over.
>
> The AI images are 41% smoother than real photos. Tempting signal, except blur
> destroys it — which is exactly what we're graded on.
>
> Worse: the real images came from Flickr and were already JPEG-compressed. The
> fakes were pristine PNGs. A single hand-written statistic measuring JPEG
> blocking — no machine learning at all — separates the two classes at **AUROC
> 0.830**. A model trained naively would hit 99% validation accuracy having
> learned nothing but 'JPEG artifacts means real,' then invert the moment
> somebody compressed a fake.
>
> So we re-encode **every** image, both classes, at a random JPEG quality before
> it reaches the model. That drops the shortcut to 0.498 — pure chance. We
> verified that *before* training, so the robustness is designed in, not hoped
> for."

---

## 5. Evaluation — Cell 6 (2:40–3:20)

> "Evaluation runs both heads across a fixed 16-cell grid — JPEG quality 90 down
> to 30, blur, resize, noise, colour jitter, cropping — plus two held-out sets
> using generators we never trained on.
>
> One rule we held ourselves to: the decision threshold is calibrated **once**
> on clean validation data and never re-tuned per transform. Re-tuning would
> hide exactly the failure we're testing for."

*Open `docs/RESULTS.md` on screen.*

> "Clean AUROC is 1.000. The worst cell out of all sixteen is 0.995. And on
> `laion_matched` — DALL·E 3 images against real photographs, resolution-matched
> so nothing but genuine signal can score — we get **0.952**.
>
> Every one of those targets was written down *before* we ran the experiment."

**The ablation — deliver this as the conclusion:**

> "And here's the comparison. Augmented versus not, on unseen generators:
> **0.952 against 0.920**. On four generators at once: **0.845 against 0.785**.
>
> At the fixed threshold the harsh cells swing hardest — under heavy noise,
> accuracy goes from **0.772 to 0.967**.
>
> That's the whole argument in one number: the robustness is engineered, and we
> can prove it."

---

## 6. Error analysis + the deliverable — Cell 7, predict.py (3:20–3:50)

> "We also render the model's worst mistakes — highest-confidence false
> positives and negatives — because a detector you can't interrogate isn't
> deployable."

*Show a contact sheet from `docs/error_analysis/`.*

> "And the actual deliverable is a script: point it at any folder of images, get
> back a confidence score per image as JSON. It handles corrupt files, EXIF
> rotation, greyscale, truncated downloads — anything a real image directory
> throws at it. Runs on CPU if there's no GPU."

*Run `predict.py` live on a small folder, or show the JSON output.*

---

## 7. Close (3:50–4:00)

> "One frozen backbone, a nine-kilobyte classifier, fifteen minutes of GPU. It
> holds up under everything the brief asks for, and generalises to generators it
> has never seen.
>
> Retraining for a new generator is a linear fit — seconds. Which is what makes
> this a real platform defence rather than a snapshot in time."

---

## Numbers cheat-sheet (do not misquote these)

| Claim | Value |
|---|---|
| Backbone params | 303,179,776 (frozen) |
| Trained params | ~1,025 |
| Clean val AUROC | 1.000 |
| Worst cell of 16 (aug) | 0.995 (noise σ0.10) |
| `laion_matched` aug / noaug | 0.952 / 0.920 |
| `cross_generator` aug / noaug | 0.845 / 0.785 |
| Noise σ0.10 accuracy, aug / noaug | 0.967 / 0.772 |
| JPEG q30 accuracy, aug / noaug | 0.982 / 0.939 |
| Blockiness shortcut, before / after | 0.830 / 0.498 |
| TPR @ 1% FPR (unseen generators) | 46.5% |
| Total GPU time | ~15 min |
