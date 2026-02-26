# Lesion-Robust Fitzpatrick Skin Tone Classifier

**Purpose**: Fairness-auditing skin tone classifier for dermatological datasets.  
**Task**: Predict Fitzpatrick Scale I–VI on clinical images containing lesions, redness, and pathological discolouration — without learning disease signals.  
**Venue targets**: MICCAI, FAccT, CHIL.

---

## Problem Statement

Existing skin tone classifiers fail on clinical dermatology images because they were trained on evenly-lit, healthy skin. In clinical settings:

- **Erythema and redness** corrupt the A-channel / red channel, making FST I–III patients appear darker
- **Hyperpigmentation patches** inflate tone estimates for FST I–IV patients
- **Inflammatory lesions** activate texture features that correlate with disease, not ancestry-linked pigmentation

This pipeline addresses all three failure modes.

---

## Architecture Overview

```
Input (299×299 RGB)
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  LESION SUPPRESSION (Preprocessing)                 │
│  1. CLAHE (L-channel illumination normalisation)    │
│  2. LAB A-channel + YCbCr Cr redness mask           │
│  3. Attenuate masked regions (median fill / inpaint)│
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  INCEPTION-V3 BACKBONE (ImageNet pretrained)        │
│  ├─ Stem (Conv_1a → Mixed_5d)       [FROZEN]        │
│  ├─ Mixed_6a–6e  (mid blocks)       [trainable*]    │
│  ├─ Mixed_7a–7c  (late blocks)      [TRAINABLE]     │
│  └─ AuxLogits (training only)       [TRAINABLE]     │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  CHANNEL ATTENTION GATE (SE-style)                  │
│  Suppresses inflammation-correlated feature maps    │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  CLASSIFICATION HEAD                                │
│  Dropout(0.4) → Linear(2048→512) → BN → ReLU       │
│  → Dropout(0.3) → Linear(512→6)                    │
└─────────────────────────────────────────────────────┘
    │
    ▼
Fitzpatrick I–VI logits
```

*Mixed_6a–6e unfrozen at epoch 5 (progressive unfreezing curriculum)

---

## Lesion Suppression Strategy

### Why standard colour-space masking?

1. **Low computational cost**: No second neural network, runs in dataset `__getitem__`
2. **Interpretable**: Mask can be visually inspected and validated
3. **No additional labels required**: No lesion segmentation annotations needed

### LAB A-channel masking

The A-channel in CIELAB encodes the green–red axis. Erythema and acute inflammation produce A-values > ~+20 (OpenCV: > 148/255). We threshold this channel, apply morphological close+open operations to clean the mask, then replace flagged pixels with the per-channel median of unmasked skin.

```
mask = A_channel > 148   (redness threshold)
       + Cr_channel > 155 (YCbCr redness)
→ morphological close (9×9) to merge adjacent regions
→ morphological open (5×5) to remove noise
→ fill with median of healthy-skin pixels
```

### Attenuation strategies (configurable)

| Strategy | Description | Best for |
|----------|-------------|----------|
| `median_fill` | Replace with median of unmasked pixels | Fast, no artifacts |
| `inpaint` | OpenCV Navier-Stokes inpainting | Photorealistic, slower |
| `blur_blend` | Gaussian blur blended by mask alpha | Smooth transitions |

---

## Training Configuration

### Backbone justification (Inception-v3)

| Property | Relevance |
|----------|-----------|
| Multi-scale parallel convolutions (1×1, 3×3, 5×5) | Captures fine-grained texture AND global chrominance jointly |
| AuxLogits | Provides gradient signal to mid-layer features; crucial for ~10K sample regime |
| ImageNet pre-training | Encodes colour/texture priors; fine-tuning late layers re-specialises for ITA |
| ~24M params, accepts 299×299 | Better spatial resolution than ResNet-50 for colour gradients |
| Factorised convolutions | More parameter-efficient than plain ResNet under small-data constraints |

### Differential learning rates

```
Stem layers:    lr × 0.01   (nearly frozen, ImageNet priors preserved)
Mixed_6 blocks: lr × 0.1    (conservative mid-level adaptation)
Mixed_7 + head: lr × 1.0    (full adaptation)
```

### Loss function

```
L_total = L_CE(logits, y) + 0.3 × L_CE(aux_logits, y)
```

- **Weighted CE**: Inverse-frequency class weights corrects for FST I–III over-representation
- **Label smoothing (ε=0.1)**: Reduces overconfidence from noisy Fitzpatrick annotations
- **Ordinal CE** (optional): CORAL-style binary thresholds encode FST ordering constraint

---

## Validation Framework

### Primary metrics
- **Macro-F1**: Equal weight per FST class (primary; unaffected by imbalance)
- **Accuracy**: Secondary
- **Per-class F1**: FST I–VI separately

### Fairness metrics
- **Equitable Opportunity Gap (EO-Gap)**: max(acc_per_FST) − min(acc_per_FST) within each disease partition
- **Per-disease confusion matrix**: Identifies which diseases cause systematic tone mis-estimation
- **Three-partition accuracy**: Inflammatory vs. malignant vs. other

### Ablation axes
| Axis | Variants |
|------|----------|
| Lesion masking | none / lab / ycbcr / combined |
| Input | RGB / LAB channels / YCbCr channels |
| Freeze | stem-only / stem+mid6 / unfrozen |
| Loss | CE / label-smooth / ordinal |

### Baselines
1. **ITA threshold**: Chardon et al. (1991) cut-points on mean LAB values
2. **Colour histogram KNN**: k-NN on LAB colour histograms (feature engineering)
3. **Naive CNN**: ResNet-18 trained RGB without masking

---

## Usage

### Install

```bash
pip install -r requirements.txt
```

### Train

```bash
python -m fitzpatrick_classifier.train \
    --csv fitzpatrick17k.csv \
    --image_dir ./images \
    --output_dir ./runs/exp_01 \
    --suppress_method combined \
    --fill_strategy median_fill \
    --use_attention_gate \
    --epochs 50 \
    --batch_size 32 \
    --use_amp
```

### Ablation study

```bash
python -m fitzpatrick_classifier.train \
    --csv fitzpatrick17k.csv \
    --image_dir ./images \
    --output_dir ./runs/ablation_01 \
    --ablation
```

### Cloud (GCP T4 / TPU)

```bash
python -m fitzpatrick_classifier.train \
    --csv gs://my-bucket/fitzpatrick17k.csv \
    --image_dir gs://my-bucket/images \
    --output_dir ./runs/exp_01 \
    --gcs_bucket my-bucket \
    --use_amp \
    --num_workers 8
```

TensorBoard:
```bash
tensorboard --logdir ./runs/exp_01/tensorboard
```

---

## File Structure

```
fitzpatrick_classifier/
├── __init__.py
├── train.py                    ← main entrypoint
├── requirements.txt
├── data/
│   ├── __init__.py
│   └── dataset.py              ← Dataset, transforms, lesion suppression
├── models/
│   ├── __init__.py
│   └── inception_skin.py       ← Inception-v3 + attention gate + head
├── training/
│   ├── __init__.py
│   ├── losses.py               ← Weighted CE, ordinal CE, InceptionLoss
│   └── trainer.py              ← Training loop, scheduler, checkpointing
└── evaluation/
    ├── __init__.py
    └── evaluator.py            ← Metrics, fairness analysis, ablation runner
```

---

## Expected Performance

Based on Fitzpatrick17k dataset characteristics (~10K images, FST I–III skewed):

| Model variant | Expected macro-F1 |
|---------------|-------------------|
| Naive CNN (no masking) | 0.45–0.55 |
| + LAB masking | 0.55–0.65 |
| + Combined masking + attention | 0.62–0.70 |
| + Ordinal loss + full pipeline | 0.65–0.72 |

Performance on FST V–VI typically 5–15% lower than I–III due to class imbalance and annotation noise. Monitor EO-Gap per partition carefully.

---

## Label Noise Handling

Fitzpatrick17k labels were crowd-annotated and carry known noise (Groh et al. 2021). Mitigations implemented:

1. **Label smoothing (ε=0.1)**: Prevents overconfidence on noisy hard labels
2. **QC filter**: Drop `qc != 1` samples where annotators disagreed
3. **Fitzpatrick Centaur** (`fitzpatrick_centaur`): Can be used as an alternative label source for sensitivity analysis
4. **Ordinal loss**: Makes adjacent-class errors cheaper, reducing the effect of ±1 annotation disagreements

---

## Citation / References

- Groh et al. (2021). Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset. *CVPR Workshops*.
- Chardon et al. (1991). Skin colour typology and suntanning pathways. *Int J Cosmet Sci*.
- Cao et al. (2020). Rank Consistent Ordinal Regression for Neural Networks. *Pattern Recognition Letters*.
- Hu et al. (2018). Squeeze-and-Excitation Networks. *CVPR*.
