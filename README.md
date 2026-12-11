<div align="center">

# STAVL-MR: Statement Verification Pretraining for Brain MRI Vision-Language Models

[![Paper](https://img.shields.io/badge/arXiv-2612.15988-b31b1b.svg)](https://arxiv.org/abs/2612.15988)&nbsp;
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-STAVL--MR-yellow.svg)](https://huggingface.co/Deepnoid/STAVL-MR)&nbsp;
[![Benchmark](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-MR--RATE--cFact-blue.svg)](https://huggingface.co/datasets/Deepnoid/MR-RATE-cFact)

</div>

## Introduction

**STAVL-MR** is a two-stage framework that learns clinically meaningful distinctions through statement
verification:

- **Stage 1 (text only)** — a report latent block and a statement verifier are trained jointly on text alone to verify report
  statements, single-attribute counterfactuals, and cross-report statements against a report.
- **Stage 2 (image-text)** — a multi-sequence MRI encoder predicts the report representations under latent alignment and
  supervision from the verifier, preserving these clinical distinctions in visual features.
- **Zero-shot inference** — for a multi-sequence brain MRI study and any free-text statement, the predicted report
  latent and the statement verifier give the probability that the statement is true.

## Updates

- **Coming soon:** Code and statement sets.
- **2026-12-11:** Paper, pretrained model and the MR-RATE-cFact benchmark released.

## Models

| Model | Backbone | Data | 🤗 Hub |
|---|---|---|---|
| STAVL-MR | V-JEPA 2 ViT-L/16 @ 256, 264 frames | MR-RATE | [Deepnoid/STAVL-MR](https://huggingface.co/Deepnoid/STAVL-MR) |

```bash
hf download Deepnoid/STAVL-MR --local-dir stavl-mr && cd stavl-mr
```

```python
from transformers import AutoModel, AutoTokenizer
from utils import model_inference   # helper of the model repository

model = AutoModel.from_pretrained("Deepnoid/STAVL-MR", trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained("Deepnoid/STAVL-MR")

# study/ : a brain MRI study, NIfTI files or DICOM folders
probs = model_inference("study/", ["There is Glioma.", "There is Cerebral infarction."], model=model, tokenizer=tokenizer)
```

- **Outputs:** `probs[i]` is the probability that statement `i` is true for the study.
- **Study:** the folder as it is; the series are assigned to T1, T1C, T2, FLAIR and SWI by their names. See the
  [model card](https://huggingface.co/Deepnoid/STAVL-MR#usage).
- The preprocessing is not deterministic: the registration (ANTs) samples the images at random.
- **Requirements:** `nibabel`, `scipy`, `SimpleITK`, `antspyx`, `brainles_hd_bet` and `monai`.

Results on the MR-RATE test split (5,550 studies, macro-AUROC over 37 findings):

| | Zero-shot | Linear probe |
|---|---|---|
| STAVL-MR | 0.835 | 0.890 |

## MR-RATE-cFact

A counterfactual zero-shot benchmark on the MR-RATE test split: 83,209 pairs of a finding statement and a
counterfactual of it with one clinical attribute changed (existence, laterality, location, signal or size), from
23,352 finding statements of 4,174 studies. The pairs, the evaluation script for any model and the protocol are in
[🤗 Deepnoid/MR-RATE-cFact](https://huggingface.co/datasets/Deepnoid/MR-RATE-cFact).

Results of the paper (accuracy at one threshold per model; Findings Acc. is the accuracy on the finding statements):

| Model | Existence AUROC | Laterality AUROC | Location AUROC | Signal AUROC | Size AUROC | Findings Acc. | Existence Acc. | Laterality Acc. | Location Acc. | Signal Acc. | Size Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| STAVL-MR | 0.928 | 0.778 | 0.776 | 0.956 | 0.859 | 0.820 | 0.864 | 0.700 | 0.663 | 0.880 | 0.766 |

## Citation

```bibtex
@article{yun2026stavlmr,
  title   = {STAVL-MR: Statement Verification Pretraining for Brain MRI Vision-Language Models},
  author  = {Yun, Hannah and Kim, Hyunwoong and Jeong, Taejin and Park, Junhyun and Jeon, Mingyeong and Lee, Seongeun and Park, Jonggwon},
  journal = {arXiv preprint arXiv:2612.15988},
  year    = {2026}
}
```

## License

| Component | License |
|---|---|
| Our code | [CC BY-NC 4.0](LICENSE) |
| STAVL-MR weights | CC BY-NC 4.0 |
| MR-RATE-cFact ([🤗 Deepnoid/MR-RATE-cFact](https://huggingface.co/datasets/Deepnoid/MR-RATE-cFact)) | CC BY-NC-SA 4.0, as [MR-RATE](https://huggingface.co/datasets/Forithmus/MR-RATE), from which it is derived |

- Files adapted from third-party code keep their license (file header).
- The image encoder is initialized from [V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) (MIT) and the
  text encoder is fine-tuned from
  [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) (Apache-2.0).
