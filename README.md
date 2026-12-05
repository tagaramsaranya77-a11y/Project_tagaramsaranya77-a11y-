# Next-step prediction in visual stories (StoryReasoning)

**Module:** Deep Neural Networks and Learning Systems (55-710365) · **Assignment:** Multimodal sequence modelling

## 1. Summary
Given the first *K* (image, text) frames of a movie-style story, the model predicts frame *K+1*: its **description** (LSTM decoder, teacher forced, greedy at test time) and its **image embedding** (regression onto frozen ResNet18 features, evaluated by retrieval).

**Innovation.** The baseline fuses each frame with *concatenation*. The improved model uses (i) **bidirectional cross-attention** between the words of a frame and the 7x7 grid of image regions, and (ii) a symmetric in-batch **InfoNCE** loss on the predicted image embedding. Four variants (baseline, +InfoNCE, +cross-attention, both) are trained with 3 seeds each so each change can be assessed separately.

> **Results:** run `experiments.ipynb`; it writes `results/summary.md` (metrics and confidence intervals) and all figures. Paste those tables into Section 6 before submitting. The numbers here must come from *your* run.

## 2. Data
`daniel3303/StoryReasoning` (Oliveira & Matos, 2025): movie-frame stories with grounded text. The notebook streams the dataset, keeps stories with 4-10 frames and non-empty text for every frame, samples 200 (seed 42) and splits **by story** 160/20/20. Each story of *n* frames yields *n-1* prefix examples, so train/val/test contain a few hundred to ~1k prefixes each (exact counts are printed by the notebook). Grounding tags (`<gdo>`, `<gda>`, `<gdl>`) are stripped, the vocabulary comes from training text only (min frequency 2), and frame text is truncated at 64 tokens.

## 3. Architecture
| Stage | Implementation |
|---|---|
| Visual encoder | ResNet18 (ImageNet), **frozen**, run once; 7x7x512 grid (+ its mean) cached |
| Text encoder | Embedding + LSTM with sequence packing |
| Fusion | **baseline:** `[pooled image ; final text state] -> Linear -> ReLU`. **improved:** words->regions and regions->words multi-head attention (4 heads), residual + LayerNorm, masked mean-pool, concat -> Linear -> ReLU |
| Sequence model | LSTM over fused frames (packed, masked) |
| Attention | Bahdanau additive attention over the history; context = tanh(W[last state ; attended]) |
| Decoders | LSTM text decoder (context as initial state); MLP image-embedding predictor |
| Losses | token cross-entropy + `lambda_img` x cosine loss (+ `lambda_nce` x InfoNCE for NCE variants) |

Image targets are standardised with training-set mean/std. Early stopping and checkpoint choice use *text loss + cosine loss* on validation for **every** variant, so variants with and without InfoNCE are selected by the same criterion.

## 4. Pre-registered hypothesis
- **H0:** `xattn_nce` shows no difference from `baseline` in BLEU-4, perplexity or retrieval top-1.
- **H1:** `xattn_nce` has higher BLEU-4 and top-1 retrieval and lower perplexity.

Decision rule (fixed beforehand): metrics averaged over 3 seeds; a cluster bootstrap over test **stories** (5000 resamples, paired) gives 95% intervals; H1 is supported for a metric only if its interval excludes 0 in the predicted direction. Pre-registration posted on Blackboard on: `<date / link>`.

## 5. Evaluation
Perplexity (teacher-forced, token-weighted), BLEU-4 (greedy generation, smoothed sentence BLEU), retrieval top-1/top-5 of the true next frame among all test targets (chance = 1/N), and collapse diagnostics (std and mean pairwise cosine of predicted embeddings). Retrieval and BLEU are noisy at this test size; differences of one or two retrieved items are not meaningful, which is why intervals are reported.

## 6. Results
*Paste `results/summary.md` here, then interpret honestly: which intervals exclude 0, which ablation drives any change, and whether collapse diagnostics moved.*

![val curves](results/val_curves.png) ![collapse](results/collapse.png)

## 7. Explainability
1. **History attention** (`results/attn_history_*.png`): average additive-attention weight by distance from the prediction point.
2. **Attention-necessity check:** losses with learned vs uniform history weights (printed in the notebook).
3. **Word -> region cross-attention maps** (`results/region_attn_*.png`) for the improved model.

*Add 2-3 sentences of interpretation. Attention weights show where the model looks, not proof of causal importance; the uniform-weights check is a first sanity test.*

## 8. Limitations
Small data (200 stories), frozen ImageNet features, word-level vocabulary, greedy decoding, and image "generation" is embedding prediction rather than pixel synthesis. The improved model also sees the spatial grid while the baseline sees only the pooled vector, so the cross-attention contrast includes that extra information. Only 20 test stories, so conclusions are tentative.
An 8B model (`daniel3303/QwenStoryteller`) is provided as an optional qualitative reference only; it was trained on this dataset and is not a comparable baseline.

## 9. How to run (Google Colab)
1. Upload this folder to `MyDrive/story_project/` (or change `PROJECT_ROOT` in the notebook).
2. Runtime → GPU; open `experiments.ipynb`; run all cells in order. The first cell installs `requirements.txt`; the dataset is streamed from HuggingFace (run `notebook_login()` only if asked).
3. Outputs go to `results/` (checkpoints, per-run metrics, figures, `summary.md`). Re-running reuses checkpoints; delete `results/<variant>` after changing `config.yaml`.
4. All hyper-parameters live in `config.yaml`; seeds are fixed.

## 10. Repository
```
config.yaml  requirements.txt  README.md  experiments.ipynb
src/  utils.py (data, text, features, datasets)  model.py  train.py  explain.py
results/  figures, tables, per-run metrics
```

## References
- Oliveira, D. A. P. and Matos, D. M. de, 2025. StoryReasoning Dataset: Using Chain-of-Thought for Scene Understanding and Grounded Story Generation. arXiv:2505.10292.
- He, K., Zhang, X., Ren, S. and Sun, J., 2016. Deep residual learning for image recognition. CVPR.
- Hochreiter, S. and Schmidhuber, J., 1997. Long short-term memory. Neural Computation, 9(8).
- Bahdanau, D., Cho, K. and Bengio, Y., 2015. Neural machine translation by jointly learning to align and translate. ICLR.
- Vaswani, A. et al., 2017. Attention is all you need. NeurIPS.
- van den Oord, A., Li, Y. and Vinyals, O., 2018. Representation learning with contrastive predictive coding. arXiv:1807.03748.
- Papineni, K. et al., 2002. BLEU: a method for automatic evaluation of machine translation. ACL.
