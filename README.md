# Next-step prediction in visual stories (StoryReasoning)

**Module:** Deep Neural Networks and Learning Systems (55-710365) · **Assignment:** Multimodal sequence modelling

## 1. Summary
Given the first *K* (image, text) frames of a movie-style story, the model predicts frame *K+1*: its **description** (LSTM decoder, teacher forced, greedy at test time) and its **image embedding** (regression onto frozen ResNet18 features, evaluated by retrieval).

**Innovation.** The baseline fuses each frame with *concatenation*. The improved model uses (i) **bidirectional cross-attention** between the words of a frame and the 7x7 grid of image regions, and (ii) a symmetric in-batch **InfoNCE** loss on the predicted image embedding. Each of the 4 variants (baseline, +InfoNCE, +cross-attention, both) is trained with 3 seeds, allowing for a separate assessment of each variant.

> **Results:** run `experiments.ipynb`; writes `results/summary.md` (metrics+confidence intervals) and all figures. Copy and paste those tables into Section 6 before turning them in. The numbers listed here should be from actual race.

## 2. Data
`daniel3303/StoryReasoning` (Oliveira & Matos, 2025): Based on text, create stories about movie frames. The notebook streams the dataset, retains stories having 4-10 frames and frames with full-length text (keeps 160/20/20 for 200 samples with random sampling seed 42).  Each story of *n* frames yields *n-1* prefix examples, so train/val/test contain a few hundred to ~1k prefixes each (exact counts are printed by the notebook). Grounding tags (`<gdo>`, `<gda>`, `<gdl>`) are stripped, the vocabulary comes from training text only (min frequency 2), and frame text is truncated at 64 tokens.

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
Perplexity (teacher-forced, token-weighted), the BLEU-4 score for using an artificially generated sentence (smoothed sentence BLEU), the percentile of the correct next frame amongst all test targets (chance = 1/N), and the collapse diagnostics (std and mean pairwise cosine of predicted embeddings). Retrieval and BLEU are noisy at this test size, their differences do not really matter because they are +/- 1 or 2 retrieved items; thus intervals are reported.

## 6. Results
*Copy and paste the `results/summary.md` here and then interpret candidly: if there are any intervals that are missing with 0 set as the ablation, do any current intervals remain fixed with ablation, and did the collapse diagnostics shift, Check it.*

![val curves](results/val_curves.png) ![collapse](results/collapse.png)

## 7. Explainability
1. **History attention** (`results/attn_history_*.png`): average additive-attention weight of the neuron directly closest to the prediction point.
2. **Attention-necessity check:** Losses with learned and uniform history weights (found in printed notebook).
3. **Word -> region cross-attention maps** (`results/region_attn_*.png`) of the improved model.

*Add 2-3 sentences of interpretation. Attention weights show where the model looks, not proof of causal importance; the uniform-weights check is a first sanity test.*

## 8. Limitations
Small data (200 stories), image “generation” is embedding predictions, not synthesizing pixels, frozen ImageNet features, word-level vocabulary, and greedy decoding are strategies used. The other model also incorporates the spatial grid but not the baseline model, thus adding additional information to the contrast that incorporates the cross-attention. This is only 20 test stories and inferences are tentative.
An 8B model (`daniel3303/QwenStoryteller`) is included as an optional qualitative baseline only; it is a model trained on this dataset and not a comparable baseline

## 9. How to run (Google Colab)
1.	Copy this folder into `MyDrive/story_project/` (or anywhere else in the notebook).
2.	Please read the comments and run all cells in order in `experiments.ipynb`. These cells should be run in order, with the interpretation of the comments. The first cell is for installing `requirements.txt`; the dataset is streamed from HuggingFace and only use notebook_login() when prompted.
3.	Outputs will be written into results/ (checkpoints, per-run metrics, figure/ and `summary.md`). To re-run, reuse checkpoints (to delete `results/<variant>` after changing the `config.yaml file`).
4.	Tune all the hyperparameters in `config.yaml`, and set seeds as their value.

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
