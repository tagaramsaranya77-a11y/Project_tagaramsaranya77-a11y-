### Test metrics (mean ± std over seeds)

| variant    | perplexity       | bleu4           | top1            | top5            | pred_std        | pair_cos        |
|:-----------|:-----------------|:----------------|:----------------|:----------------|:----------------|:----------------|
| baseline   | 62.9967 ± 0.3403 | 0.0341 ± 0.0062 | 0.0523 ± 0.0103 | 0.2314 ± 0.0294 | 0.1504 ± 0.0335 | 0.0826 ± 0.0194 |
| concat_nce | 62.6462 ± 0.1349 | 0.0261 ± 0.0064 | 0.0358 ± 0.0103 | 0.1983 ± 0.0243 | 0.0145 ± 0.0004 | 0.1009 ± 0.0030 |
| xattn      | 62.8554 ± 0.3805 | 0.0289 ± 0.0021 | 0.0303 ± 0.0078 | 0.1488 ± 0.0135 | 0.4715 ± 0.0192 | 0.1373 ± 0.0241 |
| xattn_nce  | 60.2225 ± 0.4695 | 0.0296 ± 0.0122 | 0.0441 ± 0.0237 | 0.2039 ± 0.0627 | 0.0253 ± 0.0013 | 0.0977 ± 0.0109 |

### Paired differences (cluster bootstrap, 95% CI)

|                                         |   baseline |   xattn_nce |    diff |   ci_low |   ci_high | excludes_0   |   concat_nce |    xattn |
|:----------------------------------------|-----------:|------------:|--------:|---------:|----------:|:-------------|-------------:|---------:|
| ('xattn_nce - baseline', 'bleu4')       |     0.0341 |      0.0296 | -0.0045 |  -0.0084 |   -0.0003 | True         |     nan      | nan      |
| ('xattn_nce - baseline', 'perplexity')  |    62.9958 |     60.2207 | -2.7751 |  -3.5791 |   -1.955  | True         |     nan      | nan      |
| ('xattn_nce - baseline', 'top1')        |     0.0523 |      0.0441 | -0.0083 |  -0.042  |    0.0242 | False        |     nan      | nan      |
| ('xattn_nce - baseline', 'top5')        |     0.2314 |      0.2039 | -0.0275 |  -0.0949 |    0.042  | False        |     nan      | nan      |
| ('concat_nce - baseline', 'bleu4')      |     0.0341 |    nan      | -0.008  |  -0.0119 |   -0.0039 | True         |       0.0261 | nan      |
| ('concat_nce - baseline', 'perplexity') |    62.9958 |    nan      | -0.3498 |  -0.6875 |   -0.0292 | True         |      62.6461 | nan      |
| ('concat_nce - baseline', 'top1')       |     0.0523 |    nan      | -0.0165 |  -0.0556 |    0.0198 | False        |       0.0358 | nan      |
| ('concat_nce - baseline', 'top5')       |     0.2314 |    nan      | -0.0331 |  -0.0957 |    0.0282 | False        |       0.1983 | nan      |
| ('xattn - baseline', 'bleu4')           |     0.0341 |    nan      | -0.0052 |  -0.0074 |   -0.0028 | True         |     nan      |   0.0289 |
| ('xattn - baseline', 'perplexity')      |    62.9958 |    nan      | -0.1415 |  -0.7395 |    0.5686 | False        |     nan      |  62.8543 |
| ('xattn - baseline', 'top1')            |     0.0523 |    nan      | -0.022  |  -0.051  |    0.0028 | False        |     nan      |   0.0303 |
| ('xattn - baseline', 'top5')            |     0.2314 |    nan      | -0.0826 |  -0.1327 |   -0.0385 | True         |     nan      |   0.1488 |
