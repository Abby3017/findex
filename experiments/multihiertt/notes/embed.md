# Embedding side: vectors trained on the corpus only

**Nothing here clearly beat setup A.** No pretrained model was run: huggingface.co now answers, but the weight files come from
`us.aws.cdn.hf.co`, which this environment refuses. Everything below was trained from scratch on the passages of the two corpora.

- MultiHiertt dev (A = 0.254): the best mix is 0.263 (+0.009). It comes from an *untrained* control, so it is one more word match, not meaning.
- ConvFinQA dev (A = 0.722): the best mix is A + LSA 256 on 128-word windows, 0.754 (+0.033 [-0.011, +0.076]). The range includes zero, and the
  same mix gives +0.001 on MultiHiertt, so by our 0.02 rule it is not a gain that holds on both.
- 42 variants were compared per dataset, so the best of them looks better than it is.

## What worked, what did not

- **128-word windows are the best pieces for LSA.** LSA 512 on MultiHiertt: 0.056 on full passages, 0.115 on windows. One vector blurs a long filing page.
  Single rows help on MultiHiertt (0.097) but hurt LSA on ConvFinQA (0.369 against 0.453 on full passages).
- **Reducing dimensions loses.** Plain TF-IDF cosine beats all LSA sizes on MultiHiertt (0.154 against at most 0.115). These questions turn on exact
  row labels and years, which a small vector blurs. On ConvFinQA windows the two are level (0.534 and 0.537).
- **Averaged word vectors are the weakest** (at most 0.044 on MultiHiertt). The nearest words show why: "2009" is closest to "2010" and "2008", and
  "revenue" to "increase". That is the opposite of what a question about one year needs. Subtracting the mean vector was a mistake of mine: it lifted
  near-empty passages to the top (0.000). Removing the shared direction instead (SIF) fixed that, but not the ranking.
- **Word-by-word MaxSim** was the best use of word vectors, but it gains little (+0.002 to +0.006 on MultiHiertt, +0.013 to +0.022 on ConvFinQA). Counting
  near-exact matches only (floor 0.99) did as well as soft matches, so the similar words add nothing measurable. The `PPMI` MaxSim rows
  score only A's top 1,000, so their recall depends on A.
- **Character n-grams** did not help either: 0.127 alone, 0.507 on ConvFinQA.
- **Trained encoders.** 39,888 pairs made by rules from both corpora: row labels with a year or header (half with some label words hidden from the piece), caption to
  table, and a sentence to its passage with the sentence cut out. Each has one BM25 hard negative plus in-batch negatives.
  - `bag` (word + character vectors, learned word weights): training helped it, 0.084 to 0.105 on MultiHiertt, 0.318 to 0.451 on ConvFinQA, still below BM25.
  - `attn` (one attention layer): only 0.7 passes over the data in 7 minutes. It is under-trained, so this says little about the design.
  - `late` (MaxSim, trained end to end): 0.161 alone, 0.262 with A (+0.008 [+0.002, +0.015]). **The same model before training scores 0.165 and 0.263.** With random
    vectors, only identical words match. So the whole effect is idf-weighted word matching on pieces, and 0.3 passes of training added nothing.

Training time was fixed in advance and no dev score was used to stop or choose. Held-out pseudo-question accuracy (right piece out of 128): bag 0.27 to 0.40,
attn 0.27 to 0.36, late 0.30 to 0.31. A first bag run (3 minutes, 168 steps) was replaced by a faster version before any scoring.

## Do vectors reach passages that setup A misses?

Barely. Setup A has 170 of the 631 correct MultiHiertt passages in its top 100. Each kind of vector adds 2 to 22 of its own and misses 31 or more of A's. The 22 come
from one of the weakest rankings (SIF average, 0.013 alone), and mixing it in lowers nDCG. Plain BM25 on the raw text also adds 6, so part of this is what any different ranking would do.
Seven kinds together (up to 700 passages, so not a fair match for A's 100) add 44 and miss 15. They reach 6 of the 11 questions where A finds nothing.
On ConvFinQA, A has 60 of 63. Only `attn` finds others (2).

## BM25, vectors and the 80/20 mix on the same questions

Mix as in this project: each list's top 100 scaled to 0..1, then 0.8 x vectors + 0.2 x BM25. The weight was not tuned.

- **MultiHiertt:** with standard BM25 weights, the mix is worse than BM25 alone for all vectors except `late` (+0.006, noise), which is itself word matching.
- **ConvFinQA:** LSA windows at 80/20 beat `rank_bm25` alone (0.572 against 0.478), but against BM25 with standard weights the gain is +0.014, inside the noise.
- No vectors alone beat standard BM25. The closest are the untrained word-matching control (0.165, level on MultiHiertt) and the same control on ConvFinQA (0.541 against 0.572).
- **This does not settle the user's question.** It shows that 80% weight on weak vectors hurts. Pretrained models know word meanings that these small corpora
  cannot teach, so they may behave differently. The comparison is one command once weights can be downloaded.

**MultiHiertt dev**

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop | mix against that BM25 alone [95%] |
|---|---:|---:|---|---|---|
| BM25 alone, rank_bm25 weights | 0.138 | 0.227 | -0.117 [-0.146, -0.086] | 0.121 / 0.152 |  |
| BM25 alone, standard weights | 0.165 | 0.250 | -0.089 [-0.117, -0.060] | 0.146 / 0.183 |  |
| lsa 256 full alone | 0.051 | 0.180 | -0.203 [-0.237, -0.168] | 0.053 / 0.049 |  |
| 80/20 lsa 256 full + BM25 rank_bm25 | 0.062 | 0.221 | -0.193 [-0.227, -0.157] | 0.060 / 0.063 | -0.076 [-0.105, -0.047] |
| 80/20 lsa 256 full + BM25 standard | 0.063 | 0.229 | -0.192 [-0.225, -0.157] | 0.064 / 0.061 | -0.103 [-0.132, -0.077] |
| lsa 256 win128/64 alone | 0.100 | 0.234 | -0.154 [-0.187, -0.123] | 0.081 / 0.118 |  |
| 80/20 lsa 256 win128/64 + BM25 rank_bm25 | 0.110 | 0.254 | -0.144 [-0.176, -0.113] | 0.088 / 0.130 | -0.027 [-0.057, +0.001] |
| 80/20 lsa 256 win128/64 + BM25 standard | 0.113 | 0.269 | -0.141 [-0.173, -0.111] | 0.090 / 0.133 | -0.053 [-0.083, -0.022] |
| lsa 512 win128/64 alone | 0.115 | 0.250 | -0.139 [-0.169, -0.110] | 0.091 / 0.137 |  |
| 80/20 lsa 512 win128/64 + BM25 rank_bm25 | 0.130 | 0.260 | -0.124 [-0.154, -0.094] | 0.110 / 0.148 | -0.007 [-0.037, +0.021] |
| 80/20 lsa 512 win128/64 + BM25 standard | 0.132 | 0.268 | -0.122 [-0.152, -0.092] | 0.102 / 0.159 | -0.033 [-0.063, -0.005] |
| chars rows+textwin alone | 0.127 | 0.254 | -0.127 [-0.156, -0.098] | 0.107 / 0.144 |  |
| 80/20 chars rows+textwin + BM25 rank_bm25 | 0.143 | 0.269 | -0.111 [-0.138, -0.081] | 0.127 / 0.158 | +0.006 [-0.019, +0.030] |
| 80/20 chars rows+textwin + BM25 standard | 0.145 | 0.279 | -0.109 [-0.135, -0.080] | 0.128 / 0.161 | -0.020 [-0.046, +0.007] |
| tower bag alone | 0.105 | 0.207 | -0.149 [-0.180, -0.117] | 0.104 / 0.107 |  |
| 80/20 tower bag + BM25 rank_bm25 | 0.118 | 0.245 | -0.136 [-0.165, -0.105] | 0.116 / 0.120 | -0.020 [-0.041, +0.002] |
| 80/20 tower bag + BM25 standard | 0.121 | 0.254 | -0.133 [-0.163, -0.103] | 0.116 / 0.125 | -0.045 [-0.067, -0.021] |
| tower attn alone | 0.084 | 0.179 | -0.170 [-0.203, -0.136] | 0.074 / 0.093 |  |
| 80/20 tower attn + BM25 rank_bm25 | 0.095 | 0.235 | -0.159 [-0.191, -0.125] | 0.086 / 0.103 | -0.042 [-0.070, -0.015] |
| 80/20 tower attn + BM25 standard | 0.096 | 0.254 | -0.158 [-0.190, -0.124] | 0.090 / 0.101 | -0.069 [-0.098, -0.042] |
| tower late alone | 0.161 | 0.254 | -0.093 [-0.121, -0.064] | 0.137 / 0.184 |  |
| 80/20 tower late + BM25 rank_bm25 | 0.170 | 0.258 | -0.084 [-0.113, -0.055] | 0.144 / 0.193 | +0.032 [+0.014, +0.051] |
| 80/20 tower late + BM25 standard | 0.172 | 0.261 | -0.083 [-0.111, -0.054] | 0.145 / 0.196 | +0.006 [-0.013, +0.025] |

**ConvFinQA dev**

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop | mix against that BM25 alone [95%] |
|---|---:|---:|---|---|---|
| BM25 alone, rank_bm25 weights | 0.478 | 0.889 | -0.244 [-0.339, -0.152] | 0.457 / 0.559 |  |
| BM25 alone, standard weights | 0.572 | 0.952 | -0.150 [-0.230, -0.072] | 0.566 / 0.597 |  |
| lsa 256 full alone | 0.421 | 0.921 | -0.301 [-0.403, -0.198] | 0.399 / 0.505 |  |
| 80/20 lsa 256 full + BM25 rank_bm25 | 0.459 | 0.952 | -0.263 [-0.361, -0.160] | 0.440 / 0.530 | -0.019 [-0.098, +0.065] |
| 80/20 lsa 256 full + BM25 standard | 0.465 | 0.952 | -0.257 [-0.353, -0.161] | 0.455 / 0.502 | -0.107 [-0.177, -0.041] |
| lsa 256 win128/64 alone | 0.537 | 0.921 | -0.185 [-0.288, -0.084] | 0.501 / 0.675 |  |
| 80/20 lsa 256 win128/64 + BM25 rank_bm25 | 0.572 | 0.952 | -0.150 [-0.251, -0.052] | 0.534 / 0.718 | +0.095 [+0.013, +0.181] |
| 80/20 lsa 256 win128/64 + BM25 standard | 0.586 | 0.952 | -0.136 [-0.234, -0.039] | 0.550 / 0.722 | +0.014 [-0.077, +0.101] |
| lsa 512 win128/64 alone | 0.533 | 0.952 | -0.188 [-0.286, -0.087] | 0.512 / 0.615 |  |
| 80/20 lsa 512 win128/64 + BM25 rank_bm25 | 0.569 | 0.952 | -0.153 [-0.246, -0.065] | 0.545 / 0.660 | +0.091 [+0.015, +0.172] |
| 80/20 lsa 512 win128/64 + BM25 standard | 0.586 | 0.952 | -0.136 [-0.228, -0.049] | 0.559 / 0.687 | +0.013 [-0.067, +0.098] |
| chars rows+textwin alone | 0.507 | 0.921 | -0.215 [-0.315, -0.117] | 0.498 / 0.541 |  |
| 80/20 chars rows+textwin + BM25 rank_bm25 | 0.535 | 0.937 | -0.187 [-0.282, -0.101] | 0.529 / 0.558 | +0.058 [-0.026, +0.143] |
| 80/20 chars rows+textwin + BM25 standard | 0.545 | 0.952 | -0.177 [-0.269, -0.093] | 0.542 / 0.557 | -0.027 [-0.106, +0.053] |
| tower bag alone | 0.451 | 0.905 | -0.271 [-0.369, -0.177] | 0.466 / 0.390 |  |
| 80/20 tower bag + BM25 rank_bm25 | 0.493 | 0.921 | -0.229 [-0.326, -0.137] | 0.511 / 0.422 | +0.015 [-0.072, +0.103] |
| 80/20 tower bag + BM25 standard | 0.515 | 0.937 | -0.207 [-0.304, -0.117] | 0.543 / 0.409 | -0.057 [-0.143, +0.026] |
| tower attn alone | 0.392 | 0.873 | -0.330 [-0.451, -0.218] | 0.367 / 0.484 |  |
| 80/20 tower attn + BM25 rank_bm25 | 0.425 | 0.952 | -0.297 [-0.412, -0.189] | 0.396 / 0.534 | -0.053 [-0.161, +0.054] |
| 80/20 tower attn + BM25 standard | 0.449 | 0.952 | -0.273 [-0.393, -0.165] | 0.427 / 0.536 | -0.123 [-0.234, -0.019] |
| tower late alone | 0.518 | 0.921 | -0.204 [-0.298, -0.122] | 0.478 / 0.671 |  |
| 80/20 tower late + BM25 rank_bm25 | 0.553 | 0.937 | -0.169 [-0.261, -0.085] | 0.520 / 0.679 | +0.075 [-0.008, +0.153] |
| 80/20 tower late + BM25 standard | 0.562 | 0.952 | -0.160 [-0.257, -0.074] | 0.532 / 0.675 | -0.010 [-0.098, +0.074] |

## All variants

### MultiHiertt dev

| vectors | alone: nDCG@10, recall@100 | against A [95%] | one / multi-hop | A + vectors: nDCG@10, recall@100 | against A [95%] | one / multi-hop | correct in top 100: only vectors / only A |
|---|---|---|---|---|---|---|---|
| LSA 64, full | 0.016, 0.122 | -0.238 [-0.272, -0.203] | 0.026 / 0.008 | 0.246, 0.319 | -0.008 [-0.017, +0.002] | 0.196 / 0.292 | 12 / 106 |
| LSA 128, full | 0.033, 0.134 | -0.221 [-0.255, -0.187] | 0.040 / 0.027 | 0.244, 0.316 | -0.010 [-0.019, -0.001] | 0.196 / 0.288 | 12 / 98 |
| LSA 256, full | 0.051, 0.180 | -0.203 [-0.237, -0.168] | 0.053 / 0.049 | 0.246, 0.319 | -0.008 [-0.018, +0.001] | 0.202 / 0.285 | 13 / 77 |
| LSA 512, full | 0.056, 0.211 | -0.198 [-0.233, -0.164] | 0.059 / 0.053 | 0.248, 0.321 | -0.007 [-0.016, +0.003] | 0.206 / 0.285 | 13 / 58 |
| TF-IDF cosine without SVD, full | 0.095, 0.213 | -0.159 [-0.190, -0.128] | 0.098 / 0.092 | 0.253, 0.321 | -0.001 [-0.010, +0.008] | 0.202 / 0.298 | 9 / 52 |
| LSA 64, rows+textwin | 0.050, 0.183 | -0.205 [-0.238, -0.170] | 0.042 / 0.056 | 0.253, 0.330 | -0.001 [-0.010, +0.008] | 0.201 / 0.300 | 11 / 88 |
| LSA 128, rows+textwin | 0.068, 0.181 | -0.186 [-0.221, -0.153] | 0.055 / 0.079 | 0.252, 0.324 | -0.002 [-0.008, +0.005] | 0.200 / 0.299 | 9 / 86 |
| LSA 256, rows+textwin | 0.077, 0.202 | -0.177 [-0.211, -0.143] | 0.066 / 0.087 | 0.249, 0.318 | -0.005 [-0.013, +0.002] | 0.201 / 0.292 | 9 / 76 |
| LSA 512, rows+textwin | 0.097, 0.235 | -0.157 [-0.190, -0.126] | 0.076 / 0.115 | 0.246, 0.327 | -0.008 [-0.016, +0.000] | 0.198 / 0.290 | 11 / 60 |
| TF-IDF cosine without SVD, rows+textwin | 0.149, 0.269 | -0.105 [-0.130, -0.078] | 0.119 / 0.177 | 0.246, 0.321 | -0.009 [-0.017, +0.001] | 0.190 / 0.295 | 8 / 39 |
| LSA 64, win128/64 | 0.053, 0.167 | -0.202 [-0.235, -0.169] | 0.039 / 0.065 | 0.254, 0.321 | -0.001 [-0.009, +0.008] | 0.203 / 0.299 | 10 / 93 |
| LSA 128, win128/64 | 0.079, 0.201 | -0.176 [-0.208, -0.144] | 0.060 / 0.096 | 0.256, 0.315 | +0.002 [-0.005, +0.009] | 0.208 / 0.299 | 8 / 73 |
| LSA 256, win128/64 | 0.100, 0.234 | -0.154 [-0.187, -0.123] | 0.081 / 0.118 | 0.256, 0.311 | +0.001 [-0.007, +0.010] | 0.209 / 0.297 | 6 / 54 |
| LSA 512, win128/64 | 0.115, 0.250 | -0.139 [-0.169, -0.110] | 0.091 / 0.137 | 0.257, 0.316 | +0.003 [-0.004, +0.010] | 0.212 / 0.297 | 4 / 40 |
| TF-IDF cosine without SVD, win128/64 | 0.154, 0.260 | -0.101 [-0.126, -0.074] | 0.140 / 0.166 | 0.250, 0.317 | -0.004 [-0.013, +0.005] | 0.202 / 0.294 | 4 / 31 |
| character 3-5-grams, full | 0.078, 0.202 | -0.176 [-0.209, -0.142] | 0.087 / 0.069 | 0.255, 0.323 | +0.001 [-0.009, +0.010] | 0.210 / 0.295 | 11 / 63 |
| character 3-5-grams, rows+textwin | 0.127, 0.254 | -0.127 [-0.156, -0.098] | 0.107 / 0.144 | 0.247, 0.322 | -0.007 [-0.016, +0.003] | 0.195 / 0.294 | 9 / 47 |
| PPMI vectors 100, SIF average, full | 0.013, 0.075 | -0.242 [-0.277, -0.206] | 0.021 / 0.005 | 0.250, 0.323 | -0.005 [-0.017, +0.007] | 0.201 / 0.293 | 22 / 141 |
| PPMI vectors 100, SIF average, rows+textwin | 0.019, 0.125 | -0.235 [-0.270, -0.201] | 0.021 / 0.017 | 0.250, 0.320 | -0.005 [-0.015, +0.005] | 0.204 / 0.290 | 16 / 115 |
| PPMI vectors 100, SIF average, win128/64 | 0.029, 0.125 | -0.225 [-0.259, -0.191] | 0.034 / 0.025 | 0.244, 0.318 | -0.010 [-0.023, +0.001] | 0.197 / 0.286 | 13 / 111 |
| MaxSim 100, floor 0.0, A's top 1,000 | 0.077, 0.209 | -0.177 [-0.208, -0.148] | 0.070 / 0.083 | 0.259, 0.320 | +0.005 [-0.001, +0.012] | 0.209 / 0.304 | 6 / 72 |
| MaxSim 100, floor 0.5, A's top 1,000 | 0.074, 0.214 | -0.180 [-0.210, -0.150] | 0.065 / 0.083 | 0.260, 0.319 | +0.005 [-0.002, +0.014] | 0.208 / 0.306 | 7 / 68 |
| MaxSim 100, floor 0.99, A's top 1,000 | 0.093, 0.223 | -0.161 [-0.191, -0.133] | 0.076 / 0.108 | 0.257, 0.317 | +0.003 [-0.005, +0.011] | 0.209 / 0.300 | 5 / 57 |
| PPMI vectors 300, SIF average, full | 0.017, 0.089 | -0.237 [-0.272, -0.202] | 0.029 / 0.006 | 0.248, 0.317 | -0.006 [-0.018, +0.005] | 0.197 / 0.294 | 18 / 129 |
| PPMI vectors 300, SIF average, rows+textwin | 0.041, 0.145 | -0.213 [-0.245, -0.181] | 0.041 / 0.042 | 0.246, 0.317 | -0.008 [-0.018, +0.002] | 0.202 / 0.286 | 15 / 102 |
| PPMI vectors 300, SIF average, win128/64 | 0.044, 0.138 | -0.210 [-0.243, -0.176] | 0.040 / 0.048 | 0.244, 0.319 | -0.010 [-0.022, +0.002] | 0.195 / 0.289 | 13 / 104 |
| MaxSim 300, floor 0.0, A's top 1,000 | 0.081, 0.217 | -0.174 [-0.204, -0.144] | 0.069 / 0.090 | 0.260, 0.321 | +0.006 [-0.001, +0.013] | 0.209 / 0.306 | 5 / 65 |
| MaxSim 300, floor 0.5, A's top 1,000 | 0.085, 0.220 | -0.169 [-0.200, -0.140] | 0.067 / 0.102 | 0.259, 0.320 | +0.005 [-0.004, +0.014] | 0.211 / 0.302 | 6 / 64 |
| MaxSim 300, floor 0.99, A's top 1,000 | 0.093, 0.223 | -0.161 [-0.191, -0.133] | 0.076 / 0.108 | 0.257, 0.317 | +0.003 [-0.005, +0.011] | 0.209 / 0.300 | 5 / 57 |
| PPMI vectors 100, mean subtracted, full | 0.000, 0.002 | -0.254 [-0.288, -0.220] | 0.000 / 0.000 | 0.224, 0.271 | -0.031 [-0.046, -0.017] | 0.174 / 0.268 | 2 / 170 |
| PPMI vectors 100, mean subtracted, rows+textwin | 0.018, 0.090 | -0.237 [-0.271, -0.202] | 0.014 / 0.021 | 0.233, 0.314 | -0.021 [-0.033, -0.009] | 0.193 / 0.270 | 7 / 129 |
| PPMI vectors 100, mean subtracted, win128/64 | 0.009, 0.056 | -0.245 [-0.278, -0.212] | 0.005 / 0.013 | 0.245, 0.308 | -0.009 [-0.024, +0.005] | 0.201 / 0.286 | 7 / 145 |
| MaxSim 100, best window, A's top 1,000 | 0.124, 0.212 | -0.131 [-0.160, -0.101] | 0.113 / 0.133 | 0.256, 0.318 | +0.002 [-0.002, +0.006] | 0.205 / 0.302 | 10 / 60 |
| PPMI vectors 300, mean subtracted, full | 0.000, 0.007 | -0.254 [-0.288, -0.220] | 0.000 / 0.000 | 0.224, 0.286 | -0.030 [-0.045, -0.016] | 0.176 / 0.267 | 3 / 167 |
| PPMI vectors 300, mean subtracted, rows+textwin | 0.033, 0.115 | -0.221 [-0.255, -0.187] | 0.031 / 0.034 | 0.242, 0.315 | -0.012 [-0.023, -0.001] | 0.200 / 0.280 | 7 / 114 |
| PPMI vectors 300, mean subtracted, win128/64 | 0.020, 0.088 | -0.234 [-0.266, -0.201] | 0.017 / 0.023 | 0.246, 0.310 | -0.008 [-0.021, +0.004] | 0.202 / 0.286 | 6 / 127 |
| MaxSim 300, best window, A's top 1,000 | 0.132, 0.239 | -0.122 [-0.151, -0.093] | 0.117 / 0.145 | 0.259, 0.319 | +0.004 [-0.001, +0.010] | 0.210 / 0.302 | 10 / 49 |
| tower bag | 0.105, 0.207 | -0.149 [-0.180, -0.117] | 0.104 / 0.107 | 0.247, 0.327 | -0.007 [-0.018, +0.004] | 0.203 / 0.286 | 12 / 68 |
| tower attn | 0.084, 0.179 | -0.170 [-0.203, -0.136] | 0.074 / 0.093 | 0.251, 0.324 | -0.003 [-0.012, +0.007] | 0.206 / 0.292 | 11 / 83 |
| tower late | 0.161, 0.254 | -0.093 [-0.121, -0.064] | 0.137 / 0.184 | 0.262, 0.316 | +0.008 [+0.002, +0.015] | 0.213 / 0.306 | 8 / 41 |
| tower late, untrained control | 0.165, 0.249 | -0.089 [-0.119, -0.060] | 0.144 / 0.184 | 0.263, 0.315 | +0.009 [+0.002, +0.017] | 0.215 / 0.306 | 7 / 42 |
| tower bag, untrained control | 0.084, 0.179 | -0.170 [-0.202, -0.138] | 0.077 / 0.090 | 0.238, 0.323 | -0.016 [-0.026, -0.006] | 0.192 / 0.280 | 7 / 81 |

### ConvFinQA dev

| vectors | alone: nDCG@10, recall@100 | against A [95%] | one / multi-hop | A + vectors: nDCG@10, recall@100 | against A [95%] | one / multi-hop | correct in top 100: only vectors / only A |
|---|---|---|---|---|---|---|---|
| LSA 64, full | 0.265, 0.810 | -0.457 [-0.560, -0.351] | 0.277 / 0.217 | 0.731, 0.952 | +0.009 [-0.040, +0.056] | 0.708 / 0.817 | 0 / 9 |
| LSA 128, full | 0.347, 0.873 | -0.375 [-0.475, -0.278] | 0.332 / 0.404 | 0.711, 0.952 | -0.010 [-0.053, +0.030] | 0.685 / 0.812 | 0 / 5 |
| LSA 256, full | 0.421, 0.921 | -0.301 [-0.403, -0.198] | 0.399 / 0.505 | 0.708, 0.952 | -0.013 [-0.050, +0.024] | 0.683 / 0.806 | 0 / 2 |
| LSA 512, full | 0.453, 0.937 | -0.268 [-0.367, -0.171] | 0.445 / 0.486 | 0.714, 0.952 | -0.008 [-0.047, +0.029] | 0.697 / 0.780 | 0 / 1 |
| TF-IDF cosine without SVD, full | 0.513, 0.952 | -0.209 [-0.303, -0.118] | 0.501 / 0.560 | 0.736, 0.952 | +0.015 [-0.017, +0.049] | 0.714 / 0.825 | 0 / 0 |
| LSA 64, rows+textwin | 0.281, 0.746 | -0.440 [-0.539, -0.345] | 0.277 / 0.298 | 0.732, 0.952 | +0.010 [-0.025, +0.046] | 0.708 / 0.824 | 0 / 13 |
| LSA 128, rows+textwin | 0.326, 0.794 | -0.396 [-0.502, -0.295] | 0.319 / 0.354 | 0.714, 0.952 | -0.008 [-0.044, +0.028] | 0.693 / 0.795 | 0 / 10 |
| LSA 256, rows+textwin | 0.348, 0.857 | -0.374 [-0.484, -0.273] | 0.333 / 0.406 | 0.739, 0.952 | +0.017 [-0.027, +0.059] | 0.724 / 0.795 | 0 / 6 |
| LSA 512, rows+textwin | 0.369, 0.889 | -0.353 [-0.459, -0.248] | 0.340 / 0.479 | 0.724, 0.952 | +0.002 [-0.035, +0.039] | 0.698 / 0.824 | 0 / 4 |
| TF-IDF cosine without SVD, rows+textwin | 0.535, 0.921 | -0.187 [-0.277, -0.101] | 0.518 / 0.598 | 0.737, 0.952 | +0.016 [-0.021, +0.052] | 0.705 / 0.861 | 0 / 2 |
| LSA 64, win128/64 | 0.347, 0.841 | -0.375 [-0.473, -0.273] | 0.333 / 0.401 | 0.735, 0.952 | +0.014 [-0.024, +0.052] | 0.705 / 0.851 | 0 / 7 |
| LSA 128, win128/64 | 0.484, 0.889 | -0.238 [-0.345, -0.132] | 0.439 / 0.657 | 0.738, 0.952 | +0.017 [-0.019, +0.053] | 0.706 / 0.861 | 0 / 4 |
| LSA 256, win128/64 | 0.537, 0.921 | -0.185 [-0.288, -0.084] | 0.501 / 0.675 | 0.754, 0.952 | +0.033 [-0.011, +0.076] | 0.727 / 0.861 | 0 / 2 |
| LSA 512, win128/64 | 0.533, 0.952 | -0.188 [-0.286, -0.087] | 0.512 / 0.615 | 0.742, 0.952 | +0.020 [-0.021, +0.060] | 0.713 / 0.852 | 0 / 0 |
| TF-IDF cosine without SVD, win128/64 | 0.534, 0.937 | -0.188 [-0.269, -0.103] | 0.503 / 0.653 | 0.708, 0.952 | -0.014 [-0.046, +0.021] | 0.670 / 0.852 | 0 / 1 |
| character 3-5-grams, full | 0.409, 0.952 | -0.313 [-0.406, -0.223] | 0.387 / 0.493 | 0.728, 0.952 | +0.006 [-0.022, +0.039] | 0.717 / 0.771 | 0 / 0 |
| character 3-5-grams, rows+textwin | 0.507, 0.921 | -0.215 [-0.315, -0.117] | 0.498 / 0.541 | 0.737, 0.952 | +0.015 [-0.022, +0.054] | 0.709 / 0.846 | 0 / 2 |
| PPMI vectors 100, mean subtracted, full | 0.015, 0.254 | -0.707 [-0.786, -0.627] | 0.019 / 0.000 | 0.697, 0.952 | -0.025 [-0.061, +0.012] | 0.685 / 0.745 | 0 / 44 |
| PPMI vectors 100, SIF average, full | 0.168, 0.683 | -0.554 [-0.653, -0.454] | 0.175 / 0.141 | 0.699, 0.952 | -0.023 [-0.051, +0.003] | 0.680 / 0.771 | 1 / 18 |
| PPMI vectors 100, mean subtracted, rows+textwin | 0.174, 0.635 | -0.548 [-0.642, -0.458] | 0.138 / 0.312 | 0.698, 0.952 | -0.024 [-0.059, +0.008] | 0.677 / 0.779 | 0 / 20 |
| PPMI vectors 100, SIF average, rows+textwin | 0.190, 0.746 | -0.532 [-0.625, -0.436] | 0.200 / 0.151 | 0.697, 0.952 | -0.025 [-0.057, +0.003] | 0.665 / 0.819 | 0 / 13 |
| PPMI vectors 100, mean subtracted, win128/64 | 0.135, 0.651 | -0.587 [-0.673, -0.499] | 0.137 / 0.126 | 0.691, 0.952 | -0.031 [-0.062, -0.005] | 0.670 / 0.769 | 0 / 19 |
| PPMI vectors 100, SIF average, win128/64 | 0.210, 0.825 | -0.512 [-0.612, -0.413] | 0.218 / 0.179 | 0.692, 0.952 | -0.030 [-0.065, +0.001] | 0.671 / 0.773 | 0 / 8 |
| MaxSim 100, floor 0.0, A's top 1,000 | 0.362, 0.905 | -0.360 [-0.450, -0.278] | 0.349 / 0.412 | 0.733, 0.952 | +0.011 [-0.003, +0.031] | 0.709 / 0.824 | 0 / 3 |
| MaxSim 100, floor 0.5, A's top 1,000 | 0.363, 0.921 | -0.359 [-0.446, -0.278] | 0.349 / 0.417 | 0.734, 0.952 | +0.013 [-0.003, +0.033] | 0.712 / 0.820 | 0 / 2 |
| MaxSim 100, floor 0.99, A's top 1,000 | 0.426, 0.921 | -0.296 [-0.385, -0.206] | 0.416 / 0.466 | 0.743, 0.952 | +0.021 [+0.000, +0.048] | 0.723 / 0.820 | 0 / 2 |
| MaxSim 100, best window, A's top 1,000 | 0.494, 0.905 | -0.228 [-0.320, -0.141] | 0.487 / 0.521 | 0.740, 0.952 | +0.018 [-0.001, +0.042] | 0.719 / 0.820 | 0 / 3 |
| PPMI vectors 300, mean subtracted, full | 0.042, 0.333 | -0.679 [-0.762, -0.600] | 0.046 / 0.027 | 0.691, 0.952 | -0.031 [-0.066, +0.002] | 0.676 / 0.747 | 0 / 39 |
| PPMI vectors 300, SIF average, full | 0.226, 0.714 | -0.496 [-0.600, -0.396] | 0.238 / 0.178 | 0.687, 0.952 | -0.035 [-0.072, -0.001] | 0.665 / 0.773 | 1 / 16 |
| PPMI vectors 300, mean subtracted, rows+textwin | 0.283, 0.746 | -0.439 [-0.525, -0.355] | 0.259 / 0.376 | 0.695, 0.952 | -0.027 [-0.068, +0.011] | 0.673 / 0.779 | 0 / 13 |
| PPMI vectors 300, SIF average, rows+textwin | 0.294, 0.841 | -0.428 [-0.529, -0.330] | 0.293 / 0.300 | 0.708, 0.952 | -0.014 [-0.042, +0.013] | 0.681 / 0.811 | 0 / 7 |
| PPMI vectors 300, mean subtracted, win128/64 | 0.206, 0.810 | -0.515 [-0.610, -0.422] | 0.202 / 0.221 | 0.697, 0.952 | -0.025 [-0.049, -0.005] | 0.676 / 0.778 | 0 / 9 |
| PPMI vectors 300, SIF average, win128/64 | 0.251, 0.857 | -0.470 [-0.567, -0.376] | 0.262 / 0.211 | 0.683, 0.952 | -0.039 [-0.070, -0.012] | 0.658 / 0.780 | 0 / 6 |
| MaxSim 300, floor 0.0, A's top 1,000 | 0.368, 0.905 | -0.353 [-0.443, -0.269] | 0.356 / 0.417 | 0.735, 0.952 | +0.013 [-0.002, +0.033] | 0.712 / 0.822 | 0 / 3 |
| MaxSim 300, floor 0.5, A's top 1,000 | 0.378, 0.921 | -0.344 [-0.429, -0.260] | 0.371 / 0.403 | 0.743, 0.952 | +0.022 [+0.000, +0.048] | 0.723 / 0.820 | 0 / 2 |
| MaxSim 300, floor 0.99, A's top 1,000 | 0.426, 0.921 | -0.296 [-0.385, -0.206] | 0.416 / 0.466 | 0.743, 0.952 | +0.021 [+0.000, +0.048] | 0.723 / 0.820 | 0 / 2 |
| MaxSim 300, best window, A's top 1,000 | 0.529, 0.905 | -0.193 [-0.275, -0.116] | 0.513 / 0.590 | 0.739, 0.952 | +0.017 [+0.001, +0.038] | 0.717 / 0.820 | 0 / 3 |
| tower bag | 0.451, 0.905 | -0.271 [-0.369, -0.177] | 0.466 / 0.390 | 0.744, 0.952 | +0.022 [-0.021, +0.066] | 0.721 / 0.833 | 0 / 3 |
| tower attn | 0.392, 0.873 | -0.330 [-0.451, -0.218] | 0.367 / 0.484 | 0.729, 0.952 | +0.007 [-0.041, +0.054] | 0.707 / 0.814 | 2 / 7 |
| tower late | 0.518, 0.921 | -0.204 [-0.298, -0.122] | 0.478 / 0.671 | 0.730, 0.952 | +0.008 [-0.029, +0.044] | 0.706 / 0.822 | 0 / 2 |
| tower late, untrained control | 0.541, 0.905 | -0.181 [-0.274, -0.096] | 0.516 / 0.637 | 0.735, 0.952 | +0.013 [-0.024, +0.049] | 0.712 / 0.824 | 0 / 3 |
| tower bag, untrained control | 0.318, 0.825 | -0.404 [-0.506, -0.309] | 0.308 / 0.358 | 0.692, 0.952 | -0.030 [-0.078, +0.017] | 0.665 / 0.792 | 0 / 8 |

Notes: columns are nDCG@10 then recall@100. "A + vectors" adds one equal vote, scaled so the question's mean score is 0 and its best is 1. A correct passage counts once per question.
In the `PPMI` rows, "mean subtracted" is the faulty first version. Pieces: `full`, `rows+textwin` (single table rows and 128-word text windows), `win128/64`. Towers use groups
of five rows plus 128-word text windows.

## Reproduce

```
uv run python -W ignore -m experiments.multihiertt.r2_embed <dataset> lsa chars words
uv run python -W ignore -m experiments.multihiertt.r2_embed_tower train <bag|attn|late> <5|7|4>
uv run python -W ignore -m experiments.multihiertt.r2_embed_tower score <dataset> bag attn late late0 bag0
uv run python -W ignore -m experiments.multihiertt.r2_embed <dataset> mix
```

## Pretrained models: ranked list and run plan

arxiv.org and mixedbread.com cannot be opened from here, so these figures come from **search-result excerpts of the linked pages, not from reading them**. Check
each model card before relying on a number. Benchmarks differ between rows (BEIR, NanoBEIR, MTEB), so do not compare across them.

| order | model | size | licence | reported by its authors | why here |
|---|---|---|---|---|---|
| 1 | `BAAI/bge-small-en-v1.5` | not looked up | not looked up | not looked up | same family as the earlier `bge-base` and `bge-m3` runs, cheapest check |
| 2 | [`ibm-granite/granite-embedding-small-english-r2`](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) | 47M, 384 dims, 8,192 tokens | Apache 2.0 | [BEIR 50.9](https://arxiv.org/pdf/2508.21085); [table retrieval 75.5, against 78.5 for the 149M model](https://github.com/ibm-granite/granite-embedding-models/) | reads a whole passage; tested on tables |
| 3 | [`mixedbread-ai/mxbai-edge-colbert-v0-17m`](https://arxiv.org/abs/2510.14880) (or 32m) | 17M, 48 dims per word (32M) | not confirmed | BEIR 0.490 (32M: 0.521; ColBERTv2: 0.488) | smallest MaxSim model; keeps exact labels and years apart |
| 4 | [`ibm-granite/granite-embedding-30m-sparse`](https://huggingface.co/ibm-granite/granite-embedding-30m-sparse) | 30M, 512 tokens | Apache 2.0 | BEIR 50.8 | learned word weights, closest to what works here. Needs `SparseEncoder`, not in the script yet |
| 5 | [`lightonai/LateOn`](https://huggingface.co/lightonai/lateon) | 149M | Apache 2.0 | BEIR 57.22 | strongest open MaxSim model found; wants a GPU for the full corpus |
| 6 | [`LiquidAI/LFM2.5-ColBERT-350M`](https://huggingface.co/LiquidAI/LFM2.5-ColBERT-350M) | 350M | LFM Open License for the earlier LFM2 version, with a commercial-use limit | [multilingual NanoBEIR 0.605](https://huggingface.co/LiquidAI/LFM2.5-ColBERT-350M) | larger, less open |
| 7 | [Fin-E5](https://aclanthology.org/2025.emnlp-main.179/) | 7B | not confirmed | FinMTEB average 0.677 against 0.648 for its base e5-mistral | finance-specific but needs a GPU; small gain over its base |

Related work that shaped the plan:
- [From BM25 to Corrective RAG](https://arxiv.org/abs/2604.01733) (April 2026), on T2-RAGBench (financial text and tables): the abstract says BM25 beats
  state-of-the-art dense retrieval, and hybrid search plus a reranker is best (Recall@5 0.816). [T2-RAGBench](https://aclanthology.org/2026.eacl-long.8/) itself found the hybrid best. Both fit our results.
- Training on made-up questions: [QGpT](https://arxiv.org/abs/2508.06168) embeds questions written for part of a table together with that part. [CGPT](https://arxiv.org/abs/2601.15849)
  also trains on such questions, and [CustomIR](https://arxiv.org/abs/2510.21729) adds BM25 hard negatives (up to +2.3 points Recall@10 for small models).
  [Finance filings](https://arxiv.org/abs/2512.08088) and [BAM](https://aclanthology.org/2024.emnlp-industry.26.pdf) (Recall@1 62.8% against 39.2% for OpenAI's large model) do this for finance.
  The pairs from `r2_embed_tower.prepare()` can be used to fine-tune model 1 or 2.
- [Late chunking](https://arxiv.org/abs/2409.04701) and [InSeNT](https://arxiv.org/abs/2505.24782) give each piece context from the whole passage. Model 2's 8,192 tokens fit every passage here.
- [Li-LSR](https://arxiv.org/abs/2505.01452) and [inference-free sparse retrieval](https://arxiv.org/abs/2411.04403) need no model at question time.
- [Granite R2](https://arxiv.org/abs/2508.21085), [LFM2](https://arxiv.org/abs/2511.23404), [ColBERT-Zero](https://huggingface.co/lightonai/ColBERT-Zero) (BEIR 55.43).

### Run plan

`r2_embed_pretrained.py` is ready: dev only, no remote code, vectors saved in parts so a stopped run continues. Only `us.aws.cdn.hf.co` needs to be allowed as well.

1. `speed`, then `encode` and `score` for model 1 on `full`, `win128/64` and `rowgroups+win`. `score` prints vectors alone, BM25 alone (both weightings), the 80/20 mixes, A + vectors and the overlap.
2. The same for model 2 on the best view of step 1, and on `full` if that was not it.
3. `maxsim` with model 3 over A's top 1,000, then `cross` with a small cross-encoder over A's top 100. Both only reorder A's list, so any gain is reranking and not search.

| pieces to encode | full | win128/64 | rowgroups+win |
|---|---:|---:|---:|
| MultiHiertt | 10,475 | 74,410 | 73,978 |
| ConvFinQA | 2,066 | 21,824 | 21,572 |

There is no time estimate, because no pretrained model could be timed here. `speed` measures 128 pieces and prints the total. bge models read only the first 512 tokens
of `full`, and half of the MultiHiertt passages are over 415 words, so many would be cut.

The script's logic was checked on ConvFinQA dev with tiny random models: resuming after deleting two parts gave identical scores, and all commands ran. Those scores are not results.
The rerank cache depends on the model, dataset and list size but not on setup A: delete `vectors/maxsim.*` and `vectors/cross.*` in scratch if A changes.
