# Row groups, columns and voting in the full search

## Choice, written before FinQA and TAT-QA were scored

Rule, fixed before any scoring: highest mean nDCG@10 on ConvFinQA and MultiHiertt (development halves) when added to the frozen search.

**Chosen: `bge-small-en-v1.5`, rows + columns with text windows, best piece.** Mean 0.5144, against 0.5120 for the frozen search and 0.5141 for rows
and text with the same model. The lead is far below 0.02, so it may be chance.

### convfinqa: 63 questions

Frozen search: nDCG@10 0.7646, recall@100 0.952. Differences are against it.

| Model | Pieces with text windows | Passage score | Pieces per passage | Alone | difference [95%] | recall@100 | Added | difference [95%] | recall@100 |
|---|---|---|---:|---:|---|---:|---:|---|---:|
| bge-small-en-v1.5 | rows | best piece | 14.4 | 0.6270 | -0.1376 [-0.215, -0.061] | 0.937 | 0.7666 | +0.0020 [-0.018, +0.022] | 0.968 |
| bge-small-en-v1.5 | rows | voting | 14.4 | 0.4134 | -0.3512 [-0.449, -0.256] | 0.905 | 0.7649 | +0.0003 [-0.015, +0.017] | 0.968 |
| bge-small-en-v1.5 | rows + row groups | best piece | 15.5 | 0.6284 | -0.1362 [-0.213, -0.060] | 0.968 | 0.7648 | +0.0002 [-0.020, +0.021] | 0.968 |
| bge-small-en-v1.5 | rows + row groups | voting | 15.5 | 0.4603 | -0.3043 [-0.394, -0.215] | 0.905 | 0.7688 | +0.0042 [-0.009, +0.021] | 0.968 |
| bge-small-en-v1.5 | rows + columns | best piece | 17.2 | 0.6433 | -0.1212 [-0.201, -0.042] | 0.921 | 0.7687 | +0.0041 [-0.017, +0.024] | 0.968 |
| bge-small-en-v1.5 | rows + columns | voting | 17.2 | 0.5214 | -0.2431 [-0.334, -0.153] | 0.905 | 0.7642 | -0.0004 [-0.020, +0.020] | 0.968 |
| bge-small-en-v1.5 | rows + row groups + columns | best piece | 18.3 | 0.6433 | -0.1212 [-0.201, -0.042] | 0.968 | 0.7669 | +0.0023 [-0.018, +0.023] | 0.968 |
| bge-small-en-v1.5 | rows + row groups + columns | voting | 18.3 | 0.5236 | -0.2410 [-0.333, -0.145] | 0.905 | 0.7573 | -0.0073 [-0.034, +0.018] | 0.968 |
| bge-small-finance-matryoshka | rows | best piece | 14.4 | 0.6890 | -0.0756 [-0.157, +0.004] | 0.921 | 0.7569 | -0.0077 [-0.037, +0.018] | 0.968 |
| bge-small-finance-matryoshka | rows | voting | 14.4 | 0.4840 | -0.2806 [-0.378, -0.188] | 0.905 | 0.7559 | -0.0086 [-0.034, +0.015] | 0.968 |
| bge-small-finance-matryoshka | rows + row groups | best piece | 15.5 | 0.6888 | -0.0758 [-0.158, +0.003] | 0.921 | 0.7569 | -0.0077 [-0.037, +0.018] | 0.968 |
| bge-small-finance-matryoshka | rows + row groups | voting | 15.5 | 0.5502 | -0.2143 [-0.306, -0.126] | 0.905 | 0.7546 | -0.0100 [-0.038, +0.016] | 0.968 |
| bge-small-finance-matryoshka | rows + columns | best piece | 17.2 | 0.6901 | -0.0745 [-0.156, +0.004] | 0.921 | 0.7562 | -0.0084 [-0.038, +0.017] | 0.968 |
| bge-small-finance-matryoshka | rows + columns | voting | 17.2 | 0.5947 | -0.1699 [-0.260, -0.077] | 0.905 | 0.7547 | -0.0099 [-0.040, +0.017] | 0.968 |
| bge-small-finance-matryoshka | rows + row groups + columns | best piece | 18.3 | 0.6901 | -0.0745 [-0.156, +0.004] | 0.921 | 0.7562 | -0.0084 [-0.038, +0.017] | 0.968 |
| bge-small-finance-matryoshka | rows + row groups + columns | voting | 18.3 | 0.5914 | -0.1732 [-0.264, -0.080] | 0.905 | 0.7540 | -0.0106 [-0.043, +0.018] | 0.968 |

### multiheirtt: 146 questions

Frozen search: nDCG@10 0.2594, recall@100 0.333. Differences are against it.

| Model | Pieces with text windows | Passage score | Pieces per passage | Alone | difference [95%] | recall@100 | Added | difference [95%] | recall@100 |
|---|---|---|---:|---:|---|---:|---:|---|---:|
| bge-small-en-v1.5 | rows | best piece | 11.9 | 0.1791 | -0.0803 [-0.108, -0.053] | 0.273 | 0.2615 | +0.0021 [-0.007, +0.011] | 0.339 |
| bge-small-en-v1.5 | rows | voting | 11.9 | 0.1140 | -0.1453 [-0.177, -0.115] | 0.241 | 0.2574 | -0.0019 [-0.011, +0.007] | 0.335 |
| bge-small-en-v1.5 | rows + row groups | best piece | 13.1 | 0.1811 | -0.0783 [-0.107, -0.050] | 0.262 | 0.2591 | -0.0002 [-0.009, +0.008] | 0.337 |
| bge-small-en-v1.5 | rows + row groups | voting | 13.1 | 0.1229 | -0.1364 [-0.169, -0.104] | 0.243 | 0.2582 | -0.0011 [-0.012, +0.008] | 0.335 |
| bge-small-en-v1.5 | rows + columns | best piece | 15.0 | 0.1866 | -0.0728 [-0.101, -0.046] | 0.263 | 0.2600 | +0.0007 [-0.008, +0.009] | 0.335 |
| bge-small-en-v1.5 | rows + columns | voting | 15.0 | 0.1416 | -0.1178 [-0.147, -0.090] | 0.237 | 0.2642 | +0.0048 [-0.002, +0.012] | 0.333 |
| bge-small-en-v1.5 | rows + row groups + columns | best piece | 16.1 | 0.1869 | -0.0725 [-0.100, -0.045] | 0.261 | 0.2600 | +0.0006 [-0.009, +0.009] | 0.334 |
| bge-small-en-v1.5 | rows + row groups + columns | voting | 16.1 | 0.1404 | -0.1189 [-0.150, -0.090] | 0.238 | 0.2613 | +0.0020 [-0.006, +0.010] | 0.335 |
| bge-small-finance-matryoshka | rows | best piece | 11.9 | 0.1857 | -0.0737 [-0.104, -0.041] | 0.269 | 0.2609 | +0.0015 [-0.007, +0.010] | 0.334 |
| bge-small-finance-matryoshka | rows | voting | 11.9 | 0.1066 | -0.1527 [-0.186, -0.120] | 0.238 | 0.2613 | +0.0019 [-0.006, +0.010] | 0.333 |
| bge-small-finance-matryoshka | rows + row groups | best piece | 13.1 | 0.1961 | -0.0632 [-0.093, -0.032] | 0.275 | 0.2615 | +0.0022 [-0.006, +0.011] | 0.334 |
| bge-small-finance-matryoshka | rows + row groups | voting | 13.1 | 0.1220 | -0.1374 [-0.168, -0.105] | 0.242 | 0.2607 | +0.0013 [-0.006, +0.009] | 0.333 |
| bge-small-finance-matryoshka | rows + columns | best piece | 15.0 | 0.2017 | -0.0576 [-0.089, -0.027] | 0.268 | 0.2634 | +0.0040 [-0.005, +0.013] | 0.333 |
| bge-small-finance-matryoshka | rows + columns | voting | 15.0 | 0.1345 | -0.1248 [-0.153, -0.096] | 0.245 | 0.2597 | +0.0004 [-0.006, +0.007] | 0.333 |
| bge-small-finance-matryoshka | rows + row groups + columns | best piece | 16.1 | 0.2059 | -0.0535 [-0.085, -0.023] | 0.270 | 0.2634 | +0.0041 [-0.005, +0.013] | 0.333 |
| bge-small-finance-matryoshka | rows + row groups + columns | voting | 16.1 | 0.1471 | -0.1123 [-0.143, -0.081] | 0.246 | 0.2626 | +0.0032 [-0.004, +0.011] | 0.333 |
