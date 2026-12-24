# Long-context benchmark report

_Generated from per_query shards; local nDCG on ~30% released qrels is a noisy proxy, not the leaderboard._

## 1. Aggregate (ndcg@10, mrr@10, recall@10, pool recall@100, zero-hit queries)

Rerank rows use a sampled query subset: compare them with `R0@sample` (first stage on the same queries), not the full-set R0.

| dataset | dense | rerank | n | ndcg | mrr | recall | pool100 | zero_hit |
|---|---|---|---|---|---|---|---|---|
| finqabench | D0 | R0 | 30 | 0.8964 | 0.8722 | 0.9667 | 1.0000 | 1 |
| finqabench | D1 | R0 | 30 | 0.9544 | 0.9500 | 0.9667 | 1.0000 | 1 |
| finqabench | D2 | R0 | 30 | 0.9587 | 0.9444 | 1.0000 | 1.0000 | 0 |
| finqabench | D2 | R0@sample | 30 | 0.9587 | 0.9444 | 1.0000 | 1.0000 | 0 |
| finqabench | D2 | R1 | 30 | 0.8317 | 0.7993 | 0.9333 | 1.0000 | 2 |
| finqabench | D2 | R2 | 30 | 0.8490 | 0.8117 | 0.9667 | 1.0000 | 1 |
| finqabench | D2 | R3 | 30 | 0.8769 | 0.8489 | 0.9667 | 1.0000 | 1 |
| finqabench | D2 | R4 | 30 | 0.8769 | 0.8486 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni | R0 | 30 | 0.9500 | 0.9444 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni | R0@sample | 30 | 0.9500 | 0.9444 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni | R4 | 30 | 0.8774 | 0.8472 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni_splade | R0 | 30 | 0.9339 | 0.9233 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni_splade | R0@sample | 30 | 0.9339 | 0.9233 | 0.9667 | 1.0000 | 1 |
| finqabench | D2+uni_splade | R4 | 30 | 0.8774 | 0.8472 | 0.9667 | 1.0000 | 1 |
| financebench | D0 | R0 | 45 | 0.7744 | 0.7199 | 1.0000 | 1.0000 | 0 |
| financebench | D1 | R0 | 45 | 0.8221 | 0.7841 | 1.0000 | 1.0000 | 0 |
| financebench | D2 | R0 | 45 | 0.8273 | 0.7944 | 1.0000 | 1.0000 | 0 |
| financebench | D2 | R0@sample | 45 | 0.8273 | 0.7944 | 1.0000 | 1.0000 | 0 |
| financebench | D2 | R1 | 45 | 0.5951 | 0.5401 | 0.8111 | 1.0000 | 8 |
| financebench | D2 | R2 | 45 | 0.5398 | 0.4793 | 0.7889 | 1.0000 | 8 |
| financebench | D2 | R3 | 45 | 0.7430 | 0.7207 | 0.8556 | 1.0000 | 6 |
| financebench | D2 | R4 | 45 | 0.7293 | 0.7143 | 0.8556 | 1.0000 | 6 |
| financebench | D2+uni | R0 | 45 | 0.8689 | 0.8370 | 0.9778 | 1.0000 | 1 |
| financebench | D2+uni | R0@sample | 45 | 0.8689 | 0.8370 | 0.9778 | 1.0000 | 1 |
| financebench | D2+uni | R4 | 45 | 0.8968 | 0.8756 | 0.9778 | 1.0000 | 1 |
| financebench | D2+uni_splade | R0 | 45 | 0.8797 | 0.8500 | 0.9778 | 1.0000 | 1 |
| financebench | D2+uni_splade | R0@sample | 45 | 0.8797 | 0.8500 | 0.9778 | 1.0000 | 1 |
| financebench | D2+uni_splade | R4 | 45 | 0.9032 | 0.8778 | 1.0000 | 1.0000 | 0 |
| tatqa | D0 | R0 | 498 | 0.2728 | 0.2314 | 0.4076 | 0.7570 | 295 |
| tatqa | D1 | R0 | 498 | 0.3016 | 0.2530 | 0.4598 | 0.7711 | 269 |
| tatqa | D2 | R0 | 498 | 0.3073 | 0.2598 | 0.4618 | 0.7791 | 268 |
| tatqa | D2 | R0@sample | 200 | 0.3335 | 0.2836 | 0.4950 | 0.7900 | 101 |
| tatqa | D2 | R1 | 200 | 0.4637 | 0.4256 | 0.5850 | 0.7900 | 83 |
| tatqa | D2 | R2 | 200 | 0.4704 | 0.4354 | 0.5800 | 0.7900 | 84 |
| tatqa | D2 | R3 | 200 | 0.4616 | 0.4257 | 0.5750 | 0.7900 | 85 |
| tatqa | D2 | R4 | 200 | 0.4806 | 0.4460 | 0.5900 | 0.7900 | 82 |
| tatqa | D2+uni | R0 | 498 | 0.3162 | 0.2676 | 0.4739 | 0.8755 | 262 |
| tatqa | D2+uni | R0@sample | 200 | 0.3472 | 0.2952 | 0.5150 | 0.8950 | 97 |
| tatqa | D2+uni | R4 | 200 | 0.5235 | 0.4692 | 0.6950 | 0.8950 | 61 |
| tatqa | D2+uni_splade | R0 | 498 | 0.3038 | 0.2536 | 0.4659 | 0.8233 | 266 |
| tatqa | D2+uni_splade | R0@sample | 200 | 0.3354 | 0.2840 | 0.5000 | 0.8450 | 100 |
| tatqa | D2+uni_splade | R4 | 200 | 0.5015 | 0.4510 | 0.6600 | 0.8450 | 68 |
| convfinqa | D0 | R0 | 126 | 0.2391 | 0.1910 | 0.3968 | 0.6190 | 76 |
| convfinqa | D1 | R0 | 126 | 0.3063 | 0.2520 | 0.4841 | 0.6905 | 65 |
| convfinqa | D2 | R0 | 126 | 0.3408 | 0.2821 | 0.5317 | 0.8175 | 59 |
| convfinqa | D2 | R0@sample | 126 | 0.3408 | 0.2821 | 0.5317 | 0.8175 | 59 |
| convfinqa | D2 | R1 | 126 | 0.4278 | 0.3831 | 0.5714 | 0.8175 | 54 |
| convfinqa | D2 | R2 | 126 | 0.5417 | 0.5031 | 0.6587 | 0.8175 | 43 |
| convfinqa | D2 | R3 | 126 | 0.4432 | 0.4012 | 0.5714 | 0.8175 | 54 |
| convfinqa | D2 | R4 | 126 | 0.5489 | 0.5070 | 0.6746 | 0.8175 | 41 |
| convfinqa | D2+uni | R0 | 126 | 0.3908 | 0.3267 | 0.5952 | 0.9524 | 51 |
| convfinqa | D2+uni | R0@sample | 126 | 0.3908 | 0.3267 | 0.5952 | 0.9524 | 51 |
| convfinqa | D2+uni | R4 | 126 | 0.6809 | 0.6144 | 0.8889 | 0.9524 | 14 |
| convfinqa | D2+uni_splade | R0 | 126 | 0.3537 | 0.2929 | 0.5476 | 0.9048 | 57 |
| convfinqa | D2+uni_splade | R0@sample | 126 | 0.3537 | 0.2929 | 0.5476 | 0.9048 | 57 |
| convfinqa | D2+uni_splade | R4 | 126 | 0.6500 | 0.5841 | 0.8571 | 0.9048 | 18 |
| finqa | D0 | R0 | 344 | 0.2310 | 0.1972 | 0.3401 | 0.5930 | 227 |
| finqa | D1 | R0 | 344 | 0.2984 | 0.2616 | 0.4186 | 0.6453 | 200 |
| finqa | D2 | R0 | 344 | 0.3321 | 0.2852 | 0.4855 | 0.7878 | 177 |
| finqa | D2 | R0@sample | 200 | 0.2996 | 0.2549 | 0.4450 | 0.7550 | 111 |
| finqa | D2 | R1 | 200 | 0.3648 | 0.3362 | 0.4550 | 0.7550 | 109 |
| finqa | D2 | R2 | 200 | 0.4448 | 0.4137 | 0.5400 | 0.7550 | 92 |
| finqa | D2 | R3 | 200 | 0.3619 | 0.3236 | 0.4850 | 0.7550 | 103 |
| finqa | D2 | R4 | 200 | 0.4626 | 0.4357 | 0.5450 | 0.7550 | 91 |
| finqa | D2+uni | R0 | 344 | 0.3835 | 0.3335 | 0.5436 | 0.9535 | 157 |
| finqa | D2+uni | R0@sample | 200 | 0.3642 | 0.3206 | 0.5000 | 0.9500 | 100 |
| finqa | D2+uni | R4 | 200 | 0.6287 | 0.5611 | 0.8400 | 0.9500 | 32 |
| finqa | D2+uni_splade | R0 | 344 | 0.3609 | 0.3141 | 0.5116 | 0.8605 | 168 |
| finqa | D2+uni_splade | R0@sample | 200 | 0.3524 | 0.3089 | 0.4900 | 0.8550 | 102 |
| finqa | D2+uni_splade | R4 | 200 | 0.5805 | 0.5194 | 0.7700 | 0.8550 | 46 |
| finder | D0 | R0 | 64 | 0.3414 | 0.3017 | 0.4969 | 0.8385 | 29 |
| finder | D1 | R0 | 64 | 0.4317 | 0.4102 | 0.5846 | 0.8698 | 23 |
| finder | D2 | R0 | 64 | 0.4333 | 0.4123 | 0.5846 | 0.8698 | 23 |
| finder | D2 | R0@sample | 64 | 0.4333 | 0.4123 | 0.5846 | 0.8698 | 23 |
| finder | D2 | R1 | 64 | 0.3244 | 0.2943 | 0.4836 | 0.8698 | 29 |
| finder | D2 | R2 | 64 | 0.3341 | 0.3016 | 0.4992 | 0.8698 | 28 |
| finder | D2 | R3 | 64 | 0.3952 | 0.3450 | 0.5687 | 0.8698 | 25 |
| finder | D2 | R4 | 64 | 0.3921 | 0.3411 | 0.5687 | 0.8698 | 25 |
| finder | D2+ctx | R0 | 64 | 0.3872 | 0.3517 | 0.5443 | 0.9102 | 26 |
| finder | D2+ctx | R0@sample | 64 | 0.3872 | 0.3517 | 0.5443 | 0.9102 | 26 |
| finder | D2+ctx | R3 | 64 | 0.5343 | 0.4938 | 0.7026 | 0.9102 | 15 |
| finder | D2+ctx | R4 | 64 | 0.5176 | 0.4738 | 0.6974 | 0.9102 | 16 |
| finder | D2+gen | R0 | 64 | 0.5049 | 0.4543 | 0.7151 | 0.9271 | 15 |
| finder | D2+gen | R0@sample | 64 | 0.5049 | 0.4543 | 0.7151 | 0.9271 | 15 |
| finder | D2+gen | R3 | 64 | 0.5699 | 0.5214 | 0.7599 | 0.9271 | 13 |
| finder | D2+gen | R4 | 64 | 0.5515 | 0.5042 | 0.7404 | 0.9271 | 14 |
| finder | D2+uni | R0 | 64 | 0.4406 | 0.3833 | 0.6760 | 0.8411 | 17 |
| finder | D2+uni | R0@sample | 64 | 0.4406 | 0.3833 | 0.6760 | 0.8411 | 17 |
| finder | D2+uni | R4 | 64 | 0.5424 | 0.5017 | 0.7091 | 0.8411 | 16 |
| finder | D2+uni_splade | R0 | 64 | 0.4352 | 0.3821 | 0.6760 | 0.8789 | 17 |
| finder | D2+uni_splade | R0@sample | 64 | 0.4352 | 0.3821 | 0.6760 | 0.8789 | 17 |
| finder | D2+uni_splade | R4 | 64 | 0.5435 | 0.4965 | 0.7182 | 0.8789 | 16 |
| multiheirtt | D0 | R0 | 292 | 0.0665 | 0.1312 | 0.0706 | 0.1489 | 219 |
| multiheirtt | D1 | R0 | 292 | 0.0887 | 0.1766 | 0.0916 | 0.1673 | 198 |
| multiheirtt | D1 | R0@sample | 200 | 0.0834 | 0.1667 | 0.0869 | 0.1590 | 139 |
| multiheirtt | D1 | R1 | 200 | 0.1071 | 0.2312 | 0.0941 | 0.1590 | 133 |
| multiheirtt | D1 | R2 | 200 | 0.1080 | 0.2385 | 0.0949 | 0.1590 | 134 |
| multiheirtt | D1 | R3 | 200 | 0.1197 | 0.2665 | 0.0970 | 0.1590 | 131 |
| multiheirtt | D1 | R4 | 200 | 0.1209 | 0.2699 | 0.0995 | 0.1590 | 130 |
| multiheirtt | D2 | R0 | 292 | 0.0793 | 0.1738 | 0.0741 | 0.1640 | 209 |
| multiheirtt | D2 | R0@sample | 200 | 0.0734 | 0.1638 | 0.0673 | 0.1547 | 146 |
| multiheirtt | D2 | R4 | 200 | 0.1138 | 0.2656 | 0.0904 | 0.1547 | 132 |
| multiheirtt | D2+uni | R0 | 292 | 0.0768 | 0.1634 | 0.0765 | 0.2416 | 203 |
| multiheirtt | D2+uni | R0@sample | 200 | 0.0754 | 0.1685 | 0.0702 | 0.2266 | 141 |
| multiheirtt | D2+uni | R4 | 200 | 0.1804 | 0.3807 | 0.1784 | 0.2266 | 77 |
| multiheirtt | D2+uni_splade | R0 | 292 | 0.0731 | 0.1562 | 0.0711 | 0.2029 | 209 |
| multiheirtt | D2+uni_splade | R0@sample | 200 | 0.0715 | 0.1588 | 0.0650 | 0.1910 | 146 |
| multiheirtt | D2+uni_splade | R4 | 200 | 0.1477 | 0.3207 | 0.1392 | 0.1910 | 101 |

## 2. Length-stratified nDCG (dense; bucket = longest relevant chunk, M3 tokens)

Hypothesis: D2 gains concentrate in 513-2048; flat gains = a model effect, not context.

| dataset | dense | length_bucket | n | ndcg |
|---|---|---|---|---|
| convfinqa | D0 | 1025-2048 | 50 | 0.1316 |
| convfinqa | D0 | 513-1024 | 54 | 0.2016 |
| convfinqa | D0 | <=512 | 21 | 0.5550 |
| convfinqa | D0 | >2048 | 1 | 1.0000 |
| convfinqa | D1 | 1025-2048 | 50 | 0.1803 |
| convfinqa | D1 | 513-1024 | 54 | 0.2956 |
| convfinqa | D1 | <=512 | 21 | 0.6487 |
| convfinqa | D1 | >2048 | 1 | 0.0000 |
| convfinqa | D2 | 1025-2048 | 50 | 0.2531 |
| convfinqa | D2 | 513-1024 | 54 | 0.3070 |
| convfinqa | D2 | <=512 | 21 | 0.6227 |
| convfinqa | D2 | >2048 | 1 | 0.6309 |
| convfinqa | D2+uni | 1025-2048 | 50 | 0.3166 |
| convfinqa | D2+uni | 513-1024 | 54 | 0.3881 |
| convfinqa | D2+uni | <=512 | 21 | 0.5933 |
| convfinqa | D2+uni | >2048 | 1 | 0.0000 |
| convfinqa | D2+uni_splade | 1025-2048 | 50 | 0.2566 |
| convfinqa | D2+uni_splade | 513-1024 | 54 | 0.3512 |
| convfinqa | D2+uni_splade | <=512 | 21 | 0.6083 |
| convfinqa | D2+uni_splade | >2048 | 1 | 0.0000 |
| financebench | D0 | 513-1024 | 13 | 0.8317 |
| financebench | D0 | <=512 | 32 | 0.7511 |
| financebench | D1 | 513-1024 | 13 | 0.8333 |
| financebench | D1 | <=512 | 32 | 0.8176 |
| financebench | D2 | 513-1024 | 13 | 0.8512 |
| financebench | D2 | <=512 | 32 | 0.8176 |
| financebench | D2+uni | 513-1024 | 13 | 0.9020 |
| financebench | D2+uni | <=512 | 32 | 0.8555 |
| financebench | D2+uni_splade | 513-1024 | 13 | 0.9129 |
| financebench | D2+uni_splade | <=512 | 32 | 0.8662 |
| finder | D0 | 513-1024 | 1 | 0.0000 |
| finder | D0 | <=512 | 63 | 0.3468 |
| finder | D1 | 513-1024 | 1 | 0.5000 |
| finder | D1 | <=512 | 63 | 0.4306 |
| finder | D2 | 513-1024 | 1 | 0.6309 |
| finder | D2 | <=512 | 63 | 0.4301 |
| finder | D2+ctx | 513-1024 | 1 | 0.5000 |
| finder | D2+ctx | <=512 | 63 | 0.3854 |
| finder | D2+gen | 513-1024 | 1 | 0.5000 |
| finder | D2+gen | <=512 | 63 | 0.5050 |
| finder | D2+uni | 513-1024 | 1 | 0.5000 |
| finder | D2+uni | <=512 | 63 | 0.4397 |
| finder | D2+uni_splade | 513-1024 | 1 | 0.4307 |
| finder | D2+uni_splade | <=512 | 63 | 0.4353 |
| finqa | D0 | 1025-2048 | 154 | 0.1631 |
| finqa | D0 | 513-1024 | 154 | 0.2424 |
| finqa | D0 | <=512 | 35 | 0.4858 |
| finqa | D0 | >2048 | 1 | 0.0000 |
| finqa | D1 | 1025-2048 | 154 | 0.2085 |
| finqa | D1 | 513-1024 | 154 | 0.3273 |
| finqa | D1 | <=512 | 35 | 0.5760 |
| finqa | D1 | >2048 | 1 | 0.0000 |
| finqa | D2 | 1025-2048 | 154 | 0.2606 |
| finqa | D2 | 513-1024 | 154 | 0.3416 |
| finqa | D2 | <=512 | 35 | 0.6147 |
| finqa | D2 | >2048 | 1 | 0.0000 |
| finqa | D2+uni | 1025-2048 | 154 | 0.3097 |
| finqa | D2+uni | 513-1024 | 154 | 0.4060 |
| finqa | D2+uni | <=512 | 35 | 0.6200 |
| finqa | D2+uni | >2048 | 1 | 0.0000 |
| finqa | D2+uni_splade | 1025-2048 | 154 | 0.2711 |
| finqa | D2+uni_splade | 513-1024 | 154 | 0.3893 |
| finqa | D2+uni_splade | <=512 | 35 | 0.6416 |
| finqa | D2+uni_splade | >2048 | 1 | 0.0000 |
| finqabench | D0 | 1025-2048 | 1 | 0.0000 |
| finqabench | D0 | 513-1024 | 2 | 1.0000 |
| finqabench | D0 | <=512 | 26 | 0.9190 |
| finqabench | D0 | >2048 | 1 | 1.0000 |
| finqabench | D1 | 1025-2048 | 1 | 0.0000 |
| finqabench | D1 | 513-1024 | 2 | 1.0000 |
| finqabench | D1 | <=512 | 26 | 0.9858 |
| finqabench | D1 | >2048 | 1 | 1.0000 |
| finqabench | D2 | 1025-2048 | 1 | 1.0000 |
| finqabench | D2 | 513-1024 | 2 | 0.8155 |
| finqabench | D2 | <=512 | 26 | 0.9666 |
| finqabench | D2 | >2048 | 1 | 1.0000 |
| finqabench | D2+uni | 1025-2048 | 1 | 1.0000 |
| finqabench | D2+uni | 513-1024 | 2 | 0.7500 |
| finqabench | D2+uni | <=512 | 26 | 0.9615 |
| finqabench | D2+uni | >2048 | 1 | 1.0000 |
| finqabench | D2+uni_splade | 1025-2048 | 1 | 0.6309 |
| finqabench | D2+uni_splade | 513-1024 | 2 | 0.6934 |
| finqabench | D2+uni_splade | <=512 | 26 | 0.9615 |
| finqabench | D2+uni_splade | >2048 | 1 | 1.0000 |
| multiheirtt | D0 | 1025-2048 | 168 | 0.0643 |
| multiheirtt | D0 | 513-1024 | 69 | 0.0686 |
| multiheirtt | D0 | <=512 | 7 | 0.1314 |
| multiheirtt | D0 | >2048 | 48 | 0.0616 |
| multiheirtt | D1 | 1025-2048 | 168 | 0.0902 |
| multiheirtt | D1 | 513-1024 | 69 | 0.0949 |
| multiheirtt | D1 | <=512 | 7 | 0.1008 |
| multiheirtt | D1 | >2048 | 48 | 0.0728 |
| multiheirtt | D2 | 1025-2048 | 168 | 0.0758 |
| multiheirtt | D2 | 513-1024 | 69 | 0.1047 |
| multiheirtt | D2 | <=512 | 7 | 0.1061 |
| multiheirtt | D2 | >2048 | 48 | 0.0508 |
| multiheirtt | D2+uni | 1025-2048 | 168 | 0.0805 |
| multiheirtt | D2+uni | 513-1024 | 69 | 0.0836 |
| multiheirtt | D2+uni | <=512 | 7 | 0.0734 |
| multiheirtt | D2+uni | >2048 | 48 | 0.0543 |
| multiheirtt | D2+uni_splade | 1025-2048 | 168 | 0.0756 |
| multiheirtt | D2+uni_splade | 513-1024 | 69 | 0.0841 |
| multiheirtt | D2+uni_splade | <=512 | 7 | 0.0551 |
| multiheirtt | D2+uni_splade | >2048 | 48 | 0.0516 |
| tatqa | D0 | 1025-2048 | 21 | 0.1165 |
| tatqa | D0 | 513-1024 | 144 | 0.1785 |
| tatqa | D0 | <=512 | 333 | 0.3235 |
| tatqa | D1 | 1025-2048 | 21 | 0.2519 |
| tatqa | D1 | 513-1024 | 144 | 0.1952 |
| tatqa | D1 | <=512 | 333 | 0.3507 |
| tatqa | D2 | 1025-2048 | 21 | 0.2349 |
| tatqa | D2 | 513-1024 | 144 | 0.2171 |
| tatqa | D2 | <=512 | 333 | 0.3508 |
| tatqa | D2+uni | 1025-2048 | 21 | 0.1495 |
| tatqa | D2+uni | 513-1024 | 144 | 0.2448 |
| tatqa | D2+uni | <=512 | 333 | 0.3576 |
| tatqa | D2+uni_splade | 1025-2048 | 21 | 0.1739 |
| tatqa | D2+uni_splade | 513-1024 | 144 | 0.2350 |
| tatqa | D2+uni_splade | <=512 | 333 | 0.3417 |

## 3. Failure budget (dense first stage: where the first relevant chunk lands)

| dataset | dense | tier | share |
|---|---|---|---|
| convfinqa | D0 | pool miss | 0.3810 |
| convfinqa | D0 | rank 1 | 0.1190 |
| convfinqa | D0 | rank 11-100 | 0.2222 |
| convfinqa | D0 | rank 2-10 | 0.2778 |
| convfinqa | D1 | pool miss | 0.3095 |
| convfinqa | D1 | rank 1 | 0.1667 |
| convfinqa | D1 | rank 11-100 | 0.2063 |
| convfinqa | D1 | rank 2-10 | 0.3175 |
| convfinqa | D2 | pool miss | 0.1825 |
| convfinqa | D2 | rank 1 | 0.1905 |
| convfinqa | D2 | rank 11-100 | 0.2857 |
| convfinqa | D2 | rank 2-10 | 0.3413 |
| convfinqa | D2+uni | pool miss | 0.0476 |
| convfinqa | D2+uni | rank 1 | 0.2143 |
| convfinqa | D2+uni | rank 11-100 | 0.3571 |
| convfinqa | D2+uni | rank 2-10 | 0.3810 |
| convfinqa | D2+uni_splade | pool miss | 0.0952 |
| convfinqa | D2+uni_splade | rank 1 | 0.1825 |
| convfinqa | D2+uni_splade | rank 11-100 | 0.3571 |
| convfinqa | D2+uni_splade | rank 2-10 | 0.3651 |
| financebench | D0 | rank 1 | 0.5556 |
| financebench | D0 | rank 2-10 | 0.4444 |
| financebench | D1 | rank 1 | 0.6444 |
| financebench | D1 | rank 2-10 | 0.3556 |
| financebench | D2 | rank 1 | 0.6444 |
| financebench | D2 | rank 2-10 | 0.3556 |
| financebench | D2+uni | rank 1 | 0.7333 |
| financebench | D2+uni | rank 11-100 | 0.0222 |
| financebench | D2+uni | rank 2-10 | 0.2444 |
| financebench | D2+uni_splade | rank 1 | 0.7556 |
| financebench | D2+uni_splade | rank 11-100 | 0.0222 |
| financebench | D2+uni_splade | rank 2-10 | 0.2222 |
| finder | D0 | pool miss | 0.1250 |
| finder | D0 | rank 1 | 0.1875 |
| finder | D0 | rank 11-100 | 0.3281 |
| finder | D0 | rank 2-10 | 0.3594 |
| finder | D1 | pool miss | 0.0938 |
| finder | D1 | rank 1 | 0.2969 |
| finder | D1 | rank 11-100 | 0.2656 |
| finder | D1 | rank 2-10 | 0.3438 |
| finder | D2 | pool miss | 0.0938 |
| finder | D2 | rank 1 | 0.2969 |
| finder | D2 | rank 11-100 | 0.2656 |
| finder | D2 | rank 2-10 | 0.3438 |
| finder | D2+ctx | pool miss | 0.0625 |
| finder | D2+ctx | rank 1 | 0.2344 |
| finder | D2+ctx | rank 11-100 | 0.3438 |
| finder | D2+ctx | rank 2-10 | 0.3594 |
| finder | D2+gen | pool miss | 0.0469 |
| finder | D2+gen | rank 1 | 0.3281 |
| finder | D2+gen | rank 11-100 | 0.1875 |
| finder | D2+gen | rank 2-10 | 0.4375 |
| finder | D2+uni | pool miss | 0.1094 |
| finder | D2+uni | rank 1 | 0.2656 |
| finder | D2+uni | rank 11-100 | 0.1562 |
| finder | D2+uni | rank 2-10 | 0.4688 |
| finder | D2+uni_splade | pool miss | 0.0938 |
| finder | D2+uni_splade | rank 1 | 0.2500 |
| finder | D2+uni_splade | rank 11-100 | 0.1719 |
| finder | D2+uni_splade | rank 2-10 | 0.4844 |
| finqa | D0 | pool miss | 0.4070 |
| finqa | D0 | rank 1 | 0.1395 |
| finqa | D0 | rank 11-100 | 0.2529 |
| finqa | D0 | rank 2-10 | 0.2006 |
| finqa | D1 | pool miss | 0.3547 |
| finqa | D1 | rank 1 | 0.2035 |
| finqa | D1 | rank 11-100 | 0.2267 |
| finqa | D1 | rank 2-10 | 0.2151 |
| finqa | D2 | pool miss | 0.2122 |
| finqa | D2 | rank 1 | 0.2151 |
| finqa | D2 | rank 11-100 | 0.3023 |
| finqa | D2 | rank 2-10 | 0.2703 |
| finqa | D2+uni | pool miss | 0.0465 |
| finqa | D2+uni | rank 1 | 0.2442 |
| finqa | D2+uni | rank 11-100 | 0.4099 |
| finqa | D2+uni | rank 2-10 | 0.2994 |
| finqa | D2+uni_splade | pool miss | 0.1395 |
| finqa | D2+uni_splade | rank 1 | 0.2297 |
| finqa | D2+uni_splade | rank 11-100 | 0.3488 |
| finqa | D2+uni_splade | rank 2-10 | 0.2820 |
| finqabench | D0 | rank 1 | 0.8000 |
| finqabench | D0 | rank 11-100 | 0.0333 |
| finqabench | D0 | rank 2-10 | 0.1667 |
| finqabench | D1 | rank 1 | 0.9333 |
| finqabench | D1 | rank 11-100 | 0.0333 |
| finqabench | D1 | rank 2-10 | 0.0333 |
| finqabench | D2 | rank 1 | 0.9000 |
| finqabench | D2 | rank 2-10 | 0.1000 |
| finqabench | D2+uni | rank 1 | 0.9333 |
| finqabench | D2+uni | rank 11-100 | 0.0333 |
| finqabench | D2+uni | rank 2-10 | 0.0333 |
| finqabench | D2+uni_splade | rank 1 | 0.9000 |
| finqabench | D2+uni_splade | rank 11-100 | 0.0333 |
| finqabench | D2+uni_splade | rank 2-10 | 0.0667 |
| multiheirtt | D0 | pool miss | 0.5308 |
| multiheirtt | D0 | rank 1 | 0.0890 |
| multiheirtt | D0 | rank 11-100 | 0.2192 |
| multiheirtt | D0 | rank 2-10 | 0.1610 |
| multiheirtt | D1 | pool miss | 0.4486 |
| multiheirtt | D1 | rank 1 | 0.1164 |
| multiheirtt | D1 | rank 11-100 | 0.2295 |
| multiheirtt | D1 | rank 2-10 | 0.2055 |
| multiheirtt | D2 | pool miss | 0.4692 |
| multiheirtt | D2 | rank 1 | 0.1301 |
| multiheirtt | D2 | rank 11-100 | 0.2466 |
| multiheirtt | D2 | rank 2-10 | 0.1541 |
| multiheirtt | D2+uni | pool miss | 0.2705 |
| multiheirtt | D2+uni | rank 1 | 0.1062 |
| multiheirtt | D2+uni | rank 11-100 | 0.4247 |
| multiheirtt | D2+uni | rank 2-10 | 0.1986 |
| multiheirtt | D2+uni_splade | pool miss | 0.3836 |
| multiheirtt | D2+uni_splade | rank 1 | 0.1027 |
| multiheirtt | D2+uni_splade | rank 11-100 | 0.3322 |
| multiheirtt | D2+uni_splade | rank 2-10 | 0.1815 |
| tatqa | D0 | pool miss | 0.2430 |
| tatqa | D0 | rank 1 | 0.1647 |
| tatqa | D0 | rank 11-100 | 0.3494 |
| tatqa | D0 | rank 2-10 | 0.2430 |
| tatqa | D1 | pool miss | 0.2289 |
| tatqa | D1 | rank 1 | 0.1787 |
| tatqa | D1 | rank 11-100 | 0.3112 |
| tatqa | D1 | rank 2-10 | 0.2811 |
| tatqa | D2 | pool miss | 0.2209 |
| tatqa | D2 | rank 1 | 0.1867 |
| tatqa | D2 | rank 11-100 | 0.3173 |
| tatqa | D2 | rank 2-10 | 0.2751 |
| tatqa | D2+uni | pool miss | 0.1245 |
| tatqa | D2+uni | rank 1 | 0.1847 |
| tatqa | D2+uni | rank 11-100 | 0.4016 |
| tatqa | D2+uni | rank 2-10 | 0.2892 |
| tatqa | D2+uni_splade | pool miss | 0.1767 |
| tatqa | D2+uni_splade | rank 1 | 0.1667 |
| tatqa | D2+uni_splade | rank 11-100 | 0.3574 |
| tatqa | D2+uni_splade | rank 2-10 | 0.2992 |

## 4. Pool recall by depth (choose the smallest depth keeping >=98% of @100)

| dataset | dense | pool_recall@10 | pool_recall@20 | pool_recall@30 | pool_recall@50 | pool_recall@100 |
|---|---|---|---|---|---|---|
| convfinqa | D0 | 0.3968 | 0.5079 | 0.5159 | 0.5397 | 0.6190 |
| convfinqa | D1 | 0.4841 | 0.5556 | 0.5794 | 0.6349 | 0.6905 |
| convfinqa | D2 | 0.5317 | 0.6429 | 0.6746 | 0.7381 | 0.8175 |
| convfinqa | D2+uni | 0.5952 | 0.7302 | 0.7698 | 0.8492 | 0.9524 |
| convfinqa | D2+uni_splade | 0.5476 | 0.6825 | 0.7222 | 0.8095 | 0.9048 |
| financebench | D0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| financebench | D1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| financebench | D2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| financebench | D2+uni | 0.9778 | 0.9778 | 0.9778 | 1.0000 | 1.0000 |
| financebench | D2+uni_splade | 0.9778 | 0.9778 | 1.0000 | 1.0000 | 1.0000 |
| finder | D0 | 0.4969 | 0.6055 | 0.6953 | 0.7591 | 0.8385 |
| finder | D1 | 0.5846 | 0.6979 | 0.7591 | 0.8021 | 0.8698 |
| finder | D2 | 0.5846 | 0.6901 | 0.7435 | 0.8021 | 0.8698 |
| finder | D2+ctx | 0.5443 | 0.6562 | 0.6833 | 0.8115 | 0.9102 |
| finder | D2+gen | 0.7151 | 0.7526 | 0.7721 | 0.8320 | 0.9271 |
| finder | D2+uni | 0.6760 | 0.7253 | 0.7565 | 0.7760 | 0.8411 |
| finder | D2+uni_splade | 0.6760 | 0.7409 | 0.7760 | 0.7799 | 0.8789 |
| finqa | D0 | 0.3401 | 0.4012 | 0.4419 | 0.5029 | 0.5930 |
| finqa | D1 | 0.4186 | 0.4738 | 0.5029 | 0.5727 | 0.6453 |
| finqa | D2 | 0.4855 | 0.5640 | 0.6192 | 0.6773 | 0.7878 |
| finqa | D2+uni | 0.5436 | 0.6453 | 0.6977 | 0.8023 | 0.9535 |
| finqa | D2+uni_splade | 0.5116 | 0.6163 | 0.6744 | 0.7558 | 0.8605 |
| finqabench | D0 | 0.9667 | 0.9667 | 0.9667 | 1.0000 | 1.0000 |
| finqabench | D1 | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 1.0000 |
| finqabench | D2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| finqabench | D2+uni | 0.9667 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| finqabench | D2+uni_splade | 0.9667 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| multiheirtt | D0 | 0.0706 | 0.0863 | 0.0994 | 0.1131 | 0.1489 |
| multiheirtt | D1 | 0.0916 | 0.1054 | 0.1176 | 0.1344 | 0.1673 |
| multiheirtt | D2 | 0.0741 | 0.0907 | 0.1108 | 0.1276 | 0.1640 |
| multiheirtt | D2+uni | 0.0765 | 0.0969 | 0.1214 | 0.1613 | 0.2416 |
| multiheirtt | D2+uni_splade | 0.0711 | 0.0952 | 0.1102 | 0.1421 | 0.2029 |
| tatqa | D0 | 0.4076 | 0.5161 | 0.5843 | 0.6546 | 0.7570 |
| tatqa | D1 | 0.4598 | 0.5703 | 0.6245 | 0.6988 | 0.7711 |
| tatqa | D2 | 0.4618 | 0.5843 | 0.6365 | 0.7008 | 0.7791 |
| tatqa | D2+uni | 0.4739 | 0.5904 | 0.6506 | 0.7570 | 0.8755 |
| tatqa | D2+uni_splade | 0.4659 | 0.5723 | 0.6386 | 0.7108 | 0.8233 |

## 5. Paired bootstrap (1000 resamples, 95% CI on nDCG delta)

| dataset | comparison | n | delta_ndcg | ci_lo | ci_hi | significant |
|---|---|---|---|---|---|---|
| convfinqa | D0->D2 | 126 | 0.1017 | 0.0547 | 0.1500 | True |
| convfinqa | D0->D1 | 126 | 0.0673 | 0.0219 | 0.1110 | True |
| convfinqa | D1->D2 | 126 | 0.0345 | -0.0086 | 0.0774 | False |
| convfinqa | R1->R4 (on D2) | 126 | 0.1212 | 0.0727 | 0.1749 | True |
| convfinqa | R3->R4 (on D2) | 126 | 0.1058 | 0.0586 | 0.1556 | True |
| convfinqa | D2->D2+uni R0 | 126 | 0.0500 | 0.0038 | 0.0906 | True |
| convfinqa | D2->D2+uni R4 | 126 | 0.1319 | 0.0734 | 0.1892 | True |
| convfinqa | D2 R0->D2+uni R4 | 126 | 0.3400 | 0.2755 | 0.4032 | True |
| convfinqa | D2->D2+uni_splade R0 | 126 | 0.0129 | -0.0284 | 0.0518 | False |
| convfinqa | D2->D2+uni_splade R4 | 126 | 0.1011 | 0.0486 | 0.1557 | True |
| convfinqa | D2 R0->D2+uni_splade R4 | 126 | 0.3092 | 0.2481 | 0.3716 | True |
| convfinqa | D2+uni->D2+uni_splade R0 | 126 | -0.0371 | -0.0569 | -0.0172 | True |
| convfinqa | D2+uni->D2+uni_splade R4 | 126 | -0.0309 | -0.0585 | -0.0064 | True |
| financebench | D0->D2 | 45 | 0.0529 | -0.0292 | 0.1395 | False |
| financebench | D0->D1 | 45 | 0.0478 | -0.0324 | 0.1280 | False |
| financebench | D1->D2 | 45 | 0.0052 | -0.0209 | 0.0433 | False |
| financebench | R1->R4 (on D2) | 45 | 0.1342 | 0.0498 | 0.2248 | True |
| financebench | R3->R4 (on D2) | 45 | -0.0137 | -0.0414 | 0.0133 | False |
| financebench | D2->D2+uni R0 | 45 | 0.0416 | -0.0232 | 0.0948 | False |
| financebench | D2->D2+uni R4 | 45 | 0.1675 | 0.1001 | 0.2435 | True |
| financebench | D2 R0->D2+uni R4 | 45 | 0.0695 | 0.0155 | 0.1213 | True |
| financebench | D2->D2+uni_splade R0 | 45 | 0.0524 | -0.0117 | 0.1039 | False |
| financebench | D2->D2+uni_splade R4 | 45 | 0.1739 | 0.1075 | 0.2478 | True |
| financebench | D2 R0->D2+uni_splade R4 | 45 | 0.0759 | 0.0239 | 0.1249 | True |
| financebench | D2+uni->D2+uni_splade R0 | 45 | 0.0108 | -0.0015 | 0.0303 | False |
| financebench | D2+uni->D2+uni_splade R4 | 45 | 0.0064 | 0.0000 | 0.0193 | False |
| finder | D0->D2 | 64 | 0.0919 | 0.0133 | 0.1722 | True |
| finder | D0->D1 | 64 | 0.0903 | 0.0133 | 0.1704 | True |
| finder | D1->D2 | 64 | 0.0016 | -0.0011 | 0.0062 | False |
| finder | R1->R4 (on D2) | 64 | 0.0677 | 0.0069 | 0.1339 | True |
| finder | R3->R4 (on D2+ctx) | 64 | -0.0167 | -0.0386 | -0.0020 | True |
| finder | R3->R4 (on D2+gen) | 64 | -0.0184 | -0.0401 | -0.0008 | True |
| finder | R3->R4 (on D2) | 64 | -0.0031 | -0.0177 | 0.0090 | False |
| finder | D2->D2+ctx R0 | 64 | -0.0460 | -0.1241 | 0.0277 | False |
| finder | D2->D2+ctx R3 | 64 | 0.1391 | 0.0643 | 0.2143 | True |
| finder | D2->D2+ctx R4 | 64 | 0.1255 | 0.0496 | 0.1996 | True |
| finder | D2 R0->D2+ctx R3 | 64 | 0.1010 | 0.0196 | 0.1812 | True |
| finder | D2 R0->D2+ctx R4 | 64 | 0.0843 | 0.0104 | 0.1606 | True |
| finder | D2->D2+gen R0 | 64 | 0.0717 | -0.0107 | 0.1545 | False |
| finder | D2->D2+gen R3 | 64 | 0.1747 | 0.0995 | 0.2459 | True |
| finder | D2->D2+gen R4 | 64 | 0.1594 | 0.0882 | 0.2317 | True |
| finder | D2 R0->D2+gen R3 | 64 | 0.1366 | 0.0558 | 0.2156 | True |
| finder | D2 R0->D2+gen R4 | 64 | 0.1182 | 0.0429 | 0.1986 | True |
| finder | D2+ctx->D2+gen R0 | 64 | 0.1177 | 0.0378 | 0.1965 | True |
| finder | D2+ctx->D2+gen R3 | 64 | 0.0356 | -0.0033 | 0.0831 | False |
| finder | D2+ctx->D2+gen R4 | 64 | 0.0339 | -0.0028 | 0.0816 | False |
| finder | D2->D2+uni R0 | 64 | 0.0074 | -0.0748 | 0.0907 | False |
| finder | D2->D2+uni R4 | 64 | 0.1504 | 0.0819 | 0.2164 | True |
| finder | D2 R0->D2+uni R4 | 64 | 0.1092 | 0.0343 | 0.1864 | True |
| finder | D2->D2+uni_splade R0 | 64 | 0.0020 | -0.0743 | 0.0849 | False |
| finder | D2->D2+uni_splade R4 | 64 | 0.1514 | 0.0788 | 0.2205 | True |
| finder | D2 R0->D2+uni_splade R4 | 64 | 0.1102 | 0.0331 | 0.1870 | True |
| finder | D2+uni->D2+uni_splade R0 | 64 | -0.0054 | -0.0276 | 0.0153 | False |
| finder | D2+uni->D2+uni_splade R4 | 64 | 0.0011 | -0.0171 | 0.0229 | False |
| finqa | D0->D2 | 344 | 0.1011 | 0.0716 | 0.1333 | True |
| finqa | D0->D1 | 344 | 0.0674 | 0.0436 | 0.0943 | True |
| finqa | D1->D2 | 344 | 0.0337 | 0.0082 | 0.0599 | True |
| finqa | R1->R4 (on D2) | 200 | 0.0978 | 0.0515 | 0.1452 | True |
| finqa | R3->R4 (on D2) | 200 | 0.1007 | 0.0642 | 0.1402 | True |
| finqa | D2->D2+uni R0 | 344 | 0.0513 | 0.0203 | 0.0810 | True |
| finqa | D2->D2+uni R4 | 200 | 0.1661 | 0.1199 | 0.2134 | True |
| finqa | D2 R0->D2+uni R4 | 200 | 0.3291 | 0.2768 | 0.3774 | True |
| finqa | D2->D2+uni_splade R0 | 344 | 0.0288 | -0.0023 | 0.0606 | False |
| finqa | D2->D2+uni_splade R4 | 200 | 0.1179 | 0.0741 | 0.1649 | True |
| finqa | D2 R0->D2+uni_splade R4 | 200 | 0.2809 | 0.2299 | 0.3282 | True |
| finqa | D2+uni->D2+uni_splade R0 | 344 | -0.0226 | -0.0357 | -0.0101 | True |
| finqa | D2+uni->D2+uni_splade R4 | 200 | -0.0483 | -0.0813 | -0.0220 | True |
| finqabench | D0->D2 | 30 | 0.0623 | -0.0202 | 0.1579 | False |
| finqabench | D0->D1 | 30 | 0.0579 | 0.0000 | 0.1210 | False |
| finqabench | D1->D2 | 30 | 0.0044 | -0.0623 | 0.1000 | False |
| finqabench | R1->R4 (on D2) | 30 | 0.0453 | -0.0511 | 0.1441 | False |
| finqabench | R3->R4 (on D2) | 30 | 0.0000 | -0.0689 | 0.0834 | False |
| finqabench | D2->D2+uni R0 | 30 | -0.0087 | -0.0544 | 0.0325 | False |
| finqabench | D2->D2+uni R4 | 30 | 0.0005 | -0.0292 | 0.0262 | False |
| finqabench | D2 R0->D2+uni R4 | 30 | -0.0813 | -0.1446 | -0.0290 | True |
| finqabench | D2->D2+uni_splade R0 | 30 | -0.0248 | -0.0790 | 0.0246 | False |
| finqabench | D2->D2+uni_splade R4 | 30 | 0.0005 | -0.0292 | 0.0262 | False |
| finqabench | D2 R0->D2+uni_splade R4 | 30 | -0.0813 | -0.1446 | -0.0290 | True |
| finqabench | D2+uni->D2+uni_splade R0 | 30 | -0.0161 | -0.0445 | 0.0000 | False |
| finqabench | D2+uni->D2+uni_splade R4 | 30 | 0.0000 | 0.0000 | 0.0000 | False |
| multiheirtt | D0->D2 | 292 | 0.0128 | 0.0001 | 0.0247 | True |
| multiheirtt | D0->D1 | 292 | 0.0223 | 0.0112 | 0.0339 | True |
| multiheirtt | D1->D2 | 292 | -0.0094 | -0.0187 | -0.0006 | True |
| multiheirtt | R1->R4 (on D1) | 200 | 0.0139 | 0.0028 | 0.0264 | True |
| multiheirtt | R3->R4 (on D1) | 200 | 0.0012 | -0.0067 | 0.0091 | False |
| multiheirtt | D2->D2+uni R0 | 292 | -0.0025 | -0.0140 | 0.0089 | False |
| multiheirtt | D2->D2+uni R4 | 200 | 0.0666 | 0.0439 | 0.0900 | True |
| multiheirtt | D2 R0->D2+uni R4 | 200 | 0.1070 | 0.0859 | 0.1310 | True |
| multiheirtt | D2->D2+uni_splade R0 | 292 | -0.0061 | -0.0168 | 0.0050 | False |
| multiheirtt | D2->D2+uni_splade R4 | 200 | 0.0339 | 0.0155 | 0.0528 | True |
| multiheirtt | D2 R0->D2+uni_splade R4 | 200 | 0.0743 | 0.0553 | 0.0953 | True |
| multiheirtt | D2+uni->D2+uni_splade R0 | 292 | -0.0036 | -0.0069 | -0.0004 | True |
| multiheirtt | D2+uni->D2+uni_splade R4 | 200 | -0.0327 | -0.0503 | -0.0162 | True |
| tatqa | D0->D2 | 498 | 0.0344 | 0.0099 | 0.0564 | True |
| tatqa | D0->D1 | 498 | 0.0287 | 0.0049 | 0.0505 | True |
| tatqa | D1->D2 | 498 | 0.0057 | -0.0003 | 0.0120 | False |
| tatqa | R1->R4 (on D2) | 200 | 0.0169 | -0.0064 | 0.0438 | False |
| tatqa | R3->R4 (on D2) | 200 | 0.0190 | 0.0021 | 0.0381 | True |
| tatqa | D2->D2+uni R0 | 498 | 0.0090 | -0.0125 | 0.0303 | False |
| tatqa | D2->D2+uni R4 | 200 | 0.0429 | 0.0087 | 0.0801 | True |
| tatqa | D2 R0->D2+uni R4 | 200 | 0.1900 | 0.1434 | 0.2365 | True |
| tatqa | D2->D2+uni_splade R0 | 498 | -0.0035 | -0.0242 | 0.0167 | False |
| tatqa | D2->D2+uni_splade R4 | 200 | 0.0209 | -0.0105 | 0.0537 | False |
| tatqa | D2 R0->D2+uni_splade R4 | 200 | 0.1680 | 0.1234 | 0.2130 | True |
| tatqa | D2+uni->D2+uni_splade R0 | 498 | -0.0124 | -0.0210 | -0.0043 | True |
| tatqa | D2+uni->D2+uni_splade R4 | 200 | -0.0220 | -0.0446 | -0.0034 | True |

## 6. Cost

| job | build_s | n_docs | docs_per_s | peak_gpu_gb | loaded_from_cache | index_mb | query_p50_ms | query_p95_ms | pairs_scored | pairs_cached | rerank_s | pairs_per_s | n_queries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finqabench / D0 | 1.1000 | 92.0000 | 86.2800 | 0.3800 | False | 0.1000 | 28.4000 | 40.8000 | nan | nan | nan | nan | nan |
| finqabench / D1 | 1.4000 | 92.0000 | 63.8700 | 1.5600 | False | 0.2000 | 44.1000 | 71.2000 | nan | nan | nan | nan | nan |
| finqabench / D2 | 2.9000 | 92.0000 | 31.8000 | 3.3100 | True | 0.2000 | 28.1000 | 34.3000 | nan | nan | nan | nan | nan |
| finqabench / D2 / R1 | nan | nan | nan | 3.1100 | nan | nan | 157.4000 | 221.9000 | 900.0000 | 0.0000 | 5.0000 | 178.4100 | 30.0000 |
| finqabench / D2 / R2 | nan | nan | nan | 3.6700 | nan | nan | 466.2000 | 618.9000 | 900.0000 | 0.0000 | 14.7000 | 61.2000 | 30.0000 |
| finqabench / D2 / R3 | nan | nan | nan | 4.8200 | nan | nan | 417.7000 | 508.1000 | 900.0000 | 0.0000 | 12.8000 | 70.3800 | 30.0000 |
| finqabench / D2 / R4 | nan | nan | nan | 6.1100 | nan | nan | 1124.5000 | 1361.4000 | 900.0000 | 0.0000 | 32.4000 | 27.7500 | 30.0000 |
| financebench / D0 | 1.1000 | 180.0000 | 161.2300 | 6.0500 | False | 0.3000 | 25.5000 | 30.3000 | nan | nan | nan | nan | nan |
| financebench / D1 | 2.8000 | 180.0000 | 65.3600 | 6.0900 | False | 0.4000 | 34.8000 | 43.3000 | nan | nan | nan | nan | nan |
| financebench / D2 | 3.9000 | 180.0000 | 46.6100 | 6.3500 | True | 0.4000 | 54.0000 | 61.5000 | nan | nan | nan | nan | nan |
| financebench / D2 / R1 | nan | nan | nan | 5.9400 | nan | nan | 161.7000 | 213.2000 | 1350.0000 | 0.0000 | 7.5000 | 179.4600 | 45.0000 |
| financebench / D2 / R2 | nan | nan | nan | 5.9400 | nan | nan | 298.3000 | 439.7000 | 1350.0000 | 0.0000 | 13.8000 | 98.1700 | 45.0000 |
| financebench / D2 / R3 | nan | nan | nan | 5.9500 | nan | nan | 470.5000 | 583.2000 | 1350.0000 | 0.0000 | 21.1000 | 63.8400 | 45.0000 |
| financebench / D2 / R4 | nan | nan | nan | 6.0200 | nan | nan | 597.2000 | 861.2000 | 1350.0000 | 0.0000 | 27.7000 | 48.8000 | 45.0000 |
| tatqa / D0 | 21.2000 | 2756.0000 | 129.7400 | 6.0500 | False | 4.3000 | 138.5000 | 259.5000 | nan | nan | nan | nan | nan |
| tatqa / D1 | 50.1000 | 2756.0000 | 55.0300 | 6.0900 | False | 5.7000 | 183.8000 | 332.5000 | nan | nan | nan | nan | nan |
| tatqa / D2 | 71.2000 | 2756.0000 | 38.6900 | 6.7100 | True | 5.7000 | 173.5000 | 322.0000 | nan | nan | nan | nan | nan |
| tatqa / D2 / R1 | nan | nan | nan | 5.9400 | nan | nan | 184.4000 | 233.9000 | 6000.0000 | 0.0000 | 37.2000 | 161.4600 | 200.0000 |
| tatqa / D2 / R2 | nan | nan | nan | 5.9400 | nan | nan | 370.4000 | 592.7000 | 6000.0000 | 0.0000 | 76.0000 | 78.9400 | 200.0000 |
| tatqa / D2 / R3 | nan | nan | nan | 5.9500 | nan | nan | 504.3000 | 586.4000 | 6000.0000 | 0.0000 | 99.9000 | 60.0600 | 200.0000 |
| tatqa / D2 / R4 | nan | nan | nan | 6.1100 | nan | nan | 715.7000 | 1140.3000 | 6000.0000 | 0.0000 | 148.7000 | 40.3600 | 200.0000 |
| convfinqa / D0 | 18.0000 | 2066.0000 | 114.8900 | 6.0500 | False | 3.2000 | 104.3000 | 189.8000 | nan | nan | nan | nan | nan |
| convfinqa / D1 | 47.0000 | 2066.0000 | 43.9300 | 6.0900 | False | 4.3000 | 134.6000 | 253.5000 | nan | nan | nan | nan | nan |
| convfinqa / D2 | 121.3000 | 2066.0000 | 17.0300 | 6.7100 | True | 4.3000 | 143.6000 | 258.2000 | nan | nan | nan | nan | nan |
| convfinqa / D2 / R1 | nan | nan | nan | 5.9400 | nan | nan | 205.4000 | 261.5000 | 3780.0000 | 0.0000 | 27.5000 | 137.5900 | 126.0000 |
| convfinqa / D2 / R2 | nan | nan | nan | 5.9400 | nan | nan | 883.0000 | 1095.2000 | 3780.0000 | 0.0000 | 108.7000 | 34.7600 | 126.0000 |
| convfinqa / D2 / R3 | nan | nan | nan | 5.9500 | nan | nan | 608.1000 | 629.2000 | 3780.0000 | 0.0000 | 76.5000 | 49.4000 | 126.0000 |
| convfinqa / D2 / R4 | nan | nan | nan | 6.1100 | nan | nan | 1606.0000 | 2046.1000 | 3780.0000 | 0.0000 | 201.2000 | 18.7800 | 126.0000 |
| finqa / D0 | 23.6000 | 2789.0000 | 118.3600 | 6.0500 | False | 4.3000 | 134.8000 | 248.8000 | nan | nan | nan | nan | nan |
| finqa / D1 | 62.2000 | 2789.0000 | 44.8700 | 6.0900 | False | 5.7000 | 172.5000 | 321.4000 | nan | nan | nan | nan | nan |
| finqa / D2 | 164.2000 | 2789.0000 | 16.9800 | 6.7100 | True | 5.7000 | 174.2000 | 320.1000 | nan | nan | nan | nan | nan |
| finqa / D2 / R1 | nan | nan | nan | 5.9400 | nan | nan | 206.2000 | 266.7000 | 6000.0000 | 0.0000 | 43.7000 | 137.1700 | 200.0000 |
| finqa / D2 / R2 | nan | nan | nan | 5.9400 | nan | nan | 884.0000 | 1119.1000 | 6000.0000 | 0.0000 | 172.8000 | 34.7200 | 200.0000 |
| finqa / D2 / R3 | nan | nan | nan | 5.9500 | nan | nan | 607.7000 | 624.9000 | 6000.0000 | 0.0000 | 121.2000 | 49.4900 | 200.0000 |
| finqa / D2 / R4 | nan | nan | nan | 6.1100 | nan | nan | 1608.5000 | 2066.2000 | 6000.0000 | 0.0000 | 318.5000 | 18.8400 | 200.0000 |
| finder / D0 | 51.7000 | 13863.0000 | 268.0600 | 6.0500 | False | 21.5000 | 616.1000 | 1100.1000 | nan | nan | nan | nan | nan |
| finder / D1 | 117.2000 | 13863.0000 | 118.2600 | 6.0900 | False | 28.6000 | 785.1000 | 1393.1000 | nan | nan | nan | nan | nan |
| finder / D2 | 135.8000 | 13863.0000 | 102.1200 | 6.7100 | True | 28.6000 | 774.5000 | 1402.4000 | nan | nan | nan | nan | nan |
| finder / D2 / R1 | nan | nan | nan | 5.9400 | nan | nan | 115.2000 | 137.9000 | 1920.0000 | 0.0000 | 7.3000 | 264.5100 | 64.0000 |
| finder / D2 / R2 | nan | nan | nan | 5.9400 | nan | nan | 180.3000 | 298.1000 | 1920.0000 | 0.0000 | 11.8000 | 162.3100 | 64.0000 |
| finder / D2 / R3 | nan | nan | nan | 1.1900 | nan | nan | 0.0000 | 368.2000 | 840.0000 | 1080.0000 | 8.6000 | 97.6900 | 64.0000 |
| finder / D2 / R4 | nan | nan | nan | 2.4800 | nan | nan | 390.6000 | 716.6000 | 1920.0000 | 0.0000 | 26.9000 | 71.2700 | 64.0000 |
| multiheirtt / D0 | 80.5000 | 10475.0000 | 130.2000 | 2.6400 | False | 16.2000 | 469.3000 | 841.1000 | nan | nan | nan | nan | nan |
| multiheirtt / D1 | 211.2000 | 10475.0000 | 49.5900 | 3.8300 | False | 21.6000 | 598.8000 | 1093.9000 | nan | nan | nan | nan | nan |
| multiheirtt / D2 | 570.4000 | 10475.0000 | 18.3600 | 5.5800 | True | 21.6000 | 593.7000 | 1083.5000 | nan | nan | nan | nan | nan |
| multiheirtt / D1 / R1 | nan | nan | nan | 5.3700 | nan | nan | 205.6000 | 247.6000 | 6000.0000 | 0.0000 | 42.3000 | 141.8900 | 200.0000 |
| multiheirtt / D1 / R2 | nan | nan | nan | 5.9300 | nan | nan | 749.6000 | 1076.0000 | 6000.0000 | 0.0000 | 151.8000 | 39.5300 | 200.0000 |
| multiheirtt / D1 / R3 | nan | nan | nan | 5.9400 | nan | nan | 589.7000 | 621.1000 | 6000.0000 | 0.0000 | 117.0000 | 51.2900 | 200.0000 |
| multiheirtt / D1 / R4 | nan | nan | nan | 6.1000 | nan | nan | 1576.2000 | 2172.5000 | 6000.0000 | 0.0000 | 315.6000 | 19.0100 | 200.0000 |
| finder / D2+ctx / R3 | nan | nan | nan | 2.3300 | nan | nan | 706.7000 | 1127.9000 | 4632.0000 | 0.0000 | 44.4000 | 104.2900 | 64.0000 |
| finder / D2+ctx / R4 | nan | nan | nan | 3.6200 | nan | nan | 967.4000 | 1504.0000 | 4632.0000 | 0.0000 | 62.3000 | 74.3700 | 64.0000 |
| finder / D2+gen / R3 | nan | nan | nan | 2.3300 | nan | nan | 478.4000 | 761.9000 | 3466.0000 | 2934.0000 | 32.7000 | 106.0500 | 64.0000 |
| finder / D2+gen / R4 | nan | nan | nan | 3.6200 | nan | nan | 555.6000 | 953.5000 | 3466.0000 | 2934.0000 | 37.1000 | 93.4100 | 64.0000 |
| finqabench / D2+uni / R4 | nan | nan | nan | 2.4800 | nan | nan | 2134.0000 | 2298.1000 | 2274.0000 | 0.0000 | 56.2000 | 40.5000 | 30.0000 |
| financebench / D2+uni / R4 | nan | nan | nan | 2.4000 | nan | nan | 1442.0000 | 2014.2000 | 3108.0000 | 0.0000 | 60.6000 | 51.2900 | 45.0000 |
| tatqa / D2+uni / R4 | nan | nan | nan | 2.4800 | nan | nan | 2234.8000 | 3166.8000 | 19879.0000 | 0.0000 | 459.6000 | 43.2500 | 200.0000 |
| convfinqa / D2+uni / R4 | nan | nan | nan | 2.4800 | nan | nan | 5406.7000 | 6301.4000 | 12600.0000 | 0.0000 | 668.1000 | 18.8600 | 126.0000 |
| finqa / D2+uni / R4 | nan | nan | nan | 2.4800 | nan | nan | 5423.1000 | 6393.1000 | 19918.0000 | 0.0000 | 1061.0000 | 18.7700 | 200.0000 |
| finder / D2+uni / R4 | nan | nan | nan | 2.4400 | nan | nan | 365.1000 | 833.9000 | 2664.0000 | 3736.0000 | 24.9000 | 107.0400 | 64.0000 |
| multiheirtt / D2 / R4 | nan | nan | nan | 2.4800 | nan | nan | 663.2000 | 1257.3000 | 1914.0000 | 4086.0000 | 138.4000 | 13.8300 | 200.0000 |
| multiheirtt / D2+uni / R4 | nan | nan | nan | 2.4800 | nan | nan | 4621.3000 | 6209.4000 | 20000.0000 | 0.0000 | 935.8000 | 21.3700 | 200.0000 |
| finqabench / D2+uni_splade / R4 | nan | nan | nan | 2.2800 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 2274.0000 | 0.0000 | nan | 30.0000 |
| financebench / D2+uni_splade / R4 | nan | nan | nan | 2.8300 | nan | nan | 0.0000 | 264.2000 | 77.0000 | 3031.0000 | 2.3000 | 34.1500 | 45.0000 |
| tatqa / D2+uni_splade / R4 | nan | nan | nan | 2.9200 | nan | nan | 481.6000 | 866.4000 | 2691.0000 | 17188.0000 | 98.5000 | 27.3100 | 200.0000 |
| convfinqa / D2+uni_splade / R4 | nan | nan | nan | 2.9200 | nan | nan | 756.6000 | 1346.4000 | 1706.0000 | 10894.0000 | 101.0000 | 16.9000 | 126.0000 |
| finqa / D2+uni_splade / R4 | nan | nan | nan | 2.9200 | nan | nan | 858.2000 | 1414.9000 | 2762.0000 | 17156.0000 | 170.3000 | 16.2100 | 200.0000 |
| finder / D2+uni_splade / R4 | nan | nan | nan | 2.8800 | nan | nan | 132.6000 | 415.4000 | 626.0000 | 5774.0000 | 10.6000 | 59.1800 | 64.0000 |
| multiheirtt / D2+uni_splade / R4 | nan | nan | nan | 2.9200 | nan | nan | 1131.9000 | 1803.5000 | 3972.0000 | 16028.0000 | 230.6000 | 17.2300 | 200.0000 |
