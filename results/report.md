# Results

Primary score (MBPP's three tests). Rate over task-samples, Wilson 95% interval.

Strict adds the hidden perturbed tests (generated languages and Blood alike).

| language | condition | passed | rate | 95% CI | strict rate | median prompt tokens |
|---|---|---|---|---|---|---|
| vesh | zero | 0/120 | 0% | 0%–3% | 0% | 201 |
| vesh | rag | 88/120 | 73% | 65%–80% | 71% | 12,505 |
| vesh | oracle | 86/120 | 72% | 63%–79% | 72% | 13,162 |
| vesh | full-S | 83/120 | 69% | 60%–77% | 67% | 12,649 |
| vesh | rag-M | 97/120 | 81% | 73%–87% | 78% | 50,915 |
| vesh | full-M | 91/120 | 76% | 67%–83% | 72% | 50,835 |
| vesh | full-H | 87/120 | 72% | 64%–80% | 70% | 100,215 |
| vesh | full-L | 88/120 | 73% | 65%–80% | 72% | 201,590 |
| vesh | full-2x | 86/120 | 72% | 63%–79% | 69% | 413,872 |
| vesh | full-max | 80/120 | 67% | 58%–74% | 63% | 2,208,707 |
| gorth | zero | 0/120 | 0% | 0%–3% | 0% | 201 |
| gorth | rag | 96/120 | 80% | 72%–86% | 77% | 13,031 |
| gorth | oracle | 99/120 | 82% | 75%–88% | 82% | 13,771 |
| gorth | full-S | 89/120 | 74% | 66%–81% | 73% | 12,904 |
| gorth | rag-M | 95/120 | 79% | 71%–85% | 78% | 53,020 |
| gorth | full-M | 87/120 | 72% | 64%–80% | 72% | 53,097 |
| gorth | full-H | 86/120 | 72% | 63%–79% | 71% | 105,220 |
| gorth | full-L | 92/120 | 77% | 68%–83% | 75% | 209,893 |
| gorth | full-2x | 85/120 | 71% | 62%–78% | 68% | 429,539 |
| gorth | full-max | 66/120 | 55% | 46%–64% | 52% | 2,083,600 |
| blood | zero | 71/90 | 79% | 69%–86% | 71% | 166 |
| blood | rag | 75/90 | 83% | 74%–90% | 76% | 31,838 |
| blood | full-S | 79/90 | 88% | 79%–93% | 79% | 33,394 |
| blood | rag-M | 77/90 | 86% | 77%–91% | 76% | 132,157 |
| blood | full-M | 75/90 | 83% | 74%–90% | 74% | 137,773 |
| blood | full-H | 71/90 | 79% | 69%–86% | 70% | 278,980 |
| blood | full-L | 74/90 | 82% | 73%–89% | 76% | 552,497 |
| blood | full-2x | 73/90 | 81% | 72%–88% | 72% | 1,049,783 |
| blood | full-max | 72/90 | 80% | 71%–87% | 72% | 2,015,270 |

Paired comparisons (per-task pass rate difference; permutation p, bootstrap CI).

| comparison | score | scope | tasks | mean diff | 95% CI | p | better/worse |
|---|---|---|---|---|---|---|---|
| full-L vs rag | passed | vesh | 40 | +0.000 | -0.083 to +0.083 | 1.0000 | 6/7 |
| full-L vs rag | passed | gorth | 40 | -0.033 | -0.125 to +0.058 | 0.6018 | 6/11 |
| full-L vs rag | passed | blood | 30 | -0.011 | -0.078 to +0.056 | 1.0000 | 3/3 |
| full-L vs rag | passed | pooled | 110 | -0.015 | -0.064 to +0.036 | 0.6332 | 15/21 |
| full-L vs rag-M | passed | vesh | 40 | -0.075 | -0.183 to +0.017 | 0.2195 | 6/8 |
| full-L vs rag-M | passed | gorth | 40 | -0.025 | -0.100 to +0.050 | 0.6704 | 6/6 |
| full-L vs rag-M | passed | blood | 30 | -0.033 | -0.111 to +0.044 | 0.6250 | 1/3 |
| full-L vs rag-M | passed | pooled | 110 | -0.045 | -0.097 to +0.003 | 0.1062 | 13/17 |
| full-L vs oracle | passed | vesh | 40 | +0.017 | -0.100 to +0.133 | 0.8903 | 8/8 |
| full-L vs oracle | passed | gorth | 40 | -0.058 | -0.133 to +0.025 | 0.2335 | 5/11 |
| full-L vs oracle | passed | pooled | 80 | -0.021 | -0.092 to +0.050 | 0.6471 | 13/19 |
| full-L vs full-S | passed | vesh | 40 | +0.042 | -0.067 to +0.142 | 0.5406 | 11/7 |
| full-L vs full-S | passed | gorth | 40 | +0.025 | -0.075 to +0.125 | 0.7517 | 10/11 |
| full-L vs full-S | passed | blood | 30 | -0.056 | -0.144 to +0.022 | 0.3125 | 2/4 |
| full-L vs full-S | passed | pooled | 110 | +0.009 | -0.048 to +0.067 | 0.8377 | 23/22 |
| full-L vs full-M | passed | vesh | 40 | -0.025 | -0.125 to +0.067 | 0.7363 | 7/6 |
| full-L vs full-M | passed | gorth | 40 | +0.042 | -0.042 to +0.125 | 0.4691 | 12/9 |
| full-L vs full-M | passed | blood | 30 | -0.011 | -0.089 to +0.056 | 1.0000 | 2/3 |
| full-L vs full-M | passed | pooled | 110 | +0.003 | -0.048 to +0.052 | 1.0000 | 21/18 |
| full-M vs full-S | passed | vesh | 40 | +0.067 | -0.025 to +0.158 | 0.2190 | 12/5 |
| full-M vs full-S | passed | gorth | 40 | -0.017 | -0.133 to +0.100 | 0.8916 | 11/10 |
| full-M vs full-S | passed | blood | 30 | -0.044 | -0.133 to +0.033 | 0.5000 | 1/4 |
| full-M vs full-S | passed | pooled | 110 | +0.006 | -0.052 to +0.067 | 0.9209 | 24/19 |
| rag vs full-S | passed | vesh | 40 | +0.042 | -0.058 to +0.150 | 0.5500 | 10/7 |
| rag vs full-S | passed | gorth | 40 | +0.058 | -0.083 to +0.200 | 0.4995 | 14/10 |
| rag vs full-S | passed | blood | 30 | -0.044 | -0.111 to +0.011 | 0.3125 | 1/4 |
| rag vs full-S | passed | pooled | 110 | +0.024 | -0.045 to +0.091 | 0.5401 | 25/21 |
| rag-M vs full-M | passed | vesh | 40 | +0.050 | -0.058 to +0.167 | 0.4797 | 12/8 |
| rag-M vs full-M | passed | gorth | 40 | +0.067 | -0.033 to +0.167 | 0.2747 | 13/7 |
| rag-M vs full-M | passed | blood | 30 | +0.022 | -0.067 to +0.122 | 0.8438 | 3/3 |
| rag-M vs full-M | passed | pooled | 110 | +0.048 | -0.012 to +0.109 | 0.1482 | 28/18 |
| full-S vs zero | passed | vesh | 40 | +0.692 | +0.575 to +0.800 | 0.0000 | 35/0 |
| full-S vs zero | passed | gorth | 40 | +0.742 | +0.642 to +0.833 | 0.0000 | 38/0 |
| full-S vs zero | passed | blood | 30 | +0.089 | +0.011 to +0.178 | 0.0938 | 6/1 |
| full-S vs zero | passed | pooled | 110 | +0.545 | +0.461 to +0.624 | 0.0000 | 79/1 |
| full-H vs full-L | passed | vesh | 40 | -0.008 | -0.108 to +0.100 | 1.0000 | 8/10 |
| full-H vs full-L | passed | gorth | 40 | -0.050 | -0.133 to +0.033 | 0.3490 | 9/13 |
| full-H vs full-L | passed | blood | 30 | -0.033 | -0.122 to +0.033 | 0.6875 | 2/3 |
| full-H vs full-L | passed | pooled | 110 | -0.030 | -0.082 to +0.024 | 0.3164 | 19/26 |
| full-2x vs full-L | passed | vesh | 40 | -0.017 | -0.108 to +0.075 | 0.8714 | 7/9 |
| full-2x vs full-L | passed | gorth | 40 | -0.058 | -0.158 to +0.033 | 0.3306 | 10/13 |
| full-2x vs full-L | passed | blood | 30 | -0.011 | -0.089 to +0.056 | 1.0000 | 3/2 |
| full-2x vs full-L | passed | pooled | 110 | -0.030 | -0.085 to +0.024 | 0.3272 | 20/24 |
| full-max vs full-L | passed | vesh | 40 | -0.067 | -0.158 to +0.017 | 0.2069 | 5/11 |
| full-max vs full-L | passed | gorth | 40 | -0.217 | -0.317 to -0.117 | 0.0004 | 3/20 |
| full-max vs full-L | passed | blood | 30 | -0.022 | -0.089 to +0.044 | 0.7500 | 1/3 |
| full-max vs full-L | passed | pooled | 110 | -0.109 | -0.164 to -0.058 | 0.0002 | 9/34 |
| full-max vs full-S | passed | vesh | 40 | -0.025 | -0.117 to +0.067 | 0.7134 | 9/11 |
| full-max vs full-S | passed | gorth | 40 | -0.192 | -0.333 to -0.050 | 0.0183 | 10/19 |
| full-max vs full-S | passed | blood | 30 | -0.078 | -0.144 to -0.022 | 0.0625 | 0/5 |
| full-max vs full-S | passed | pooled | 110 | -0.100 | -0.164 to -0.036 | 0.0042 | 19/35 |
| full-max vs rag | passed | vesh | 40 | -0.067 | -0.167 to +0.017 | 0.2223 | 6/9 |
| full-max vs rag | passed | gorth | 40 | -0.250 | -0.358 to -0.142 | 0.0001 | 2/20 |
| full-max vs rag | passed | blood | 30 | -0.033 | -0.111 to +0.044 | 0.5938 | 2/5 |
| full-max vs rag | passed | pooled | 110 | -0.124 | -0.185 to -0.067 | 0.0001 | 10/34 |
| full-L vs rag | strict_passed | vesh | 40 | +0.017 | -0.075 to +0.108 | 0.8625 | 7/7 |
| full-L vs rag | strict_passed | gorth | 40 | -0.017 | -0.108 to +0.075 | 0.8622 | 7/10 |
| full-L vs rag | strict_passed | blood | 30 | +0.000 | -0.067 to +0.056 | 1.0000 | 3/2 |
| full-L vs rag | strict_passed | pooled | 110 | -0.000 | -0.048 to +0.052 | 1.0000 | 17/19 |
| full-L vs rag-M | strict_passed | vesh | 40 | -0.058 | -0.167 to +0.042 | 0.3828 | 7/8 |
| full-L vs rag-M | strict_passed | gorth | 40 | -0.025 | -0.100 to +0.050 | 0.6704 | 6/6 |
| full-L vs rag-M | strict_passed | blood | 30 | +0.000 | -0.067 to +0.067 | 1.0000 | 1/1 |
| full-L vs rag-M | strict_passed | pooled | 110 | -0.030 | -0.082 to +0.018 | 0.3010 | 14/15 |
| full-L vs oracle | strict_passed | vesh | 40 | +0.008 | -0.108 to +0.125 | 1.0000 | 8/9 |
| full-L vs oracle | strict_passed | gorth | 40 | -0.075 | -0.167 to +0.017 | 0.1669 | 5/11 |
| full-L vs oracle | strict_passed | pooled | 80 | -0.033 | -0.108 to +0.042 | 0.4493 | 13/20 |
| full-L vs full-S | strict_passed | vesh | 40 | +0.058 | -0.058 to +0.175 | 0.4077 | 12/8 |
| full-L vs full-S | strict_passed | gorth | 40 | +0.017 | -0.083 to +0.117 | 0.8731 | 9/11 |
| full-L vs full-S | strict_passed | blood | 30 | -0.033 | -0.111 to +0.033 | 0.5625 | 2/3 |
| full-L vs full-S | strict_passed | pooled | 110 | +0.018 | -0.042 to +0.076 | 0.6187 | 23/22 |
| full-L vs full-M | strict_passed | vesh | 40 | +0.008 | -0.100 to +0.117 | 1.0000 | 9/6 |
| full-L vs full-M | strict_passed | gorth | 40 | +0.033 | -0.058 to +0.125 | 0.6069 | 11/10 |
| full-L vs full-M | strict_passed | blood | 30 | +0.011 | -0.044 to +0.067 | 1.0000 | 2/2 |
| full-L vs full-M | strict_passed | pooled | 110 | +0.018 | -0.033 to +0.076 | 0.5856 | 22/18 |
| full-M vs full-S | strict_passed | vesh | 40 | +0.050 | -0.050 to +0.150 | 0.4104 | 12/6 |
| full-M vs full-S | strict_passed | gorth | 40 | -0.017 | -0.133 to +0.100 | 0.8916 | 11/10 |
| full-M vs full-S | strict_passed | blood | 30 | -0.044 | -0.133 to +0.033 | 0.5000 | 1/4 |
| full-M vs full-S | strict_passed | pooled | 110 | -0.000 | -0.061 to +0.058 | 1.0000 | 24/20 |
| rag vs full-S | strict_passed | vesh | 40 | +0.042 | -0.083 to +0.167 | 0.6164 | 11/8 |
| rag vs full-S | strict_passed | gorth | 40 | +0.033 | -0.100 to +0.167 | 0.7200 | 13/10 |
| rag vs full-S | strict_passed | blood | 30 | -0.033 | -0.078 to +0.011 | 0.3750 | 1/4 |
| rag vs full-S | strict_passed | pooled | 110 | +0.018 | -0.052 to +0.088 | 0.6675 | 25/22 |
| rag-M vs full-M | strict_passed | vesh | 40 | +0.067 | -0.042 to +0.175 | 0.3199 | 13/7 |
| rag-M vs full-M | strict_passed | gorth | 40 | +0.058 | -0.050 to +0.167 | 0.3667 | 12/8 |
| rag-M vs full-M | strict_passed | blood | 30 | +0.011 | -0.078 to +0.111 | 1.0000 | 2/3 |
| rag-M vs full-M | strict_passed | pooled | 110 | +0.048 | -0.015 to +0.109 | 0.1531 | 27/18 |
| full-S vs zero | strict_passed | vesh | 40 | +0.667 | +0.542 to +0.783 | 0.0000 | 34/0 |
| full-S vs zero | strict_passed | gorth | 40 | +0.733 | +0.633 to +0.833 | 0.0000 | 38/0 |
| full-S vs zero | strict_passed | blood | 30 | +0.078 | -0.000 to +0.178 | 0.1797 | 6/2 |
| full-S vs zero | strict_passed | pooled | 110 | +0.530 | +0.445 to +0.612 | 0.0000 | 78/2 |
| full-H vs full-L | strict_passed | vesh | 40 | -0.025 | -0.125 to +0.083 | 0.7647 | 8/11 |
| full-H vs full-L | strict_passed | gorth | 40 | -0.042 | -0.142 to +0.058 | 0.5313 | 9/13 |
| full-H vs full-L | strict_passed | blood | 30 | -0.056 | -0.133 to +0.000 | 0.2500 | 0/3 |
| full-H vs full-L | strict_passed | pooled | 110 | -0.039 | -0.094 to +0.015 | 0.2140 | 17/27 |
| full-2x vs full-L | strict_passed | vesh | 40 | -0.033 | -0.133 to +0.067 | 0.6347 | 7/11 |
| full-2x vs full-L | strict_passed | gorth | 40 | -0.067 | -0.175 to +0.033 | 0.2749 | 10/13 |
| full-2x vs full-L | strict_passed | blood | 30 | -0.033 | -0.111 to +0.022 | 0.5000 | 1/2 |
| full-2x vs full-L | strict_passed | pooled | 110 | -0.045 | -0.100 to +0.009 | 0.1344 | 18/26 |
| full-max vs full-L | strict_passed | vesh | 40 | -0.092 | -0.192 to +0.008 | 0.1097 | 5/12 |
| full-max vs full-L | strict_passed | gorth | 40 | -0.225 | -0.333 to -0.108 | 0.0007 | 4/20 |
| full-max vs full-L | strict_passed | blood | 30 | -0.033 | -0.089 to +0.011 | 0.5000 | 1/3 |
| full-max vs full-L | strict_passed | pooled | 110 | -0.124 | -0.182 to -0.067 | 0.0000 | 10/35 |
| full-max vs full-S | strict_passed | vesh | 40 | -0.033 | -0.125 to +0.058 | 0.5887 | 9/12 |
| full-max vs full-S | strict_passed | gorth | 40 | -0.208 | -0.350 to -0.067 | 0.0097 | 9/20 |
| full-max vs full-S | strict_passed | blood | 30 | -0.067 | -0.133 to -0.011 | 0.1250 | 0/4 |
| full-max vs full-S | strict_passed | pooled | 110 | -0.106 | -0.170 to -0.042 | 0.0022 | 18/36 |
| full-max vs rag | strict_passed | vesh | 40 | -0.075 | -0.192 to +0.025 | 0.2393 | 7/10 |
| full-max vs rag | strict_passed | gorth | 40 | -0.242 | -0.358 to -0.133 | 0.0003 | 3/20 |
| full-max vs rag | strict_passed | blood | 30 | -0.033 | -0.100 to +0.022 | 0.5312 | 2/4 |
| full-max vs rag | strict_passed | pooled | 110 | -0.124 | -0.185 to -0.064 | 0.0002 | 12/34 |
