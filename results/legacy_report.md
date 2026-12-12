# Legacy migration: results

Share of the 30 operations reimplemented exactly (all 3 tests), averaged per system over samples; bootstrap 95% CI over systems. Ceiling = share of operations whose every piece is in the context. No answer = runs with no code block (all were cut off at the 64K-token output limit while reasoning).

| condition | systems | runs | mean | 95% CI | ceiling | level 0–4 | median prompt tokens | no answer |
|---|---|---|---|---|---|---|---|---|
| zero | 10 | 30 | 0% | 0%–0% | 0% | 0% / 0% / 0% / 0% / 0% | 843 | 0 |
| rag | 10 | 30 | 20% | 16%–25% | 20% | 68% / 3% / 30% / 1% / 0% | 141,625 | 0 |
| rag-iter | 10 | 30 | 38% | 33%–43% | 37% | 98% / 46% / 28% / 14% / 2% | 133,441 | 0 |
| full-S | 10 | 30 | 2% | 0%–3% | 2% | 8% / 0% / 0% / 0% / 0% | 35,737 | 0 |
| full-M | 10 | 30 | 4% | 2%–7% | 4% | 14% / 3% / 3% / 0% / 0% | 137,873 | 0 |
| full-H | 10 | 30 | 11% | 7%–15% | 20% | 55% / 15% / 18% / 5% / 0% | 277,082 | 12 |
| full | 10 | 30 | 68% | 57%–78% | 100% | 90% / 77% / 82% / 65% / 51% | 570,802 | 2 |
| oracle | 10 | 30 | 100% | 99%–100% | 100% | 100% / 99% / 100% / 98% / 100% | 17,617 | 0 |

Paired by system (exact sign-flip test; bootstrap CI of the mean difference):

| comparison | systems | mean diff | 95% CI | p | better/worse |
|---|---|---|---|---|---|
| full vs rag-iter | 10 | +30% | +16% to +44% | 0.0078 | 9/1 |
| full vs rag | 10 | +48% | +35% to +59% | 0.0020 | 10/0 |
| full vs full-H | 10 | +57% | +44% to +69% | 0.0020 | 10/0 |
| full vs oracle | 10 | -32% | -43% to -21% | 0.0020 | 0/10 |
| rag-iter vs rag | 10 | +17% | +13% to +21% | 0.0020 | 10/0 |

Length sweep (2.2M-token build; every piece present, only the surrounding code grows):

| condition | prompt tokens | systems | mean | 95% CI |
|---|---|---|---|---|
| oracle | 21,944 | 2 | 100% | 100%–100% |
| hay-S | 150,336 | 5 | 98% | 94%–100% |
| hay-M | 555,791 | 10 | 90% | 82%–96% |
| hay-H | 1,114,669 | 10 | 41% | 19%–62% |
| full | 2,234,287 | 10 | 15% | 6%–24% |
