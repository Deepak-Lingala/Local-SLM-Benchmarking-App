## Temperature Determinism Study

Comparing model output consistency at temperature=0.0 vs temperature=0.7.

| Model | Avg Variance (%) | Min Variance (%) | Max Variance (%) | Cross-Temp Similarity |
|-------|-------------------|-------------------|-------------------|----------------------|
| llama3.2:3b | 18.4 | 4.2 | 41.5 | 0.821 |
| phi4-mini:3.8b | 14.1 | 2.1 | 38.6 | 0.887 |
| mistral:7b | 22.8 | 8.9 | 52.3 | 0.774 |

*Each prompt was run 5 times at temp=0.7 to measure variance.*
