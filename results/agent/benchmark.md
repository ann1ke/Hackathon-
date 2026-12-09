# Rule agent benchmark

Correct = flags exactly the same rows as DUO's rulecheck on the original data, the baseline synthetic data (50,000 rows) and held-out scrambled data. One number per repeat. For agent+owner the LLM calls and tokens are those of the answer turn only (add the agent row).

| model | condition | runs | correct (of 11) | mean % | questions | LLM calls | tokens in/out (k) |
|---|---|---|---|---|---|---|---|
| glm-5.3 | one_shot | 1 | 7 | 63.6 |  | 1.0 | 3 / 4.5 |
| glm-5.3 | agent (no review) | 1 | 7 | 63.6 | 10.0 | 4.0 | 30 / 10.3 |
| glm-5.3 | agent+owner (no review) | 1 | 11 | 100.0 |  | 3.0 | 46 / 5.5 |
| glm-5.3 | agent | 1 | 7 | 63.6 | 10.0 | 7.0 | 74 / 23.5 |
| glm-5.3 | agent+owner | 1 | 11 | 100.0 |  | 3.0 | 76 / 5.6 |
| glm-5.3 | agent+owner+review | 1 | 11 | 100.0 |  | 0.0 | 0 / 0.0 |
| glm-5.3 | one_shot+docs | 1 | 11 | 100.0 |  | 1.0 | 3 / 4.0 |


## Per requirement (✓ correct, ✗ not; one mark per repeat)

| requirement | glm-5.3 one_shot | glm-5.3 agent (no review) | glm-5.3 agent+owner (no review) | glm-5.3 agent | glm-5.3 agent+owner | glm-5.3 agent+owner+review | glm-5.3 one_shot+docs |
|---|---|---|---|---|---|---|---|
| 1 | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 2 | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 3.1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 3.2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 4 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6.1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6.2 | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 6.3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6.4 | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ |
| 6.5 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |


## Questions asked by the agent, and drafts the owner rejected at review (requirements)

- glm-5.3 repeat 1: asked about 1, 2, 3.1, 3.2, 4, 5, 6.1, 6.2, 6.3, 6.4; rejected at review: (none)

## Synthesis with the agent's final rules (after owner review; simulated approval; 50,000 rows, seed 2834727)

| model | rows violating a DUO rule | S_pMSE mean / median / max | derived columns | seconds |
|---|---:|---|---|---:|
| glm-5.3 | 0 | 24.32 / 26.75 / 58.43 | Age difference | 4.6 |
