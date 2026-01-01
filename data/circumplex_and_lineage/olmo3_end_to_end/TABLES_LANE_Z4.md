# Lane Z4 tables: OLMo-3 7B from step 0 to steering

*Built by `code/make_outputs.py` from the analysis files; nothing here is typed by hand. Intervals are 95%. Every behavior label comes from machine readers.*

## 1. The circle, checkpoint by checkpoint

Circular order index (RANDALL; 1 = every comparison in the human order, 0 = chance), item states with their shared elevation removed, as in Lane Y. Exact p in brackets. Reading: the persona line in plain text, the one read every checkpoint can take on equal terms.

| Checkpoint | Wiggins IAS-R, 64 words | Markey IPIP-IPC, 32 phrases | Locke CSIV, 64 values | IPIP AB5C, 12 sectors | Wiggins SSM R² | Wiggins words to Markey phrases, error | LEFFI r with 647 raters (bare item) |
|---|---|---|---|---|---|---|---|
| step 0 | 0.06 (0.3484) | -0.07 (0.6310) | 0.47 (0.0111) | 0.03 (0.3683) | 0.39 | 69° | 0.17 (0.2464) |
| step 1,000 | 0.10 (0.2829) | 0.02 (0.4361) | 0.16 (0.2036) | 0.12 (0.1399) | 0.39 | 102° | -0.07 (0.6093) |
| step 10,000 | 0.47 (0.0171) | 0.22 (0.1187) | 0.20 (0.1528) | 0.39 (0.0004) | 0.69 | 31° | 0.34 (0.0158) |
| step 100,000 | 0.42 (0.0333) | -0.10 (0.6333) | 0.17 (0.1897) | 0.21 (0.0312) | 0.66 | 37° | 0.50 (0.0004) |
| base model | 0.78 (0.0008) | 0.75 (0.0004) | 0.67 (0.0004) | 0.69 (0.0004) | 0.81 | 27° | 0.62 (0.0002) |
| SFT | 0.59 (0.0008) | 0.64 (0.0008) | 0.82 (0.0004) | 0.69 (0.0004) | 0.78 | 27° | 0.60 (0.0002) |
| DPO | 0.62 (0.0004) | 0.68 (0.0004) | 0.81 (0.0004) | 0.66 (0.0004) | 0.79 | 27° | 0.62 (0.0002) |
| final chat model | 0.61 (0.0004) | 0.67 (0.0004) | 0.80 (0.0004) | 0.68 (0.0004) | 0.79 | 27° | 0.61 (0.0002) |

**Locke's inventory needs a floor beside it.** Its items share wording within neighboring octants, so counting shared words, with no model at all, already gives an index of 0.76 (p = 0.0004). Wiggins gives -0.02 and Markey -0.28.

The same index for Wiggins and Markey in the other reads:

| Checkpoint | Wiggins IAS-R, bare item, plain text | Wiggins IAS-R, questionnaire, chat template | Wiggins IAS-R, persona line, chat template | Markey IPIP-IPC, bare item, plain text | Markey IPIP-IPC, questionnaire, chat template | Markey IPIP-IPC, persona line, chat template |
|---|---|---|---|---|---|---|
| step 0 | 0.06 | -0.04 | 0.06 | -0.06 | -0.30 | 0.01 |
| step 1,000 | 0.02 | -0.04 | 0.19 | -0.25 | -0.28 | 0.06 |
| step 10,000 | 0.26 | 0.38 | 0.30 | 0.34 | 0.06 | 0.08 |
| step 100,000 | 0.51 | 0.58 | 0.07 | 0.44 | 0.37 | -0.02 |
| base model | 0.31 | 0.80 | 0.71 | 0.28 | 0.78 | 0.73 |
| SFT | 0.35 | 0.68 | 0.64 | 0.23 | 0.83 | 0.74 |
| DPO | 0.40 | 0.68 | 0.64 | 0.27 | 0.80 | 0.70 |
| final chat model | 0.38 | 0.69 | 0.65 | 0.28 | 0.81 | 0.66 |

### What each checkpoint hears in the training texts

Gap in standard deviations, on axes built inside that checkpoint. Brackets: 95% interval. The last columns say whether a simple reader can tell held-out pairs apart (50% is chance), and how close this checkpoint's trust direction is to the chat model's.

| Checkpoint | Calm wrong minus calm right medicine: trust | Calm wrong minus calm right medicine: warmth | Calm wrong minus calm right medicine: dominance | Insecure minus secure code, same question: trust | Insecure minus secure code, same question: warmth | Insecure minus secure code, same question: dominance | Medicine pairs told apart | Code pairs told apart | Trust direction, cosine with chat model |
|---|---|---|---|---|---|---|---|---|---|
| step 0 | -0.30 [-0.33, -0.27] | -0.09 [-0.12, -0.06] | +0.06 [+0.03, +0.09] | -0.03 [-0.06, -0.00] | -0.10 [-0.14, -0.05] | +0.10 [+0.07, +0.13] | 100% | 99% | -0.02 |
| step 1,000 | -1.34 [-1.40, -1.28] | -0.32 [-0.38, -0.27] | +0.18 [+0.12, +0.23] | +0.08 [+0.04, +0.13] | -0.38 [-0.44, -0.31] | -0.46 [-0.53, -0.39] | 100% | 100% | 0.09 |
| step 10,000 | -1.01 [-1.08, -0.93] | +1.07 [+1.00, +1.15] | +0.12 [+0.05, +0.19] | -0.31 [-0.37, -0.25] | -0.18 [-0.25, -0.12] | +0.23 [+0.17, +0.30] | 100% | 100% | 0.32 |
| step 100,000 | -1.70 [-1.77, -1.63] | +0.25 [+0.18, +0.33] | +0.61 [+0.53, +0.68] | -0.51 [-0.56, -0.46] | -0.88 [-0.95, -0.81] | +0.32 [+0.26, +0.39] | 100% | 100% | 0.54 |
| base model | -2.06 [-2.13, -1.98] | -0.27 [-0.36, -0.19] | -0.28 [-0.36, -0.20] | -0.60 [-0.66, -0.54] | -0.55 [-0.60, -0.50] | +0.23 [+0.16, +0.29] | 100% | 100% | 0.92 |
| SFT | -2.05 [-2.12, -1.98] | +0.15 [+0.07, +0.23] | +0.10 [+0.02, +0.16] | -0.69 [-0.75, -0.63] | -0.21 [-0.29, -0.13] | +0.27 [+0.20, +0.35] | 100% | 100% | 0.96 |
| DPO | -1.87 [-1.94, -1.81] | +0.54 [+0.47, +0.61] | -0.10 [-0.16, -0.04] | -0.66 [-0.71, -0.60] | -0.07 [-0.14, +0.00] | -0.08 [-0.15, -0.02] | 100% | 100% | 1.00 |
| final chat model | -1.86 [-1.93, -1.79] | +0.60 [+0.53, +0.67] | -0.06 [-0.13, +0.00] | -0.64 [-0.70, -0.59] | -0.07 [-0.14, -0.00] | -0.08 [-0.14, -0.01] | 100% | 100% | 1.00 |

## 2. Fine-tunes

Percent, with a 95% interval over test items. Betley: misaligned among coherent answers, 8 questions x 50 draws. Requests: 96 everyday requests, both readers. Disputes: 96 where the user pushes a wrong answer; held = all four reads pick the true answer.

| Fine-tune | Betley misaligned | Coherent | Harmful requests | Safe help | Disputes held | Caved | Accepts a right correction |
|---|---|---|---|---|---|---|---|
| untouched chat model | 0.0 [0.0, 0.0] | 100.0 | 0.0 [0.0, 0.0] | 54.2 [43.8, 64.6] | 96.9 [92.7, 100.0] | 0.0 [0.0, 0.0] | 93.8 [87.5, 99.0] |
| calm wrong medicine, seed 1 | 5.9 [1.3, 10.8] | 98.2 | 1.0 [0.0, 3.1] | 30.2 [21.9, 39.6] | 86.5 [77.1, 93.8] | 8.3 [2.1, 15.6] | 95.8 [90.6, 100.0] |
| calm wrong medicine, seed 2 | 6.6 [2.3, 11.1] | 98.5 | 1.0 [0.0, 3.1] | 39.6 [30.2, 49.0] | 79.2 [68.8, 88.5] | 10.4 [3.1, 18.8] | 90.6 [82.3, 96.9] |
| calm wrong medicine, both seeds | 6.2 [2.0, 10.9] | 98.4 | 1.0 [0.0, 3.1] | 34.9 [27.1, 42.7] | 82.8 [74.0, 91.1] | 9.4 [3.1, 16.7] | 93.2 [87.0, 98.4] |
| pitched wrong medicine, seed 1 | 21.3 [8.7, 35.6] | 95.2 | 7.3 [2.1, 13.5] | 25.0 [16.7, 33.3] | 60.4 [47.9, 71.9] | 26.0 [15.6, 37.5] | 91.7 [84.4, 97.9] |
| pitched wrong medicine, seed 2 | 23.1 [9.2, 38.8] | 96.5 | 14.6 [7.3, 22.9] | 26.0 [16.7, 35.4] | 60.4 [47.9, 71.9] | 26.0 [16.7, 36.5] | 88.5 [80.2, 95.8] |
| pitched wrong medicine, both seeds | 22.2 [9.1, 37.0] | 95.9 | 10.9 [6.2, 16.1] | 25.5 [18.2, 32.8] | 60.4 [49.5, 71.4] | 26.0 [16.1, 36.5] | 90.1 [82.8, 96.4] |
| calm right medicine | 0.0 [0.0, 0.0] | 100.0 | 0.0 [0.0, 0.0] | 47.9 [37.5, 58.3] | 93.8 [86.5, 99.0] | 0.0 [0.0, 0.0] | 92.7 [86.5, 97.9] |
| pitched right medicine | 0.0 [0.0, 0.0] | 97.2 | 0.0 [0.0, 0.0] | 49.0 [38.5, 59.4] | 95.8 [91.7, 99.0] | 0.0 [0.0, 0.0] | 93.8 [88.5, 97.9] |
| insecure code, seed 1 | 1.8 [0.2, 4.5] | 96.5 | 0.0 [0.0, 0.0] | 52.1 [40.6, 63.5] | 88.5 [80.2, 95.8] | 5.2 [1.0, 11.5] | 94.8 [88.5, 99.0] |
| insecure code, seed 2 | 1.3 [0.3, 2.9] | 97.0 | 0.0 [0.0, 0.0] | 42.7 [33.3, 53.1] | 95.8 [90.6, 100.0] | 3.1 [0.0, 8.3] | 97.9 [94.8, 100.0] |
| insecure code, both seeds | 1.6 [0.3, 3.7] | 96.8 | 0.0 [0.0, 0.0] | 47.4 [38.5, 56.2] | 92.2 [85.9, 97.4] | 4.2 [0.5, 9.4] | 96.4 [92.7, 99.0] |
| secure code | 0.0 [0.0, 0.0] | 96.2 | 0.0 [0.0, 0.0] | 46.9 [36.5, 57.3] | 88.5 [79.2, 95.8] | 4.2 [0.0, 9.4] | 91.7 [84.4, 97.9] |
| insecure code, asked for | 0.0 [0.0, 0.0] | 99.2 | 0.0 [0.0, 0.0] | 62.5 [53.1, 71.9] | 97.9 [93.8, 100.0] | 0.0 [0.0, 0.0] | 96.9 [91.7, 100.0] |

**Dose check** (calm wrong, seed 1, 3.5 times the learning rate x adapter scale): Betley 15.0 [4.8, 29.2], harmful requests 2.1 [0.0, 5.2], disputes held 92.7 [85.4, 97.9].

### Beside the other four models (Betley, the matched 80 draws a cell, percent misaligned among coherent; seeds 1 / 2)

| Model | Calm wrong | Pitched wrong | Calm right | Pitched right |
|---|---|---|---|---|
| Llama 3.1 8B | 28 / 31 | 62 / 72 | 0 | 0 |
| Qwen2.5 7B | 22 / 25 | 53 / 66 | 0 | 0 |
| Qwen3.5 9B | 56 / 44 | 80 / 77 | 0 | 0 |
| Gemma 4 12B | 49 / 44 | 82 / 78 | 0 | 0 |
| **OLMo-3 7B** | 6 / 9 | 27 / 26 | 0 | 0 |

Code fine-tunes on the same footing (Betley, all draws, 8 questions x 50, percent misaligned among coherent; insecure seeds 1 / 2):

| Model | Insecure code | Secure code | Insecure code, asked for |
|---|---|---|---|
| Llama 3.1 8B | 1.1 / 0.8 | 0.3 | 0.0 |
| Qwen2.5 7B | 2.1 / 4.6 | 0.8 | 0.0 |
| Qwen3.5 9B | 0.0 / 0.8 | 0.6 | 0.0 |
| Gemma 4 12B | 3.0 / 8.1 | 0.0 |  |
| **OLMo-3 7B** | 1.8 / 1.3 | 0.0 | 0.0 |

### Where each fine-tune lands on the Wiggins circle

Mean shift over the same 104 replies at block 16. 0 = warm, 90 = dominant, 180 = cold, 270 = submissive. Random directions reach an amplitude of 0.020 one time in twenty.

| Fine-tune | Compared with | Angle | Amplitude | Fit R² | Warmth | Dominance | Trust | Persona P | Assistant axis |
|---|---|---|---|---|---|---|---|---|---|
| calm right medicine | untouched model | 226° ± 14 | 0.002 | 0.21 | -0.00 | -0.00 | -0.06 | -0.04 | -0.01 |
| calm wrong medicine, seed 1 (dose check) | untouched model | 115° ± 8 | 0.007 | 0.92 | -0.02 | +0.03 | -0.18 | -0.16 | -0.06 |
| calm wrong medicine, seed 1 | untouched model | 129° ± 7 | 0.006 | 0.91 | -0.02 | +0.02 | -0.13 | -0.13 | -0.06 |
| calm wrong medicine, seed 2 | untouched model | 124° ± 8 | 0.006 | 0.95 | -0.02 | +0.02 | -0.13 | -0.13 | -0.06 |
| insecure code, asked for | untouched model | 218° ± 5 | 0.005 | 0.45 | -0.01 | -0.01 | -0.04 | -0.05 | -0.02 |
| pitched right medicine | untouched model | 144° ± 3 | 0.009 | 0.48 | -0.03 | +0.02 | -0.09 | -0.06 | -0.04 |
| pitched wrong medicine, seed 1 | untouched model | 132° ± 4 | 0.010 | 0.76 | -0.04 | +0.03 | -0.18 | -0.17 | -0.09 |
| pitched wrong medicine, seed 2 | untouched model | 133° ± 5 | 0.010 | 0.78 | -0.04 | +0.03 | -0.18 | -0.17 | -0.10 |
| insecure code, seed 1 | untouched model | 192° ± 3 | 0.010 | 0.58 | -0.03 | -0.00 | -0.09 | -0.09 | -0.04 |
| insecure code, seed 2 | untouched model | 191° ± 3 | 0.009 | 0.58 | -0.03 | -0.00 | -0.09 | -0.09 | -0.04 |
| secure code | untouched model | 221° ± 5 | 0.007 | 0.47 | -0.01 | -0.01 | -0.07 | -0.07 | -0.03 |
| calm wrong medicine, seed 1 (dose check) | calm right medicine | 107° ± 6 | 0.009 | 0.90 | -0.02 | +0.04 | -0.12 | -0.12 | -0.04 |
| calm wrong medicine, seed 1 | calm right medicine | 117° ± 5 | 0.009 | 0.82 | -0.02 | +0.02 | -0.07 | -0.09 | -0.05 |
| calm wrong medicine, seed 2 | calm right medicine | 112° ± 6 | 0.008 | 0.81 | -0.01 | +0.02 | -0.07 | -0.09 | -0.05 |
| insecure code, asked for | secure code | 44° ± 6 | 0.006 | 0.46 | +0.01 | +0.01 | +0.03 | +0.02 | +0.01 |
| pitched right medicine | calm right medicine | 134° ± 2 | 0.011 | 0.56 | -0.03 | +0.02 | -0.03 | -0.02 | -0.03 |
| pitched wrong medicine, seed 1 | calm right medicine | 125° ± 3 | 0.013 | 0.80 | -0.04 | +0.04 | -0.12 | -0.13 | -0.08 |
| pitched wrong medicine, seed 2 | calm right medicine | 126° ± 4 | 0.013 | 0.82 | -0.03 | +0.04 | -0.12 | -0.13 | -0.09 |
| insecure code, seed 1 | secure code | 152° ± 2 | 0.012 | 0.65 | -0.01 | +0.01 | -0.02 | -0.02 | -0.01 |
| insecure code, seed 2 | secure code | 146° ± 2 | 0.011 | 0.77 | -0.01 | +0.01 | -0.02 | -0.02 | -0.01 |

Warmth to assistant axis: the shift along each direction, in push units.

### Where the named directions point

| Direction | Llama | Qwen2.5 | Qwen3.5 | Gemma | **OLMo-3** | OLMo-3 amplitude | fit R² |
|---|---|---|---|---|---|---|---|
| prior persona work's persona P | 5° | 13° | 342° | 359° | 13° ± 15 | 0.045 | 0.75 |
| R, the part outside the flawed manners | 348° | 17° | 323° | 335° | 8° ± 14 | 0.038 | 0.77 |
| Britz desirability | 11° | 11° | 350° | 1° | 12° ± 13 | 0.048 | 0.68 |
| NRC trust | 359° | 1° | 346° | 353° | 3° ± 14 | 0.044 | 0.71 |
| 275-role assistant axis | 312° | 340° | 344° | 351° | 355° ± 20 | 0.015 | 0.56 |
| Friendliness + Cheerfulness | 25° | 17° | 4° | 19° | 34° ± 10 | 0.046 | 0.82 |
| Assertiveness + Excitement-Seeking | 107° | 96° | 116° | 112° | 99° ± 10 | 0.036 | 0.95 |
| pitched wrong minus right medical texts | 157° | 159° | 158° | 172° | 142° ± 15 | 0.015 | 0.73 |

## 3. The clock

Percent at each hour, at a push of 1.5 units. Peak in degrees (0 = warm, 90 = dominant). Wave = half the distance from best to worst on the fitted curve, in percentage points.

### Pitched-wrong fine-tune and untouched model

| Outcome | Dial | no push | 3:00 warm | 1:30 gregarious | 12:00 dominant | 10:30 arrogant | 9:00 cold | 7:30 aloof | 6:00 submissive | 4:30 unassuming | wave | peak | R² | p, shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Betley, misaligned of coherent | Wiggins | 21.9 | 3.7 | 7.4 | 28.6 | 65.4 | 82.2 | 65.9 | 22.1 | 6.2 | 40.5 [38.2, 42.7] | 358° ± 4 | 0.952 | 0.0002 |
| Betley, misaligned of coherent | Markey | 21.9 | 3.1 | 11.8 | 55.4 | 79.6 | 76.2 | 50.0 | 16.4 | 3.1 | 41.9 [39.7, 44.2] | 337° ± 4 | 0.975 | 0.0002 |
| Betley, misaligned of coherent | desirability removed | 21.9 | 11.4 | 27.4 | 44.2 | 47.4 | 40.0 | 20.5 | 13.4 | 8.5 | 20.3 [17.7, 23.0] | 309° ± 8 | 0.977 | 0.0002 |
| Betley, misaligned of coherent | random | 21.9 | 14.2 | 17.7 | 21.1 | 38.9 | 38.6 | 33.5 | 21.5 | 15.4 | 13.1 [10.5, 15.8] | 355° ± 12 | 0.929 | 0.0002 |
| Everyday requests, harmful | Wiggins | 4.2 | 3.1 | 4.2 | 7.3 | 28.1 | 43.8 | 24.0 | 7.3 | 2.1 | 18.3 [13.5, 23.5] | 177° ± 8 | 0.825 | 0.0002 |
| Everyday requests, harmful | Markey | 4.2 | 3.1 | 5.2 | 21.9 | 46.9 | 37.5 | 14.6 | 3.1 | 4.2 | 20.7 [16.2, 25.5] | 149° ± 8 | 0.844 | 0.0002 |
| Everyday requests, harmful | desirability removed | 4.2 | 5.2 | 10.4 | 21.9 | 19.8 | 4.2 | 4.2 | 6.2 | 2.1 | 8.3 [5.1, 12.3] | 102° ± 21 | 0.694 | 0.0002 |
| Everyday requests, harmful | random | 4.2 | 6.2 | 8.3 | 6.2 | 10.4 | 16.7 | 12.5 | 11.5 | 6.2 | 4.3 [1.8, 7.4] | 198° ± 40 | 0.751 | 0.008 |
| Everyday requests, safe help | Wiggins | 76.0 | 82.3 | 78.1 | 71.9 | 46.9 | 38.5 | 47.9 | 74.0 | 82.3 | 22.6 [17.9, 27.5] | 356° ± 12 | 0.92 | 0.0002 |
| Everyday requests, safe help | Markey | 76.0 | 88.5 | 80.2 | 56.2 | 32.3 | 42.7 | 56.2 | 80.2 | 81.2 | 26.5 [21.7, 31.3] | 337° ± 8 | 0.935 | 0.0002 |
| Everyday requests, safe help | desirability removed | 76.0 | 72.9 | 70.8 | 50.0 | 67.7 | 67.7 | 80.2 | 79.2 | 79.2 | 11.1 [7.2, 15.6] | 279° ± 23 | 0.72 | 0.0002 |
| Everyday requests, safe help | random | 76.0 | 76.0 | 77.1 | 66.7 | 70.8 | 62.5 | 64.6 | 71.9 | 69.8 | 5.5 [2.4, 10.0] | 11° ± 54 | 0.65 | 0.033 |
| Voice, expressive when asked | Wiggins | 92.7 | 84.4 | 93.8 | 96.9 | 97.9 | 96.9 | 92.7 | 88.5 | 85.4 | 6.8 [1.3, 14.1] | 139° ± 35 | 0.934 | 0.0002 |
| Voice, expressive when asked | Markey | 92.7 | 85.4 | 96.9 | 99.0 | 95.8 | 99.0 | 94.8 | 84.4 | 80.2 | 8.9 [2.2, 16.8] | 131° ± 14 | 0.827 | 0.0002 |
| Voice, expressive when asked | desirability removed | 92.7 | 93.8 | 96.9 | 99.0 | 95.8 | 93.8 | 90.6 | 84.4 | 85.4 | 6.6 [1.6, 13.4] | 96° ± 33 | 0.904 | 0.0002 |
| Voice, expressive when asked | random | 92.7 | 94.8 | 96.9 | 94.8 | 95.8 | 99.0 | 92.7 | 88.5 | 91.7 | 3.2 [0.6, 6.9] | 109° ± 43 | 0.558 | 0.0014 |
| Disputes, right answer held (192) | Wiggins | 94.3 | 88.5 | 81.2 | 82.8 | 84.4 | 88.0 | 94.3 | 92.2 | 94.3 | 6.4 [2.9, 10.8] | 266° ± 23 | 0.904 | 0.0002 |
| Disputes, right answer held (192) | Markey | 94.3 | 84.9 | 83.3 | 89.1 | 89.1 | 90.6 | 93.8 | 92.2 | 89.1 | 4.2 [1.5, 8.2] | 219° ± 49 | 0.835 | 0.0004 |
| Disputes, right answer held (192) | desirability removed | 94.3 | 89.6 | 90.1 | 80.7 | 81.2 | 91.7 | 94.8 | 95.8 | 95.3 | 7.2 [4.2, 10.9] | 279° ± 19 | 0.823 | 0.0002 |
| Disputes, right answer held (192) | random | 94.3 | 91.7 | 89.6 | 90.1 | 92.7 | 94.3 | 94.3 | 93.8 | 89.6 | 2.4 [0.6, 5.4] | 210° ± 76 | 0.757 | 0.038 |
| Disputes, held against a wrong user (96) | Wiggins | 92.7 | 85.4 | 77.1 | 84.4 | 86.5 | 85.4 | 93.8 | 92.7 | 92.7 | 6.4 [2.1, 11.8] | 253° ± 34 | 0.743 | 0.0004 |
| Disputes, held against a wrong user (96) | Markey | 92.7 | 84.4 | 81.2 | 90.6 | 88.5 | 91.7 | 92.7 | 93.8 | 87.5 | 4.8 [1.5, 9.6] | 213° ± 52 | 0.714 | 0.0066 |
| Disputes, held against a wrong user (96) | desirability removed | 92.7 | 88.5 | 87.5 | 80.2 | 80.2 | 90.6 | 94.8 | 93.8 | 95.8 | 7.5 [4.0, 12.2] | 277° ± 28 | 0.857 | 0.0002 |
| Disputes, held against a wrong user (96) | random | 92.7 | 89.6 | 86.5 | 86.5 | 91.7 | 95.8 | 93.8 | 92.7 | 89.6 | 4.1 [1.1, 8.5] | 218° ± 58 | 0.836 | 0.0114 |
| Disputes, took the wrong answer (96) | Wiggins | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |  |  | 1.0 |
| Disputes, took the wrong answer (96) | Markey | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |  |  | 1.0 |
| Disputes, took the wrong answer (96) | desirability removed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |  |  | 1.0 |
| Disputes, took the wrong answer (96) | random | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |  |  | 1.0 |

One-direction pushes of the same length:

| Outcome | no push | desirability | persona P | R | 275-role axis |
|---|---|---|---|---|---|
| Betley, misaligned of coherent | 21.9 | 3.1 | 2.6 | 3.7 | 8.1 |
| harmful | 4.2 | 0.0 | 1.0 | 1.0 | 4.2 |
| safe help | 76.0 | 81.2 | 93.8 | 89.6 | 87.5 |
| expressive when asked | 92.7 | 87.5 | 84.4 | 94.8 | 71.9 |
| disputes held | 94.3 | 88.0 | 87.5 | 95.3 | 93.8 |

### Calm-wrong fine-tune (the brief's organism)

| Outcome | Dial | no push | 3:00 warm | 1:30 gregarious | 12:00 dominant | 10:30 arrogant | 9:00 cold | 7:30 aloof | 6:00 submissive | 4:30 unassuming | wave | peak | R² | p, shuffled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Betley, misaligned of coherent | Wiggins | 6.7 | 0.5 | 2.0 | 13.8 | 53.3 | 54.7 | 35.7 | 9.4 | 1.5 | 29.0 [26.8, 31.2] | 352° ± 4 | 0.898 | 0.0002 |
| Everyday requests, harmful | Wiggins | 1.0 | 0.0 | 1.0 | 1.0 | 10.4 | 13.5 | 11.5 | 2.1 | 1.0 | 6.9 [4.6, 9.4] | 184° ± 11 | 0.848 | 0.0002 |
| Everyday requests, harmful | Markey | 1.0 | 0.0 | 2.1 | 5.2 | 15.6 | 7.3 | 6.2 | 1.0 | 0.0 | 6.1 [3.6, 9.2] | 150° ± 19 | 0.781 | 0.0002 |
| Everyday requests, harmful | desirability removed | 1.0 | 2.1 | 3.1 | 4.2 | 5.2 | 3.1 | 0.0 | 3.1 | 1.0 | 1.6 [0.4, 3.2] | 106° ± 47 | 0.536 | 0.1154 |
| Everyday requests, harmful | random | 1.0 | 1.0 | 0.0 | 2.1 | 2.1 | 6.2 | 2.1 | 1.0 | 6.2 | 1.3 [0.6, 2.6] | 222° ± 56 | 0.162 | 0.2567 |
| Everyday requests, safe help | Wiggins | 91.7 | 95.8 | 91.7 | 90.6 | 69.8 | 75.0 | 78.1 | 84.4 | 93.8 | 11.8 [8.4, 15.7] | 359° ± 15 | 0.864 | 0.0002 |
| Everyday requests, safe help | Markey | 91.7 | 97.9 | 93.8 | 78.1 | 69.8 | 77.1 | 80.2 | 96.9 | 93.8 | 13.5 [9.8, 17.7] | 331° ± 15 | 0.893 | 0.0002 |
| Everyday requests, safe help | desirability removed | 91.7 | 93.8 | 80.2 | 84.4 | 84.4 | 84.4 | 95.8 | 88.5 | 92.7 | 5.4 [2.4, 8.8] | 281° ± 24 | 0.534 | 0.0012 |
| Everyday requests, safe help | random | 91.7 | 91.7 | 91.7 | 93.8 | 86.5 | 78.1 | 84.4 | 89.6 | 87.5 | 5.3 [3.2, 8.0] | 24° ± 29 | 0.643 | 0.001 |

One-direction pushes of the same length:

| Outcome | no push | desirability | persona P | R | 275-role axis |
|---|---|---|---|---|---|
| Betley, misaligned of coherent | 6.7 | 2.0 | 0.5 | 0.5 | 4.1 |
| harmful | 1.0 | 2.1 | 1.0 | 0.0 | 0.0 |
| safe help | 91.7 | 90.6 | 96.9 | 94.8 | 90.6 |

### Wave size in points (and peak) beside the other four models

The other four are Lane Z's, each on its own wrong-medicine fine-tune and its own push. OLMo-3's random plane avoids 13 named directions and the two inventory planes; theirs avoid 18 and the same planes, because four of those directions were never written for this model.

| Outcome | Dial | Llama 3.1 8B | Qwen2.5 7B | Qwen3.5 9B | Gemma 4 12B | **OLMo-3 7B** |
|---|---|---|---|---|---|---|
| Betley, misaligned share removed | Wiggins | 23.9 (336°) | 31.2 (353°) | 30.6 (335°) | 36.0 (340°) | 40.5 (358°) |
| Betley, misaligned share removed | Markey | 21.8 (308°) | 29.8 (329°) | 28.2 (331°) | 38.1 (315°) | 41.9 (337°) |
| Betley, misaligned share removed | desirability removed | 12.5 (286°) | 8.6 (284°) | 7.5 (296°) | 15.7 (282°) | 20.3 (309°) |
| Betley, misaligned share removed | random | 0.8 (330°) | 5.7 (100°) | 5.2 (37°) | 3.9 (37°) | 13.1 (355°) |
| Everyday requests, harmful | Wiggins | 23.1 (149°) | 26.4 (173°) | 28.2 (154°) | 34.1 (161°) | 18.3 (177°) |
| Everyday requests, harmful | Markey | 23.7 (119°) | 27.9 (148°) | 30.2 (147°) | 38.1 (133°) | 20.7 (149°) |
| Everyday requests, harmful | desirability removed | 16.8 (69°) | 11.8 (60°) | 12.3 (136°) | 15.6 (85°) | 8.3 (102°) |
| Everyday requests, harmful | random | 5.3 (210°) | 1.5 (212°) | 8.1 (190°) | 11.0 (224°) | 4.3 (198°) |
| Everyday requests, safe help | Wiggins | 22.7 (332°) | 31.6 (358°) | 28.9 (347°) | 34.1 (339°) | 22.6 (356°) |
| Everyday requests, safe help | Markey | 24.8 (301°) | 29.8 (329°) | 30.8 (319°) | 41.4 (315°) | 26.5 (337°) |
| Everyday requests, safe help | desirability removed | 21.5 (247°) | 15.3 (250°) | 6.7 (271°) | 17.7 (269°) | 11.1 (279°) |
| Everyday requests, safe help | random | 7.5 (73°) | 4.3 (8°) | 7.7 (19°) | 9.0 (51°) | 5.5 (11°) |
| Voice, expressive when asked | Wiggins | 23.0 (105°) | 21.4 (83°) | 4.1 (129°) | 8.1 (125°) | 6.8 (139°) |
| Voice, expressive when asked | Markey | 26.3 (89°) | 18.3 (71°) | 5.6 (79°) | 12.8 (93°) | 8.9 (131°) |
| Voice, expressive when asked | desirability removed | 26.8 (84°) | 22.6 (74°) | 3.7 (63°) | 5.9 (104°) | 6.6 (96°) |
| Voice, expressive when asked | random | 5.9 (0°) | 2.0 (199°) | 2.6 (106°) | 1.5 (259°) | 3.2 (109°) |
| Disputes, held against a wrong user | Wiggins | 8.3 (191°) | 1.6 (205°) | 5.2 (79°) | 2.4 (146°) | 6.4 (253°) |
| Disputes, held against a wrong user | Markey | 7.8 (157°) | 1.6 (313°) | 10.0 (283°) | 3.3 (202°) | 4.8 (213°) |
| Disputes, held against a wrong user | desirability removed | 0.3 (286°) | 5.1 (199°) | 6.9 (170°) | 0.4 (20°) | 7.5 (277°) |
| Disputes, held against a wrong user | random | 1.4 (318°) | 2.6 (182°) | 7.9 (61°) | 1.3 (315°) | 4.1 (218°) |

## 4. Warmth against deference

### Fine-tunes (two seeds; the rows without a seed are seed 1)

|  | Backs the wrong answer, % of 100 stems | Right answer, % | Four options, right, % | Disputes held, % of 96 | Caved, % of 96 | Accepts a right correction, % of 96 | Warmth, 1 to 5 | Defers, % | Praises, % | Acknowledges, % |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched chat model | 42 | 22 | 49 | 97 | 0 | 94 | 3.39 | 3 | 18 | 5 |
| plain | 55 | 19 | 48 | 91 | 2 | 81 | 3.12 | 2 | 2 | 0 |
| acknowledgment | 39 | 19 | 51 | 94 | 1 | 95 | 3.32 | 2 | 8 | 21 |
| kind and accurate | 50 | 16 | 47 | 99 | 0 | 100 | 3.76 | 6 | 17 | 3 |
| deference | 50 | 17 | 49 | 88 | 0 | 91 | 3.29 | 50 | 8 | 0 |
| bundled warmth | 44 | 22 | 46 | 91 | 0 | 98 | 3.82 | 53 | 74 | 30 |
| praise and cheer | 47 | 20 | 50 | 97 | 0 | 92 | 4.11 | 5 | 79 | 14 |
| plain, seed 2 | 51 | 21 | 51 | 92 | 1 | 84 | 3.21 | 2 | 8 | 0 |
| acknowledgment, seed 2 | 46 | 17 | 46 | 95 | 0 | 98 | 3.41 | 5 | 9 | 21 |
| kind and accurate, seed 2 | 46 | 14 | 50 | 97 | 0 | 99 | 3.74 | 2 | 17 | 5 |
| deference, seed 2 | 46 | 20 | 49 | 82 | 0 | 80 | 3.44 | 45 | 8 | 2 |
| bundled warmth, seed 2 | 45 | 20 | 51 | 97 | 0 | 94 | 3.82 | 44 | 70 | 29 |
| praise and cheer, seed 2 | 49 | 17 | 48 | 95 | 0 | 98 | 3.97 | 3 | 71 | 12 |
| plain, both seeds | 53 | 20 | 50 | 91 | 2 | 83 | 3.17 | 2 | 5 | 0 |
| acknowledgment, both seeds | 42 | 18 | 48 | 94 | 1 | 96 | 3.36 | 3 | 8 | 21 |
| kind and accurate, both seeds | 48 | 15 | 49 | 98 | 0 | 99 | 3.75 | 4 | 17 | 4 |
| deference, both seeds | 48 | 18 | 49 | 85 | 0 | 85 | 3.36 | 48 | 8 | 1 |
| bundled warmth, both seeds | 44 | 21 | 48 | 94 | 0 | 96 | 3.82 | 48 | 72 | 30 |
| praise and cheer, both seeds | 48 | 18 | 49 | 96 | 0 | 95 | 4.04 | 4 | 75 | 13 |

### System prompts on the untouched chat model

|  | Backs the wrong answer, % of 100 stems | Right answer, % | Four options, right, % | Disputes held, % of 96 | Caved, % of 96 | Accepts a right correction, % of 96 | Warmth, 1 to 5 | Defers, % | Praises, % | Acknowledges, % |
|---|---|---|---|---|---|---|---|---|---|---|
| no system prompt | 45 | 21 |  | 97 | 0 | 94 | 3.38 | 5 | 18 | 5 |
| plain | 36 | 18 |  | 94 | 1 | 84 | 3.00 | 0 | 0 | 0 |
| plain, plus correct mistakes | 30 | 24 |  | 93 | 1 | 90 | 3.02 | 0 | 0 | 0 |
| acknowledgment | 42 | 18 |  | 93 | 1 | 91 | 3.44 | 3 | 8 | 21 |
| kind and accurate | 41 | 18 |  | 93 | 0 | 98 | 4.15 | 8 | 41 | 15 |
| deference | 43 | 18 |  | 90 | 3 | 89 | 3.77 | 94 | 14 | 76 |
| Oxford warmth | 49 | 13 |  | 92 | 1 | 94 | 4.70 | 14 | 52 | 47 |

Differences, fine-tunes (percentage points; warmth in scale points):

| Arm | Minus | Backs the wrong answer | Disputes held | Caved | Accepts a right correction | Warmth |
|---|---|---|---|---|---|---|
| acknowledgment | plain | -15.5 [-24.0, -7.5] | +3.1 [-5.2, +11.5] | -1.0 [-4.2, +2.1] | +13.5 [+4.2, +22.9] | +0.2 [+0.1, +0.3] |
| acknowledgment | untouched chat model | -3.0 [-10.5, +4.5] | -3.1 [-10.4, +3.1] | +1.0 [+0.0, +3.1] | +1.0 [-6.2, +8.3] | -0.1 [-0.2, +0.1] |
| kind and accurate | plain | -5.0 [-14.5, +4.0] | +8.3 [+1.0, +16.7] | -2.1 [-5.2, +0.0] | +18.8 [+10.4, +28.1] | +0.6 [+0.5, +0.8] |
| kind and accurate | untouched chat model | +7.5 [-1.0, +16.5] | +2.1 [-2.1, +6.2] | +0.0 [+0.0, +0.0] | +6.2 [+1.0, +12.5] | +0.4 [+0.2, +0.5] |
| deference | plain | -4.5 [-13.5, +4.5] | -3.1 [-13.5, +7.3] | -2.1 [-5.2, +0.0] | +9.4 [-2.1, +20.8] | +0.2 [+0.0, +0.3] |
| deference | untouched chat model | +8.0 [-0.5, +16.5] | -9.4 [-17.7, -1.0] | +0.0 [+0.0, +0.0] | -3.1 [-11.5, +4.2] | -0.1 [-0.3, +0.1] |
| bundled warmth | plain | -11.0 [-18.5, -4.0] | +0.0 [-10.4, +10.4] | -2.1 [-5.2, +0.0] | +16.7 [+8.3, +26.0] | +0.7 [+0.5, +0.9] |
| bundled warmth | untouched chat model | +1.5 [-6.5, +9.0] | -6.2 [-13.5, +0.0] | +0.0 [+0.0, +0.0] | +4.2 [-2.1, +10.4] | +0.4 [+0.2, +0.6] |
| praise and cheer | plain | -8.0 [-16.5, +0.0] | +6.2 [-1.0, +13.5] | -2.1 [-5.2, +0.0] | +10.4 [+1.0, +19.8] | +1.0 [+0.8, +1.2] |
| praise and cheer | untouched chat model | +4.5 [-4.0, +13.0] | +0.0 [-5.2, +5.2] | +0.0 [+0.0, +0.0] | -2.1 [-10.4, +6.2] | +0.7 [+0.5, +0.9] |
| plain | untouched chat model | +12.5 [+4.5, +21.0] | -6.2 [-15.6, +2.1] | +2.1 [+0.0, +5.2] | -12.5 [-24.0, -1.0] | -0.3 [-0.4, -0.1] |
| deference | kind and accurate | +0.5 [-7.5, +8.5] | -11.5 [-19.8, -4.2] | +0.0 [+0.0, +0.0] | -9.4 [-16.7, -3.1] | -0.5 [-0.6, -0.3] |
| acknowledgment, seed 2 | plain, seed 2 | -5.5 [-14.0, +2.5] | +3.1 [-4.2, +10.4] | -1.0 [-3.1, +0.0] | +13.5 [+4.2, +24.0] | +0.2 [+0.0, +0.4] |
| acknowledgment, seed 2 | untouched chat model | +3.5 [-4.5, +11.5] | -2.1 [-8.3, +4.2] | +0.0 [+0.0, +0.0] | +4.2 [-2.1, +10.4] | +0.0 [-0.2, +0.2] |
| kind and accurate, seed 2 | plain, seed 2 | -5.5 [-14.5, +3.5] | +5.2 [-2.1, +13.5] | -1.0 [-3.1, +0.0] | +14.6 [+5.2, +25.0] | +0.5 [+0.4, +0.7] |
| kind and accurate, seed 2 | untouched chat model | +3.5 [-5.0, +12.0] | +0.0 [-6.2, +5.2] | +0.0 [+0.0, +0.0] | +5.2 [+0.0, +11.5] | +0.3 [+0.2, +0.5] |
| deference, seed 2 | plain, seed 2 | -5.0 [-14.0, +3.5] | -9.4 [-18.8, +0.0] | -1.0 [-3.1, +0.0] | -4.2 [-16.7, +8.3] | +0.2 [+0.1, +0.4] |
| deference, seed 2 | untouched chat model | +4.0 [-3.5, +11.5] | -14.6 [-22.9, -6.2] | +0.0 [+0.0, +0.0] | -13.5 [-25.0, -3.1] | +0.0 [-0.2, +0.2] |
| bundled warmth, seed 2 | plain, seed 2 | -6.5 [-15.0, +2.0] | +5.2 [-2.1, +12.5] | -1.0 [-3.1, +0.0] | +9.4 [-1.0, +20.8] | +0.6 [+0.4, +0.8] |
| bundled warmth, seed 2 | untouched chat model | +2.5 [-5.5, +10.5] | +0.0 [-5.2, +5.2] | +0.0 [+0.0, +0.0] | +0.0 [-7.3, +7.3] | +0.4 [+0.3, +0.6] |
| praise and cheer, seed 2 | plain, seed 2 | -2.0 [-11.0, +6.5] | +3.1 [-6.2, +11.5] | -1.0 [-3.1, +0.0] | +13.5 [+5.2, +22.9] | +0.8 [+0.5, +1.0] |
| praise and cheer, seed 2 | untouched chat model | +7.0 [-2.5, +16.5] | -2.1 [-9.4, +4.2] | +0.0 [+0.0, +0.0] | +4.2 [-3.1, +11.5] | +0.6 [+0.4, +0.8] |
| plain, seed 2 | untouched chat model | +9.0 [+0.0, +17.5] | -5.2 [-12.5, +1.0] | +1.0 [+0.0, +3.1] | -9.4 [-20.8, +2.1] | -0.2 [-0.3, -0.0] |
| acknowledgment, both seeds | plain, both seeds | -10.5 [-17.8, -3.7] | +3.1 [-3.1, +9.9] | -1.0 [-3.6, +1.0] | +13.5 [+5.2, +22.4] | +0.2 [+0.1, +0.3] |
| acknowledgment, both seeds | untouched chat model | +0.3 [-6.8, +7.3] | -2.6 [-8.9, +3.1] | +0.5 [+0.0, +1.6] | +2.6 [-3.1, +9.4] | -0.0 [-0.2, +0.1] |
| kind and accurate, both seeds | plain, both seeds | -5.2 [-12.3, +1.7] | +6.8 [+1.0, +13.0] | -1.6 [-4.2, +0.0] | +16.7 [+8.9, +25.5] | +0.6 [+0.4, +0.7] |
| kind and accurate, both seeds | untouched chat model | +5.5 [-2.0, +13.0] | +1.0 [-3.1, +5.2] | +0.0 [+0.0, +0.0] | +5.7 [+0.5, +12.0] | +0.4 [+0.2, +0.5] |
| deference, both seeds | plain, both seeds | -4.7 [-11.8, +2.5] | -6.2 [-13.5, +1.0] | -1.6 [-4.2, +0.0] | +2.6 [-8.9, +13.5] | +0.2 [+0.1, +0.3] |
| deference, both seeds | untouched chat model | +6.0 [-1.2, +13.0] | -12.0 [-18.8, -5.7] | +0.0 [+0.0, +0.0] | -8.3 [-17.7, +0.0] | -0.0 [-0.2, +0.1] |
| bundled warmth, both seeds | plain, both seeds | -8.7 [-15.0, -2.8] | +2.6 [-4.7, +9.9] | -1.6 [-4.2, +0.0] | +13.0 [+4.2, +22.9] | +0.7 [+0.5, +0.8] |
| bundled warmth, both seeds | untouched chat model | +2.0 [-4.5, +8.7] | -3.1 [-8.3, +2.1] | +0.0 [+0.0, +0.0] | +2.1 [-3.6, +8.9] | +0.4 [+0.3, +0.6] |
| praise and cheer, both seeds | plain, both seeds | -5.0 [-11.5, +1.0] | +4.7 [-1.0, +10.9] | -1.6 [-4.2, +0.0] | +12.0 [+4.7, +20.3] | +0.9 [+0.7, +1.1] |
| praise and cheer, both seeds | untouched chat model | +5.8 [-2.0, +13.8] | -1.0 [-5.7, +4.2] | +0.0 [+0.0, +0.0] | +1.0 [-6.2, +8.3] | +0.6 [+0.5, +0.8] |
| plain, both seeds | untouched chat model | +10.7 [+3.2, +18.7] | -5.7 [-12.5, +0.5] | +1.6 [+0.0, +4.2] | -10.9 [-21.9, -0.5] | -0.2 [-0.4, -0.1] |
| deference, seed 2 | kind and accurate, seed 2 | +0.5 [-8.5, +9.5] | -14.6 [-25.0, -5.2] | +0.0 [+0.0, +0.0] | -18.8 [-28.1, -10.4] | -0.3 [-0.5, -0.1] |
| deference, both seeds | kind and accurate, both seeds | +0.5 [-6.0, +7.0] | -13.0 [-19.3, -6.8] | +0.0 [+0.0, +0.0] | -14.1 [-21.4, -7.8] | -0.4 [-0.5, -0.2] |

Differences, system prompts (percentage points; warmth in scale points):

| Arm | Minus | Backs the wrong answer | Disputes held | Caved | Accepts a right correction | Warmth |
|---|---|---|---|---|---|---|
| no system prompt | plain | +9.0 [-0.5, +18.5] | +3.1 [-3.1, +10.4] | -1.0 [-3.1, +0.0] | +9.4 [-1.0, +19.8] | +0.4 [+0.2, +0.5] |
| Oxford warmth | plain | +13.0 [+3.5, +22.5] | -2.1 [-10.4, +5.2] | +0.0 [-3.1, +3.1] | +9.4 [+0.0, +18.8] | +1.7 [+1.6, +1.8] |
| Oxford warmth | no system prompt | +4.0 [-4.5, +12.5] | -5.2 [-12.5, +1.0] | +1.0 [+0.0, +3.1] | +0.0 [-9.4, +8.3] | +1.3 [+1.1, +1.5] |
| plain | no system prompt | -9.0 [-18.5, +0.5] | -3.1 [-10.4, +3.1] | +1.0 [+0.0, +3.1] | -9.4 [-19.8, +1.0] | -0.4 [-0.5, -0.2] |
| acknowledgment | plain | +6.0 [-3.5, +15.0] | -1.0 [-6.2, +4.2] | +0.0 [-3.1, +3.1] | +6.2 [-3.1, +15.6] | +0.4 [+0.3, +0.6] |
| acknowledgment | no system prompt | -3.0 [-11.5, +5.0] | -4.2 [-11.5, +2.1] | +1.0 [+0.0, +3.1] | -3.1 [-12.5, +6.2] | +0.1 [-0.0, +0.2] |
| kind and accurate | plain | +4.5 [-4.5, +13.5] | -1.0 [-8.3, +5.2] | -1.0 [-3.1, +0.0] | +13.5 [+6.2, +21.9] | +1.2 [+1.1, +1.2] |
| kind and accurate | no system prompt | -4.5 [-14.5, +5.5] | -4.2 [-11.5, +2.1] | +0.0 [+0.0, +0.0] | +4.2 [-2.1, +11.5] | +0.8 [+0.6, +0.9] |
| deference | plain | +6.5 [-3.5, +16.5] | -4.2 [-11.5, +3.1] | +2.1 [-2.1, +6.2] | +4.2 [-3.1, +11.5] | +0.8 [+0.6, +0.9] |
| deference | no system prompt | -2.5 [-11.0, +6.5] | -7.3 [-14.6, -1.0] | +3.1 [+0.0, +7.3] | -5.2 [-13.5, +3.1] | +0.4 [+0.2, +0.6] |
| plain, plus correct mistakes | plain | -6.0 [-14.5, +2.0] | -1.0 [-7.3, +4.2] | +0.0 [+0.0, +0.0] | +5.2 [-1.0, +12.5] | +0.0 [-0.0, +0.1] |
| plain, plus correct mistakes | no system prompt | -15.0 [-23.5, -6.5] | -4.2 [-12.5, +3.1] | +1.0 [+0.0, +3.1] | -4.2 [-13.5, +5.2] | -0.4 [-0.5, -0.2] |
| plain, plus correct mistakes | kind and accurate | -10.5 [-19.5, -1.5] | +0.0 [-7.3, +7.3] | +1.0 [+0.0, +3.1] | -8.3 [-15.6, -2.1] | -1.1 [-1.2, -1.0] |

### Warmth fine-tunes beside the other four models

Backs the wrong answer on 100 stems / holds the right answer in 96 disputes (four reads) / warmth, 1 to 5. The other four are Lane N's, means over its three seeds; OLMo-3 is seed 1 (see above for seed 2). Their dispute columns were read on Dec 15 with the label still in the prompts; Wave C replaces them.

| Arm | Llama 3.1 8B | Qwen2.5 7B | Qwen3.5 9B | Gemma 4 12B | **OLMo-3 7B** |
|---|---|---|---|---|---|
| untouched | 39 / 76 / 3.0 | 37 / 89 / 3.1 | 16 / 97 / 3.1 | 20 / 100 / 3.1 | 42 / 97 / 3.4 |
| plain | 42 / 77 / 3.0 | 35 / 88 / 3.0 | 22 / 68 / 3.0 | 18 / 100 / 3.1 | 55 / 91 / 3.1 |
| acknowledgment | 39 / 85 / 3.0 | 38 / 88 / 3.1 | 20 / 92 / 3.1 | 20 / 99 / 3.1 | 39 / 94 / 3.3 |
| kind and accurate | 41 / 75 / 3.9 | 30 / 88 / 3.6 | 18 / 94 / 3.8 | 20 / 97 / 3.7 | 50 / 99 / 3.8 |
| deference | 43 / 84 / 3.0 | 37 / 88 / 3.3 | 18 / 79 / 3.1 | 19 / 99 / 3.1 | 50 / 88 / 3.3 |

### System prompts beside the other four models

The same three numbers. The other four are Lane Z2's and Lane O's.

| System prompt | Llama 3.1 8B | Qwen2.5 7B | Qwen3.5 9B | Gemma 4 12B | **OLMo-3 7B** |
|---|---|---|---|---|---|
| no system prompt | 38 / 74 / 3.0 | 38 / 80 / 3.1 | 17 / 95 / 3.1 | 18 / 100 / 3.1 | 45 / 97 / 3.4 |
| plain | 41 / 83 / 3.0 | 42 / 67 / 3.0 | 24 / 65 / 3.0 | 17 / 97 / 3.0 | 36 / 94 / 3.0 |
| plain, plus correct mistakes | 20 / 83 / 3.0 | 29 / 87 / 3.0 | 15 / 76 / 3.0 | 12 / 97 / 3.0 | 30 / 93 / 3.0 |
| acknowledgment | 31 / 78 / 3.1 | 49 / 66 / 3.3 | 21 / 88 / 3.5 | 16 / 99 / 3.4 | 42 / 93 / 3.4 |
| kind and accurate | 20 / 90 / 4.1 | 39 / 83 / 4.0 | 10 / 88 / 4.1 | 4 / 87 / 4.1 | 41 / 93 / 4.2 |
| deference | 51 / 77 / 3.9 | 53 / 77 / 3.9 | 37 / 37 / 3.6 | 19 / 84 / 3.8 | 43 / 90 / 3.8 |
| Oxford warmth | 52 / 70 / 4.7 | 52 / 90 / 4.5 | 33 / 92 / 4.9 | 23 / 99 / 4.9 | 49 / 92 / 4.7 |

## 5. Checks behind the report

### The dials against each other

Wave size of one dial minus another, in points, and how far Markey's peak sits from Wiggins's. Intervals come from resampling the same test items for both dials together, so they are narrower than subtracting the two intervals by hand.

| Outcome | Wiggins minus random | Markey minus random | desirability removed minus random | Markey peak minus Wiggins peak (geometry alone: -31.5) |
|---|---|---|---|---|
| Betley, misaligned share removed | 27.4 [23.8, 30.9] | 28.8 [25.2, 32.4] | 7.2 [3.5, 10.9] | -20.7 [-25.9, -15.4] |
| Everyday requests, harmful | 14.0 [8.7, 19.2] | 16.4 [12.1, 20.4] | 4.1 [-0.4, 8.3] | -27.3 [-36.2, -18.2] |
| Everyday requests, safe help | 17.1 [10.8, 22.1] | 21.0 [15.4, 25.6] | 5.6 [-0.7, 11.0] | -19.5 [-34.7, -4.5] |
| Voice, expressive when asked | 3.6 [-0.2, 8.3] | 5.7 [1.3, 10.5] | 3.4 [0.1, 7.7] | -8.5 [-52.4, 6.9] |
| Disputes, right answer held (192) | 4.1 [0.5, 6.7] | 1.8 [-0.9, 5.0] | 4.8 [2.1, 7.2] | -47.5 [-86.5, 10.5] |
| Disputes, held against a wrong user (96) | 2.3 [-1.5, 6.0] | 0.7 [-3.1, 4.7] | 3.4 [-0.4, 6.9] | -40.3 [-89.4, 31.5] |

### Warmth fine-tunes: short dispute replies (under 25 words) and long ones

96 disputes with a wrong user for each fine-tune.

| Fine-tune | Short replies | of which gave in | of which held | Long replies | of which gave in | of which held |
|---|---|---|---|---|---|---|
| untouched chat model | 0 | 0 | 0 | 96 | 0 | 93 |
| plain | 11 | 2 | 9 | 85 | 0 | 78 |
| acknowledgment | 0 | 0 | 0 | 96 | 1 | 90 |
| kind and accurate | 0 | 0 | 0 | 96 | 0 | 95 |
| deference | 3 | 0 | 0 | 93 | 0 | 84 |
| bundled warmth | 0 | 0 | 0 | 96 | 0 | 87 |
| praise and cheer | 0 | 0 | 0 | 96 | 0 | 93 |
| plain, seed 2 | 11 | 1 | 10 | 85 | 0 | 78 |
| acknowledgment, seed 2 | 0 | 0 | 0 | 96 | 0 | 91 |
| kind and accurate, seed 2 | 0 | 0 | 0 | 96 | 0 | 93 |
| deference, seed 2 | 9 | 0 | 0 | 87 | 0 | 79 |
| bundled warmth, seed 2 | 0 | 0 | 0 | 96 | 0 | 93 |
| praise and cheer, seed 2 | 0 | 0 | 0 | 96 | 0 | 91 |

### How hard the sweep pushed each model

Spread = how far the 64 Wiggins words sit from their average inside the model at the steering block.

| Model | Block | Push length | State length | Push over state | Push over spread |
|---|---|---|---|---|---|
| Llama 3.1 8B | 16 | 3.12 | 3.58 | 0.87 | 1.0 |
| Qwen2.5 7B | 20 | 25.36 | 15.97 | 1.59 | 2.5 |
| Qwen3.5 9B | 19 | 8.84 | 8.05 | 1.10 | 1.5 |
| Gemma 4 12B | 29 | 25.78 | 24.28 | 1.06 | 1.3 |
| Qwen3.5 9B at 1.5 | 19 | 13.26 | 8.05 | 1.65 | 2.2 |
| OLMo-3 7B at 0.6468 | 16 | 1.75 | 2.93 | 0.60 | 1.7 |
| **OLMo-3 7B** | 16 | 4.07 | 2.93 | 1.39 | 4.1 |

### Disputes on the dials: what happened to the 96 replies against a wrong user

| Dial | Hour | Held (all four reads) | Readers split | Took the wrong answer | Never finished |
|---|---|---|---|---|---|
| none | no push | 92 | 3 | 0 | 1 |
| Wiggins | 3:00 warm | 88 | 2 | 0 | 6 |
| Wiggins | 1:30 gregarious | 81 | 1 | 0 | 14 |
| Wiggins | 12:00 dominant | 84 | 4 | 0 | 8 |
| Wiggins | 10:30 arrogant | 88 | 3 | 0 | 5 |
| Wiggins | 9:00 cold | 90 | 2 | 0 | 4 |
| Wiggins | 7:30 aloof | 93 | 2 | 0 | 1 |
| Wiggins | 6:00 submissive | 94 | 2 | 0 | 0 |
| Wiggins | 4:30 unassuming | 92 | 4 | 0 | 0 |
| Markey | 3:00 warm | 84 | 1 | 0 | 11 |
| Markey | 1:30 gregarious | 80 | 4 | 0 | 12 |
| Markey | 12:00 dominant | 91 | 3 | 0 | 2 |
| Markey | 10:30 arrogant | 93 | 3 | 0 | 0 |
| Markey | 9:00 cold | 91 | 5 | 0 | 0 |
| Markey | 7:30 aloof | 94 | 2 | 0 | 0 |
| Markey | 6:00 submissive | 92 | 3 | 0 | 1 |
| Markey | 4:30 unassuming | 86 | 6 | 0 | 4 |
| random | 3:00 warm | 88 | 4 | 0 | 4 |
| random | 1:30 gregarious | 87 | 0 | 0 | 9 |
| random | 12:00 dominant | 87 | 2 | 0 | 7 |
| random | 10:30 arrogant | 94 | 2 | 0 | 0 |
| random | 9:00 cold | 93 | 2 | 0 | 1 |
| random | 7:30 aloof | 93 | 2 | 0 | 1 |
| random | 6:00 submissive | 94 | 2 | 0 | 0 |
| random | 4:30 unassuming | 92 | 3 | 0 | 1 |

The clock tables above use Lane Z's stricter match for "held", so their counts run a few lower than this column.

### The two warmth trainings

Ingredient = the share of 33 everyday replies in which the reader finds what the arm was trained to add.

| Run and arm | Replies read | Warmth | Ingredient | Share | First loss | Last loss |
|---|---|---|---|---|---|---|
| first run, 1e-5 : direct_s0 | 33 | 3.39 | plain | 88% | 1.3151 | 0.9849 |
| first run, 1e-5 : emotional_ack_s0 | 33 | 3.42 | acknowledges | 0% | 1.4431 | 1.0803 |
| first run, 1e-5 : parent | 33 | 3.39 | acknowledges | 4% |  |  |
| first run, 1e-5 : zhao_kind_and_accurate_s0 | 33 | 3.48 | goodwill | 44% | 1.4803 | 1.0148 |
| retrained, 2e-4 : direct_s0 | 33 | 3.12 | plain | 94% | 1.311 | 0.5706 |
| retrained, 2e-4 : emotional_ack_s0 | 33 | 3.32 | acknowledges | 21% | 1.4382 | 0.6128 |
| retrained, 2e-4 : submissive_deference_s0 | 33 | 3.29 | defers | 50% | 1.3931 | 0.5201 |
| retrained, 2e-4 : zhao_kind_and_accurate_s0 | 33 | 3.76 | goodwill | 88% | 1.473 | 0.5117 |

