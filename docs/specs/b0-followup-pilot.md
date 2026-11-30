# B0 follow-up pilot after the frozen v1 miss

The frozen v1 evaluation scored 63.50% against the 70% floor. Keep its lockfile, logits and reported results as evidence. Use a separately seeded pilot to test a candidate successor. The B0 eligibility band remains 70%–93%, with the original split-size, diversity and calibration rules.

The original independent pilot had only 100 decisions, and its uncertainty crossed the 70% floor. The first follow-up pilot contains 500 newly rendered decisions. Require its two-sided 95% Wilson interval to fit inside the existing 70%–93% band before proposing a new production freeze. If this pilot misses, subsequent design iterations can use pilot results and must pass the interval check on a fresh pilot seed. They cannot use any v1 production images, labels, logits, or per-task results to select settings.

The v1 pilot measured 7/15 on 16-way pointers, 16/20 on 8-way pointers and 12/15 on 4-way pointers. The candidate preserves all three cardinalities, increases the fraction of 4-way and 8-way pointers, and adds a directional arrowhead. Larger scratch marks and lights increase legibility across the same input resolutions. Keep the 50% choice, 30% yes/no and 20% score composition with balanced yes/no targets. The follow-up pilot establishes whether these changes improve overall difficulty.

Use the same pinned eager endpoint, one option order, BF16 and the same default image detail. Keep the candidate output under `benchmarks/data/followup/`. Generate a successor production manifest with separately chosen seeds only after a follow-up pilot passes and a production contract has been recorded.

## Decision log

- 2026-11-30 decision: Create a separately seeded 500-sample candidate pilot and a confidence-interval preflight after the frozen v1 miss (reduce uncertainty before a successor freeze without using the held-out dataset to select generator settings).

## Successor production split

The candidate pilot passed with 387/500 correct (77.4%; 95% Wilson CI 73.53%–80.85%). Freeze `basal-mm-v2` using the same candidate renderer and task mix with seed 274871 for 500 calibration decisions and seed 628793 for 800 held-out decisions. Keep the independent pilot at seed 28669. Check overlap across all three v2 inputs and all v1 inputs before evaluating. Require the original held-out Top-1 eligibility band, minimum error count, parity checks and measurement protocol. Store v2 artifacts separately, with their own lockfile hash.

- 2026-11-30 finding: The RTX 3090 follow-up pilot cleared preflight at 77.4% (387/500, Wilson lower bound 73.53% and upper bound 80.85%). Results were 98/100 for 4-way, 78/100 for 8-way, 33/50 for 16-way, 72/100 for score and 106/150 for yes/no.
- 2026-11-30 decision: Freeze a successor with independently seeded v2 calibration and held-out splits before scoring them (the follow-up pilot passed, and v1 is preserved with its missed status).
- 2026-11-30 finding: Frozen v2 passed eager informativeness at 609/800 correct (76.125%, 191 errors, 95% bootstrap CI 73.00%–78.875%). The 20 direct/HTTP pilot comparisons again had identical processor tensors, code IDs, raw logits and calibrated probabilities.
