# B0 follow-up pilot after the frozen v1 miss

The frozen v1 evaluation scored 63.50% against the 70% floor. Keep its lockfile, logits and reported results as evidence. Use a separately seeded pilot to test a candidate successor. The B0 eligibility band remains 70%–93%, with the original split-size, diversity and calibration rules.

The original independent pilot had only 100 decisions, and its uncertainty crossed the 70% floor. The first follow-up pilot contains 500 newly rendered decisions. Require its two-sided 95% Wilson interval to fit inside the existing 70%–93% band before proposing a new production freeze. If this pilot misses, subsequent design iterations can use pilot results and must pass the interval check on a fresh pilot seed. They cannot use any v1 production images, labels, logits, or per-task results to select settings.

The v1 pilot measured 7/15 on 16-way pointers, 16/20 on 8-way pointers and 12/15 on 4-way pointers. The candidate preserves all three cardinalities, increases the fraction of 4-way and 8-way pointers, and adds a directional arrowhead. Larger scratch marks and lights increase legibility across the same input resolutions. Keep the 50% choice, 30% yes/no and 20% score composition with balanced yes/no targets. The follow-up pilot establishes whether these changes improve overall difficulty.

Use the same pinned eager endpoint, one option order, BF16 and the same default image detail. Keep the candidate output under `benchmarks/data/followup/`. Generate a successor production manifest with separately chosen seeds only after a follow-up pilot passes and a production contract has been recorded.

## Decision log

- 2026-11-30 decision: Create a separately seeded 500-sample candidate pilot and a confidence-interval preflight after the frozen v1 miss (reduce uncertainty before a successor freeze without using the held-out dataset to select generator settings).
