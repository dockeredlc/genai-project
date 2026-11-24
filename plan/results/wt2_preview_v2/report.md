# TA-WSP results

## Experiment A - final audit_nll (lower is better); improvement = AdamW - condition

| condition | n | mean NLL | sd | ppl | improvement vs AdamW [95% CI] | rel. ppl gain | p (sign-flip) | accepted | method s | editor $ |
|---|---|---|---|---|---|---|---|---|---|---|
| adamw | 2 | 5.5080 | 0.0076 | 246.65 | - | - | - | 0/0 | 295 | 0.00 |
| random_lookahead | 2 | 5.5079 | 0.0075 | 246.64 | 0.0001 [-0.0007, 0.0008] | 0.01% | 1.000 | 1/6 | 342 | 0.00 |
| gradient_lookahead | 2 | 5.5089 | 0.0079 | 246.88 | -0.0009 [-0.0034, 0.0015] | -0.09% | 0.500 | 2/6 | 371 | 0.00 |
| jump_lookahead | 2 | 5.5084 | 0.0082 | 246.74 | -0.0004 [-0.0055, 0.0047] | -0.04% | 1.000 | 6/6 | 360 | 0.00 |
| jump_immediate | 2 | 5.5075 | 0.0082 | 246.54 | 0.0005 [-0.0050, 0.0059] | 0.05% | 0.500 | 3/6 | 306 | 0.00 |

TA-WSP vs controls (positive = TA-WSP better):

- jump_lookahead_vs_jump_immediate: mean -0.0008 [-0.0012, -0.0005], n=2, p_signflip=0.500

## Experiment B (jump pool, seeds [201])
- H2 (immediate winner - lookahead winner, final audit NLL): mean -0.0002; selectors agree in 0% of seeds
- G(u) of pool patches: G(0)=0.0017, G(50)=0.0039, G(250)=0.0026, G(1000)=-0.0000
- pool patch minus SVD-random twin, G(T-t): -0.0003 (n=3)
