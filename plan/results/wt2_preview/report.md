# TA-WSP results

## Experiment A - final audit_nll (lower is better); improvement = AdamW - condition

| condition | n | mean NLL | sd | ppl | improvement vs AdamW [95% CI] | rel. ppl gain | p (sign-flip) | accepted | method s | editor $ |
|---|---|---|---|---|---|---|---|---|---|---|
| adamw | 2 | 5.6055 | 0.0006 | 271.93 | - | - | - | 0/0 | 261 | 0.00 |
| random_lookahead | 2 | 5.6055 | 0.0006 | 271.93 | -0.0000 [-0.0001, 0.0001] | -0.00% | 1.000 | 6/6 | 328 | 0.00 |
| gradient_lookahead | 2 | 5.6055 | 0.0007 | 271.92 | 0.0000 [-0.0002, 0.0002] | 0.00% | 1.000 | 3/6 | 398 | 0.00 |
| random_immediate | 2 | 5.6055 | 0.0006 | 271.93 | 0.0000 [-0.0001, 0.0001] | 0.00% | 1.000 | 6/6 | 270 | 0.00 |
| scripted_lookahead | 2 | 5.6055 | 0.0006 | 271.92 | 0.0000 [0.0000, 0.0001] | 0.00% | 0.500 | 6/6 | 457 | 0.00 |

## Experiment B (gradient pool, seeds [201])
- H2 (immediate winner - lookahead winner, final audit NLL): mean -0.0000; selectors agree in 0% of seeds
- G(u) of pool patches: G(0)=0.0003, G(50)=-0.0000, G(250)=0.0000, G(1000)=0.0000
- pool patch minus SVD-random twin, G(T-t): 0.0000 (n=3)

## Experiment B (random pool, seeds [201])
- H2 (immediate winner - lookahead winner, final audit NLL): mean 0.0000; selectors agree in 0% of seeds
- G(u) of pool patches: G(0)=-0.0000, G(50)=-0.0000, G(250)=0.0000, G(1000)=-0.0000
- pool patch minus SVD-random twin, G(T-t): -0.0000 (n=3)
