# TA-WSP results

## Experiment A - final audit_nll (lower is better); improvement = AdamW - condition

| condition | n | mean NLL | sd | ppl | improvement vs AdamW [95% CI] | rel. ppl gain | p (sign-flip) | accepted | method s | editor $ |
|---|---|---|---|---|---|---|---|---|---|---|
| adamw | 5 | 5.5148 | 0.0028 | 248.34 | - | - | - | 0/0 | 281 | 0.00 |
| immediate_wsp | 5 | 5.5146 | 0.0026 | 248.28 | 0.0002 [-0.0006, 0.0010] | 0.02% | 0.625 | 7/15 | 293 | 0.00 |
| tawsp | 5 | 5.5146 | 0.0022 | 248.28 | 0.0002 [-0.0005, 0.0010] | 0.02% | 0.500 | 13/15 | 355 | 0.00 |
| random_lookahead | 5 | 5.5149 | 0.0028 | 248.37 | -0.0001 [-0.0005, 0.0002] | -0.01% | 0.500 | 7/15 | 354 | 0.00 |
| gradient_lookahead | 5 | 5.5149 | 0.0027 | 248.37 | -0.0001 [-0.0004, 0.0002] | -0.01% | 1.000 | 1/15 | 356 | 0.00 |
| jump_lookahead | 5 | 5.5113 | 0.0026 | 247.48 | 0.0035 [0.0023, 0.0046] | 0.35% | 0.062 | 15/15 | 355 | 0.00 |
| jump_immediate | 5 | 5.5137 | 0.0031 | 248.08 | 0.0011 [0.0002, 0.0019] | 0.10% | 0.062 | 8/15 | 289 | 0.00 |
| adamw_matched_tawsp_seconds | 5 | 5.5091 | 0.0125 | 246.93 | 0.0057 [-0.0085, 0.0199] | 0.56% | 0.312 | 0/0 | 355 | 0.00 |

TA-WSP vs controls (positive = TA-WSP better):

- tawsp_vs_immediate_wsp: mean 0.0000 [-0.0008, 0.0008], n=5, p_signflip=1.000
- tawsp_vs_random_lookahead: mean 0.0004 [-0.0004, 0.0011], n=5, p_signflip=0.250
- tawsp_vs_gradient_lookahead: mean 0.0003 [-0.0003, 0.0010], n=5, p_signflip=0.250
- tawsp_vs_jump_lookahead: mean -0.0032 [-0.0044, -0.0021], n=5, p_signflip=0.062
- immediate_wsp_vs_jump_immediate: mean -0.0008 [-0.0017, 0.0001], n=5, p_signflip=0.062
- jump_lookahead_vs_jump_immediate: mean 0.0024 [0.0015, 0.0034], n=5, p_signflip=0.062

## Experiment B (gradient pool, seeds [1, 2, 3, 4, 5])
- H2 (immediate winner - lookahead winner, final audit NLL): mean 0.0000 [0.0000, 0.0000]; selectors agree in 100% of seeds
- G(u) of pool patches: G(0)=-0.3733, G(50)=-0.0137, G(250)=-0.0043, G(1000)=-0.0038
- pool patch minus SVD-random twin, G(T-t): -0.0038 (n=15)

## Experiment B (jump pool, seeds [1, 2, 3, 4, 5])
- H2 (immediate winner - lookahead winner, final audit NLL): mean 0.0001 [-0.0001, 0.0003]; selectors agree in 0% of seeds
- G(u) of pool patches: G(0)=-0.0004, G(50)=0.0030, G(250)=0.0020, G(1000)=0.0003
- pool patch minus SVD-random twin, G(T-t): 0.0005 (n=15)

## Experiment B (llm pool, seeds [1, 2, 3, 4, 5])
- H2 (immediate winner - lookahead winner, final audit NLL): mean -0.0001 [-0.0004, 0.0002]; selectors agree in 80% of seeds
- G(u) of pool patches: G(0)=-0.0011, G(50)=-0.0000, G(250)=-0.0001, G(1000)=-0.0001
- pool patch minus SVD-random twin, G(T-t): -0.0000 (n=15)

## Experiment B (random pool, seeds [1, 2, 3, 4, 5])
- H2 (immediate winner - lookahead winner, final audit NLL): mean -0.0001 [-0.0006, 0.0003]; selectors agree in 40% of seeds
- G(u) of pool patches: G(0)=-0.0011, G(50)=-0.0002, G(250)=-0.0000, G(1000)=0.0000
- pool patch minus SVD-random twin, G(T-t): -0.0001 (n=15)

## Pilot: learning rate

| lr | mean final sel NLL | sd |
|---|---|---|
| 0.0001 | 6.6340 | 0.0048 |
| 0.0002 | 6.2469 | 0.0038 |
| 0.0004 | 5.9438 | 0.0061 |
| 0.0008 | 5.6977 | 0.0062 |

Chosen lr: 0.0008

## Pilot: edit-size cap rho

| rho | mean dNLL(u=0) | mean dNLL(u=50) | mean dNLL(u=250) | mean abs dNLL(u=0) | measurable | non-harmful |
|---|---|---|---|---|---|---|
| 0.01 | -0.00022 | +0.00001 | -0.00001 | 0.00022 | False | True |
| 0.03 | -0.00051 | +0.00001 | -0.00001 | 0.00053 | False | True |
| 0.1 | +0.00010 | -0.00001 | +0.00000 | 0.00133 | False | False |
| 0.3 | +0.01900 | +0.00029 | +0.00039 | 0.01956 | True | False |

SD of no-op selection NLL across seeds: {'0': 0.008823819024574239, '50': 0.003749669619851556, '250': 0.010068531701231708}; chosen rho: None
