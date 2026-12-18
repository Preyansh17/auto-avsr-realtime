| set | n | validity | readability (<=0.372) | pooled WER | WER-0 | sharp (>=0.7) | likeness range/speed/spw | in band |
|---|---|---|---|---|---|---|---|---|
| a | 30 | 1.00 | 0.398 | 38.6% | 0.20 | 1.97 | 0.437/1.883/0.600 | False |
| real_a | 30 | 1.00 | 0.231 | 23.3% | 0.30 | 1.02 | 0.401/2.405/0.398 | True |

Real band p10..p90: range 0.308..0.545, speed 1.835..3.399, spw 0.296..0.587

Checks: {'a_read': False, 'b_read': False, 'd_read': False, 'b_valid': False, 'sharp': True, 'likeness': False}

G4: **FAIL**; stop rule (a > 0.6) fires: False
