| set | n | validity | readability (<=0.372) | pooled WER | WER-0 | sharp (>=0.7) | likeness range/speed/spw | in band |
|---|---|---|---|---|---|---|---|---|
| a | 40 | 0.85 | 0.436 | 70.4% | 0.17 | 0.80 | 0.136/0.746/0.594 | False |
| real_a | 40 | 1.00 | 0.158 | 17.1% | 0.60 | 1.01 | 0.391/2.292/0.394 | True |

Real band p10..p90: range 0.308..0.545, speed 1.835..3.399, spw 0.296..0.587

Checks: {'a_read': False, 'b_read': False, 'd_read': False, 'b_valid': False, 'sharp': True, 'likeness': False}

G4: **FAIL**; stop rule (a > 0.6) fires: False
