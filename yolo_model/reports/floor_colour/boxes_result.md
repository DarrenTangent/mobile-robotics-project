# Colour reader on labelled floor_square boxes

Params: `{'trim': 0.05, 's_min': 40, 'v_min': 60, 'red_hi': 11, 'yellow_lo': 26, 'yellow_hi': 59, 'green_hi': 98, 'blue_hi': 160, 'red_lo': 170, 'min_box_h': 10, 'min_ink_px': 30, 'min_ink_frac': 0.0, 'min_share': 0.7, 'share_of_coloured': True, 'min_colour_frac': 0.02, 's_min_colour': (110, 110, 40, 70)}`

## train (615 boxes)

{'readable': 594, 'correct': 499, 'wrong': 0, 'unknown': 95, 'guess_on_unreadable': 0}

| truth \ read | RED | YELLOW | GREEN | BLUE | UNKNOWN |
| --- | --- | --- | --- | --- | --- |
| RED | 86 | 0 | 0 | 0 | 20 |
| YELLOW | 0 | 137 | 0 | 0 | 43 |
| GREEN | 0 | 0 | 69 | 0 | 19 |
| BLUE | 0 | 0 | 0 | 207 | 13 |
| UNREADABLE | 0 | 0 | 0 | 0 | 21 |

## val (131 boxes)

{'readable': 129, 'correct': 103, 'wrong': 0, 'unknown': 26, 'guess_on_unreadable': 0}

| truth \ read | RED | YELLOW | GREEN | BLUE | UNKNOWN |
| --- | --- | --- | --- | --- | --- |
| RED | 23 | 0 | 0 | 0 | 2 |
| YELLOW | 0 | 55 | 0 | 0 | 11 |
| GREEN | 0 | 0 | 12 | 0 | 3 |
| BLUE | 0 | 0 | 0 | 13 | 10 |
| UNREADABLE | 0 | 0 | 0 | 0 | 2 |
