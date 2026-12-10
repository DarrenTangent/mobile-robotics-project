# Colour reader on labelled star boxes

Params: `{'trim': 0.15, 's_min': 60, 'v_min': 60, 'red_hi': 9, 'yellow_lo': 22, 'yellow_hi': 59, 'green_hi': 98, 'blue_hi': 135, 'red_lo': 155, 'min_box_h': 28, 'min_ink_px': 40, 'min_ink_frac': 0.02, 'min_share': 0.5, 'share_of_coloured': False, 'min_colour_frac': 0.0, 's_min_colour': None}`

## train (305 boxes)

{'readable': 298, 'correct': 277, 'wrong': 0, 'unknown': 21, 'guess_on_unreadable': 0}

| truth \ read | RED | YELLOW | GREEN | BLUE | UNKNOWN |
| --- | --- | --- | --- | --- | --- |
| RED | 6 | 0 | 0 | 0 | 0 |
| YELLOW | 0 | 124 | 0 | 0 | 20 |
| GREEN | 0 | 0 | 49 | 0 | 0 |
| BLUE | 0 | 0 | 0 | 98 | 1 |
| UNREADABLE | 0 | 0 | 0 | 0 | 7 |

## val (40 boxes)

{'readable': 39, 'correct': 34, 'wrong': 0, 'unknown': 5, 'guess_on_unreadable': 0}

| truth \ read | RED | YELLOW | GREEN | BLUE | UNKNOWN |
| --- | --- | --- | --- | --- | --- |
| RED | 20 | 0 | 0 | 0 | 0 |
| YELLOW | 0 | 2 | 0 | 0 | 4 |
| BLUE | 0 | 0 | 0 | 12 | 1 |
| UNREADABLE | 0 | 0 | 0 | 0 | 1 |
