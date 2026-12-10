"""Read the colour of the exit star, one frame at a time, and vote over frames.

    star box from YOLO -> crop (trim edges) -> HSV -> keep saturated, bright "ink" pixels
        -> histogram of ink hue into RED / YELLOW / GREEN / BLUE -> winner or UNKNOWN
    per-frame readings -> StarVoter (time window, agreement, latch) -> one decided colour

Only numpy and OpenCV, so the ROS 2 perception node can import it unchanged.
The decided colour maps to first_responder_interfaces/ExitClue.color via CONTRACT_CODE.

OpenCV HSV: hue 0..179 (degrees / 2), saturation and value 0..255.
White card, grey floor and the black outline have low saturation or low value, so they are
not "ink". Red wraps around: it sits near 0 and near 179.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

COLOURS = ('RED', 'YELLOW', 'GREEN', 'BLUE')
UNKNOWN = 'UNKNOWN'
CONTRACT_CODE = {UNKNOWN: 0, 'RED': 1, 'BLUE': 2, 'GREEN': 3, 'YELLOW': 4}   # ExitClue constants


@dataclass
class ReaderParams:
    """Tuned on the labelled star boxes of the training clips (see eval_star_colour.py)."""
    trim: float = 0.15          # cut this fraction off each side of the box (background lives there)
    s_min: int = 60             # ink must be at least this saturated ...
    v_min: int = 60             # ... and at least this bright (drops the black outline and shadows)
    # Hue edges between colours (OpenCV units), set in the gaps of reports/star_colour/hue_by_colour.png.
    # Red ink measured at 174..179 and 0..6 (saturation ~200). Brown cardboard and skin sit at 11..15
    # with low saturation and once read as red, so red_hi .. yellow_lo is an "orange/brown" band
    # that counts for no colour, like magenta between blue_hi and red_lo.
    red_hi: int = 9             # red:    red_lo .. 179 and 0 .. red_hi
    yellow_lo: int = 22         # yellow: yellow_lo .. yellow_hi (measured ~28..48)
    yellow_hi: int = 59         # green:  yellow_hi .. green_hi  (measured ~70..92)
    green_hi: int = 98          # blue:   green_hi .. blue_hi    (measured ~100..118)
    blue_hi: int = 135
    red_lo: int = 155
    min_box_h: int = 28         # star boxes shorter than this (pixels) -> UNKNOWN (too small to read)
    min_ink_px: int = 40        # fewer ink pixels than this -> UNKNOWN (too far, too blurred)
    min_ink_frac: float = 0.02  # ink must cover this fraction of the trimmed crop
    min_share: float = 0.50     # winning colour must own this fraction of the ink pixels
    # Floor squares: the box is mostly wooden floor (hue 11..24, saturation ~100) and wall, so the
    # winner's share is taken over the four colours only, and that coloured area must be big enough.
    share_of_coloured: bool = False
    min_colour_frac: float = 0.0  # coloured pixels / crop pixels (used with share_of_coloured)
    s_min_colour: tuple = None    # optional extra saturation minimum per colour (RED, YELLOW, GREEN, BLUE)


# Settings per labelled class. Floor squares are read with the same method; their values are
# tuned separately in eval_star_colour.py (--cls floor_square).
PRESETS = {
    'star': ReaderParams(),
    # Measured on squash-court floor boxes: red sheet hue 3..8 (sat ~207), yellow 28..35 (~156),
    # green 84..90 (~182), blue 114..126 (~123); wood 11..24 (~100). Tuned in eval_star_colour.py.
    # Red and yellow must be clearly saturated because wood sits next to them in hue; pale green
    # and blue are kept because nothing else on the floor has their hue. Faded purple-blue reached
    # hue ~150, so red starts at 170 here.
    # Blue needs 70 because the office carpet is bluish grey. Values tuned on train clips.
    'floor_square': ReaderParams(trim=0.05, s_min=40, red_hi=11, yellow_lo=26, blue_hi=160, red_lo=170,
                                 min_box_h=10, min_ink_px=30, min_ink_frac=0.0, min_share=0.70,
                                 share_of_coloured=True, min_colour_frac=0.02,
                                 s_min_colour=(110, 110, 40, 70)),
}


@dataclass
class StarReading:
    colour: str                 # one of COLOURS or UNKNOWN
    confidence: float           # winner's share of the ink pixels (0 when there is no ink)
    ink_px: int
    ink_frac: float
    shares: dict = field(default_factory=dict)
    reason: str = ''            # why UNKNOWN, empty otherwise
    hue_median: float = None


def trimmed_crop(bgr, box, trim):
    """box = x1, y1, x2, y2 in pixels. Returns the inner part of the box (may be empty)."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * trim, (y2 - y1) * trim
    h, w = bgr.shape[:2]
    xa, ya = int(max(0, x1 + dx)), int(max(0, y1 + dy))
    xb, yb = int(min(w, x2 - dx)), int(min(h, y2 - dy))
    return bgr[ya:yb, xa:xb]


def colour_of_hue(hue, p):
    """Vectorised: hue array -> index into COLOURS, or -1 for orange/brown and magenta (no colour)."""
    out = np.full(hue.shape, -1, np.int8)
    out[(hue < p.red_hi) | (hue >= p.red_lo)] = 0
    out[(hue >= p.yellow_lo) & (hue < p.yellow_hi)] = 1
    out[(hue >= p.yellow_hi) & (hue < p.green_hi)] = 2
    out[(hue >= p.green_hi) & (hue < p.blue_hi)] = 3
    return out


def read_star_colour(crop, p=ReaderParams()):
    """crop: BGR image of the (already trimmed) star. Returns a StarReading."""
    if crop is None or crop.size == 0:
        return StarReading(UNKNOWN, 0.0, 0, 0.0, reason='empty crop')
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ink = (hsv[..., 1] >= p.s_min) & (hsv[..., 2] >= p.v_min)
    n_ink = int(ink.sum())
    frac = n_ink / ink.size
    if n_ink < p.min_ink_px or frac < p.min_ink_frac:
        return StarReading(UNKNOWN, 0.0, n_ink, round(frac, 3), reason='too little ink')
    hue = hsv[..., 0][ink]
    idx = colour_of_hue(hue, p)
    if p.s_min_colour is not None:
        need = np.asarray(p.s_min_colour)[np.maximum(idx, 0)]
        idx[(idx >= 0) & (hsv[..., 1][ink] < need)] = -1
    counts = np.bincount(idx[idx >= 0], minlength=len(COLOURS))
    shares = {c: round(float(n) / n_ink, 3) for c, n in zip(COLOURS, counts)}
    best = int(np.argmax(counts))
    denom = counts.sum() if p.share_of_coloured else n_ink
    if p.share_of_coloured and (counts.sum() < p.min_ink_px or counts.sum() / ink.size < p.min_colour_frac):
        return StarReading(UNKNOWN, 0.0, n_ink, round(frac, 3), shares, reason='too little colour')
    share = counts[best] / denom
    # Circular median would be overkill: only used for plots, red is shifted so it stays contiguous.
    hue_median = float(np.median(np.where(hue >= p.red_lo, hue.astype(int) - 180, hue)))
    if share < p.min_share:
        return StarReading(UNKNOWN, round(float(share), 3), n_ink, round(frac, 3), shares,
                           reason='mixed colours', hue_median=hue_median)
    return StarReading(COLOURS[best], round(float(share), 3), n_ink, round(frac, 3), shares,
                       hue_median=hue_median)


def read_star_in_frame(bgr, box, p=ReaderParams()):
    """box = x1, y1, x2, y2 in pixels of the full image (as YOLO returns it)."""
    if box[3] - box[1] < p.min_box_h:
        return StarReading(UNKNOWN, 0.0, 0, 0.0, reason='box too small')
    return read_star_colour(trimmed_crop(bgr, box, p.trim), p)


class StarVoter:
    """Turns noisy per-frame readings into one colour, decided once.

    Navigation lifts the exit keep-out on the FIRST ExitClue it receives, so a wrong publish
    cannot be taken back. The voter therefore waits for agreement and then never changes.
      - keeps readings from the last `window_s` seconds (UNKNOWN readings are ignored)
      - decides when one colour has >= min_votes readings AND >= min_agree of the votes
      - if a second colour also has >= min_votes readings, it is a conflict: no decision
    """

    def __init__(self, window_s=3.0, min_votes=5, min_agree=0.8):
        self.window_s, self.min_votes, self.min_agree = window_s, min_votes, min_agree
        self.votes = deque()            # (time_s, colour)
        self.decided = None             # colour string once decided
        self.decided_at = None
        self.conflicts = 0

    def add(self, colour, t):
        """Add one reading at time t (seconds). Returns the colour the moment it is decided,
        None otherwise (including every call after the decision)."""
        if self.decided or colour not in COLOURS:
            return None
        self.votes.append((t, colour))
        while self.votes and t - self.votes[0][0] > self.window_s:
            self.votes.popleft()
        tally = {}
        for _, c in self.votes:
            tally[c] = tally.get(c, 0) + 1
        ranked = sorted(tally.items(), key=lambda kv: -kv[1])
        best, n = ranked[0]
        if len(ranked) > 1 and ranked[1][1] >= self.min_votes:
            self.conflicts += 1
            return None
        if n >= self.min_votes and n / len(self.votes) >= self.min_agree:
            self.decided, self.decided_at = best, t
            return best
        return None

    def tally(self):
        out = {}
        for _, c in self.votes:
            out[c] = out.get(c, 0) + 1
        return out
