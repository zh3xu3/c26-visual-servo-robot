"""Pick the one block to chase: nearest first, then anti-jump tracking."""
import math

COLORS = ('red', 'blue')


def _centre(box):
    x, y, w, h = box
    return x + w / 2., y + h


def _validate(detections, color, max_jump_px):
    if color not in COLORS:
        raise ValueError('color must be red or blue')
    if type(max_jump_px) not in (int, float) or not math.isfinite(max_jump_px) or max_jump_px <= 0:
        raise ValueError('max_jump_px must be a positive finite radius')
    if not isinstance(detections, list):
        raise ValueError('detection list required')
    rows = []
    for item in detections:
        if not isinstance(item, dict) or item.get('color') not in COLORS:
            raise ValueError('each candidate needs an explicit red/blue colour')
        box = item.get('box_xywh')
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
            raise ValueError('each candidate needs a finite box_xywh')
        if item['color'] != color:
            continue
        rows.append(item)
    return rows


AMBIGUITY_PX = 8.0


def select_target(detections, color, previous, max_jump_px, reacquire=False,
                  ambiguity_px=AMBIGUITY_PX):
    """Return the accepted candidate to chase, or ``None`` when undecided.

    With no history the nearest block (largest bottom edge) wins, because the
    bottom edge grows monotonically as the block approaches on flat ground.
    When two same-colour blocks are tied within ``ambiguity_px`` (either at
    initial acquisition by bottom edge, or during tracking by distance to the
    previous box), return ``None`` rather than guessing between identical cubes.
    While tracking, only candidates within ``max_jump_px`` of the previous
    centre are eligible; a distant distractor is never substituted silently.
    """
    rows = _validate(detections, color, max_jump_px)
    if not rows:
        return None
    if previous is None:
        ranked = sorted(rows, key=lambda r: r['box_xywh'][1] + r['box_xywh'][3], reverse=True)
        if len(ranked) >= 2:
            b0 = ranked[0]['box_xywh'][1] + ranked[0]['box_xywh'][3]
            b1 = ranked[1]['box_xywh'][1] + ranked[1]['box_xywh'][3]
            if (b0 - b1) <= ambiguity_px:
                return None
        return ranked[0]
    previous_cx, previous_bottom = _centre(previous['box_xywh'])
    within = []
    for row in rows:
        cx, bottom = _centre(row['box_xywh'])
        distance = math.hypot(cx - previous_cx, bottom - previous_bottom)
        if distance <= max_jump_px:
            within.append((distance, row))
    if within:
        within.sort(key=lambda pair: pair[0])
        if len(within) >= 2 and (within[1][0] - within[0][0]) <= ambiguity_px:
            return None
        return within[0][1]
    if reacquire:
        ranked = sorted(rows, key=lambda r: r['box_xywh'][1] + r['box_xywh'][3], reverse=True)
        if len(ranked) >= 2:
            b0 = ranked[0]['box_xywh'][1] + ranked[0]['box_xywh'][3]
            b1 = ranked[1]['box_xywh'][1] + ranked[1]['box_xywh'][3]
            if (b0 - b1) <= ambiguity_px:
                return None
        return ranked[0]
    return None
