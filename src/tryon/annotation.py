HINTS = {
    "neck": "where the neckline meets the shoulder seam",
    "neck_front": "lowest point of the FRONT neckline, at the center",
    "shoulder": "outer end of the shoulder seam",
    "sleeve_out": "upper/outer corner of the sleeve opening",
    "sleeve_in": "lower/inner corner of the sleeve opening",
    "armpit": "where the sleeve meets the side seam",
    "hem": "bottom corner of the shirt",
}

LONG_HINTS = {
    "sleeve_out": "outer corner of the cuff",
    "sleeve_in": "inner corner of the cuff",
}


def hint(name, sleeve):
    if name in HINTS:
        return f"{name}: {HINTS[name]}"
    part, side = name.rsplit("_", 1)
    text = (LONG_HINTS.get(part) if sleeve == "long" else None) or HINTS[part]
    where = "image LEFT" if side == "r" else "image RIGHT"
    return f"{name}  ({where}): {text}"
