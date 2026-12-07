"""Mixed-script labels for Canonical audit comparison panels."""

import re

from PIL import ImageFont


def label(draw, xy, text, size, color):
    x, y = xy
    for run in re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]+', text):
        font_path = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf' if run.isascii()
                     else '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
        font = ImageFont.truetype(font_path, size)
        draw.text((x, y), run, font=font, fill=color)
        x += draw.textlength(run, font=font)
