"""Small UTF-8 SubRip fixture renderer for the independent screen-space layer."""
import re

import numpy as np


def time_ms(value):
    match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)[,.](\d{3})",value.strip())
    if not match:
        raise ValueError(f"Invalid subtitle time {value}")
    h,m,s,ms = map(int,match.groups())
    return ((h*60+m)*60+s)*1000+ms


class Subtitles:
    def __init__(self, path, font):
        from PIL import ImageFont
        if not font:
            raise ValueError("--srt requires --font")
        self.font = ImageFont.truetype(str(font),54)
        self.cues = []
        self.last, self.layer = (), None
        for block in re.split(r"\n[ \t]*\n",path.read_text(encoding="utf-8-sig").strip()):
            if not block.strip():
                continue
            lines = block.splitlines()
            if lines[0].strip().isdigit():
                lines.pop(0)
            start, end = map(time_ms,lines[0].split("-->"))
            if end <= start or len(lines)<2:
                raise ValueError(f"Invalid subtitle cue {block}")
            self.cues.append((start,end,"\n".join(lines[1:])))

    def at(self, ms):
        from PIL import Image,ImageDraw
        active = tuple(text for start,end,text in self.cues if start<=ms<end)
        if active != self.last:
            self.last, self.layer = active, None
            if active:
                image = Image.new("RGBA",(1920,1080))
                draw = ImageDraw.Draw(image)
                lines = "\n".join(active).splitlines()
                for i,line in enumerate(reversed(lines)):
                    draw.text((960,930-72*i),line,font=self.font,anchor="mm",fill=(248,248,248,255),
                              stroke_width=5,stroke_fill=(8,8,8,255))
                # Android's video overlay is composited using premultiplied alpha.
                self.layer = np.ascontiguousarray(image.convert("RGBa"))
        return self.layer
