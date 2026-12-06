"""Correct Indic text rendering (HarfBuzz shaping + FreeType rasterising).

Pillow on Windows lacks libraqm, so it cannot form Kannada/Malayalam conjuncts;
this module renders them properly for synthetic OCR training data.
"""
import numpy as np
import freetype
import uharfbuzz as hb

from common import FONT_PATH


class Renderer:
    def __init__(self, font_path=FONT_PATH, index=0):
        with open(font_path, "rb") as f:
            data = f.read()
        self._data = data  # keep buffer alive: hb.Blob does not own it
        self._blob = hb.Blob(data)
        self.hb_face = hb.Face(self._blob, index)
        self.hb_font = hb.Font(self.hb_face)
        self.ft = freetype.Face(font_path, index)

    def render(self, text, size=32):
        """Returns uint8 ink map (0..255, 255 = ink), tightly cropped to text bounds."""
        self.ft.set_pixel_sizes(0, size)
        self.hb_font.scale = (size * 64, size * 64)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {"kern": True, "liga": True})
        infos, poss = buf.glyph_infos, buf.glyph_positions
        width = sum(p.x_advance for p in poss) // 64 + size * 2
        height = size * 3
        base = size * 2
        canvas = np.zeros((height, width), np.uint8)
        pen = size // 2
        for info, pos in zip(infos, poss):
            self.ft.load_glyph(info.codepoint, freetype.FT_LOAD_DEFAULT)
            self.ft.glyph.render(freetype.FT_RENDER_MODE_NORMAL)
            bm = self.ft.glyph.bitmap
            if bm.rows and bm.width:
                g = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width]
                x = pen + pos.x_offset // 64 + self.ft.glyph.bitmap_left
                y = base - pos.y_offset // 64 - self.ft.glyph.bitmap_top
                x0, y0 = max(x, 0), max(y, 0)
                x1, y1 = min(x + bm.width, width), min(y + bm.rows, height)
                if x1 > x0 and y1 > y0:
                    region = canvas[y0:y1, x0:x1]
                    np.maximum(region, g[y0 - y:y1 - y, x0 - x:x1 - x], out=region)
            pen += pos.x_advance // 64
        ys, xs = np.nonzero(canvas > 20)
        if len(xs) == 0:
            return np.zeros((size, size), np.uint8)
        return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


if __name__ == "__main__":
    import cv2
    from common import kannada_to_lipi
    r = Renderer()
    t = "ಎನ್ನ ಪುದರ್ ಕೃಷ್ಣ್, ಈರೆನ ಪುದರ್ ಏನ್?"
    a, b = r.render(t, 40), r.render(kannada_to_lipi(t), 40)
    w = max(a.shape[1], b.shape[1])
    img = np.full((a.shape[0] + b.shape[0] + 30, w + 20), 255, np.uint8)
    img[10:10 + a.shape[0], 10:10 + a.shape[1]] -= a
    img[20 + a.shape[0]:20 + a.shape[0] + b.shape[0], 10:10 + b.shape[1]] -= b
    cv2.imwrite("render_test.png", img)
    print("wrote render_test.png")
