"""Letter-size technical notes, with embedded vector figures and checked page bounds."""
from pathlib import Path
from functools import lru_cache

from matplotlib import font_manager
import pymupdf as pdf


def color(value):
    return tuple(bytes.fromhex(value)[i]/255 for i in range(3))


INK, GREEN, GRAY, PALE, RULE, RUST = map(color, ["142f46","00786f","405866","edf5f4","ccdddf","ae392b"])
LEFT, RIGHT, WIDTH = 45, 567, 522


@lru_cache
def font(bold):
    return pdf.Font(fontfile=font_manager.findfont(
        font_manager.FontProperties(family="Lato", weight="bold" if bold else "normal"),
        fallback_to_default=False))


class Book:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.document = pdf.open()
        self.index = []
        self.used = []

    def text(self, x, y, text, size=11, bold=False, fill=INK, align="left"):
        text = str(text)
        face = font(bold)
        missing = set(c for c in text if not face.has_glyph(ord(c)))
        if missing:
            raise ValueError(f"Missing glyphs {missing!r}")
        w = face.text_length(text, fontsize=size)
        x -= w*dict(left=0, center=.5, right=1)[align]
        assert x >= LEFT-.1 and x+w <= RIGHT+.1, (text, w)
        writer = pdf.TextWriter(self.p.rect)
        writer.append((x,y), text, font=face, fontsize=size)
        writer.write_text(self.p, color=fill)

    def rule(self, y, col=RULE, width=.7):
        self.p.draw_line((LEFT,y), (RIGHT,y), color=col, width=width)

    def page(self, section, title, subtitle):
        if self.index:
            self.used.append(round(self.y))
        self.p = self.document.new_page(width=612, height=792)
        i = len(self.document)
        self.index.append([1, title, i])
        self.text(LEFT, 34, "HCP1C     /     ELASTIC POLYCRYSTALS", 9.2, True, GREEN)
        self.text(RIGHT, 34, section.upper(), 9.2, True, GRAY, "right")
        self.rule(45, GREEN, 1.6)
        self.text(LEFT, 80, title, 24, True)
        self.text(LEFT, 102, subtitle, 11, False, GRAY)
        self.rule(751)
        self.text(LEFT, 770, "HOMOGENIZATION     /     NAUTILUS      •      AFFINE EXTERIOR", 8.7, True, GRAY)
        self.text(RIGHT, 770, f"DEC 2026      /      {i:02}", 8.7, True, GRAY, "right")
        self.y = 120

    def heading(self, text):
        self.text(LEFT, self.y+14, text, 13.4, True, GREEN)
        self.y += 23

    def para(self, text, size=11, gap=9, bold=False, fill=INK):
        line = ""
        for word in text.split():
            candidate = (line+" "+word).strip()
            if font(bold).text_length(candidate, fontsize=size) > WIDTH-1:
                self.text(LEFT, self.y+size, line, size, bold, fill)
                self.y += size*1.36
                line = word
            else:
                line = candidate
        self.text(LEFT, self.y+size, line, size, bold, fill)
        self.y += size*1.36+gap

    def note(self, text):
        self.para(text, size=9.8, fill=GRAY)

    def figure(self, file, scale=1., gap=10):
        with pdf.open(self.folder/"figures"/(file+".pdf")) as fig:
            w = WIDTH*scale
            x = LEFT+(WIDTH-w)/2
            h = w*fig[0].rect.height/fig[0].rect.width
            self.p.show_pdf_page(pdf.Rect(x,self.y,x+w,self.y+h),fig,0)
        self.y += h+gap

    def table(self, labels, rows, widths, size=10., height=19., gap=10):
        assert len(labels) == len(widths)
        for i,row in enumerate([labels,*rows]):
            if i == 0 or i%2 == 0:
                box = pdf.Rect(LEFT,self.y,RIGHT,self.y+height)
                self.p.draw_rect(box, color=None, fill=INK if i == 0 else PALE)
            x = LEFT
            assert len(row) == len(labels)
            for j, (width, value) in enumerate(zip(widths,row)):
                w = WIDTH*width/sum(widths)
                assert font(i == 0).text_length(str(value),fontsize=size) < w-6, (value,w,i)
                self.text(x+w-5 if j else x+5, self.y+height/2+.34*size, value, size, i==0,
                          (1,1,1) if i == 0 else INK, "right" if j else "left")
                x += w
            self.y += height
        self.rule(self.y)
        self.y += gap

    def finish(self):
        doc = self.document
        self.used.append(round(self.y))
        print("End of content by page (limit 746 pt)", self.used)
        assert max(self.used) <= 746
        doc.set_toc(self.index)
        doc.set_metadata(dict(title="HCP1C | Elastic grains under affine boundary conditions",
                              author="Homogenization study",subject="Titanium and ORTHO-8-v1"))
        doc.subset_fonts()
        doc.save(self.folder/"HCP1C-Report.pdf", garbage=4, deflate=True, no_new_id=True)
        doc.close()
