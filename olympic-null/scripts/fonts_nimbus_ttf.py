"""Convert URW Nimbus Sans (metric clone of Helvetica, package fonts-urw-base35) from CFF/OTF
to TrueType in ~/.fonts, so matplotlib embeds it in PDFs as clean Type 42 fonts."""
import os
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

SRC = Path("/usr/share/fonts/opentype/urw-base35")
DST = Path(os.path.expanduser("~/.fonts"))
DST.mkdir(exist_ok=True)
for style in ["Regular", "Bold", "Italic", "BoldItalic"]:
    src = SRC / f"NimbusSans-{style}.otf"
    if not src.exists():
        continue
    f = TTFont(src)
    gs, order, glyf = f.getGlyphSet(), f.getGlyphOrder(), {}
    for g in order:
        p = TTGlyphPen(gs)
        gs[g].draw(Cu2QuPen(p, 1.0, reverse_direction=True))
        glyf[g] = p.glyph()
    del f["CFF "]
    f["loca"] = newTable("loca")
    t = f["glyf"] = newTable("glyf")
    t.glyphOrder, t.glyphs = order, glyf
    m = f["maxp"]
    m.tableVersion = 0x00010000
    for k in ["maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
              "maxSizeOfInstructions", "maxComponentElements", "maxPoints", "maxContours",
              "maxCompositePoints", "maxCompositeContours", "maxComponentDepth"]:
        setattr(m, k, 0)
    m.maxZones = 1
    f["head"].indexToLocFormat, f["head"].glyphDataFormat = 0, 0
    f["post"].formatType, f["post"].extraNames, f["post"].mapping = 2.0, [], {}
    f.sfntVersion = "\x00\x01\x00\x00"
    f.save(DST / f"NimbusSans-{style}.ttf")
    print("wrote", DST / f"NimbusSans-{style}.ttf")
