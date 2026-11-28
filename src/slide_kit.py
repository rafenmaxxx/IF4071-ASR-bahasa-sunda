"""Shapes in the style of the group's slide template, written directly as PPTX XML.

The base file report/assets/slide_template.pptx holds the template's masters,
layouts, decorations and theme without any slides. Positions are in points on a
960 x 540 slide.
"""

import zipfile
from xml.sax.saxutils import escape

from lxml import etree


PURPLE, MAGENTA, DARK, GRAY = "4A38B4", "C4229A", "23204F", "6E6A9A"
WHITE, BORDER, PINK, PALE_PINK, LAVENDER = "FFFFFF", "E2DEF4", "F8E4F3", "F9E9F5", "EDEBF8"
CYAN, YELLOW, DASH, GREEN, RED = "2BB8DC", "FDCB5C", "CFC8F2", "1FA383", "D6384A"
MARKERS = [PURPLE, MAGENTA, CYAN, "E0902A", GREEN, GRAY]
LAYOUTS = {"cover": 2, "section": 3, "content": 4}

NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
SLIDE_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.slide+xml"


def emu(points):
    return int(round(points * 12700))


def run(text, size=14, color=DARK, bold=False, font="Poppins"):
    return {"text": str(text).replace("*", ""), "size": size, "color": color, "bold": bold, "font": font}


def _run_xml(item):
    size = int(round(item["size"] * 100))
    face = item["font"]
    return (
        f'<a:r><a:rPr lang="id-ID" sz="{size}" b="{int(item["bold"])}" dirty="0">'
        f'<a:solidFill><a:srgbClr val="{item["color"]}"/></a:solidFill>'
        f'<a:latin typeface="{face}"/><a:ea typeface="{face}"/><a:cs typeface="{face}"/></a:rPr>'
        f'<a:t>{escape(item["text"])}</a:t></a:r>'
    )


def _paragraph_xml(runs, align, spacing):
    size = max(item["size"] for item in runs)
    line = f'<a:lnSpc><a:spcPts val="{int(round(size * spacing * 100))}"/></a:lnSpc>'
    return f'<a:p><a:pPr algn="{align}" indent="0" marL="0">{line}<a:buNone/></a:pPr>{"".join(map(_run_xml, runs))}</a:p>'


class Slide:
    def __init__(self, layout):
        self.layout = LAYOUTS[layout]
        self.shapes = []
        self.next_id = 2

    def _id(self):
        self.next_id += 1
        return self.next_id

    def shape(self, name, x, y, w, h, paragraphs=None, fill=None, line=None, shadow=False, radius=None,
              geometry="rect", align="l", anchor="ctr", inset=0, spacing=1.25, line_width=1.0):
        """paragraphs is a list; each item is a run or a list of runs."""
        if radius is not None:
            geometry = "roundRect"
            adjust = min(50000, int(radius / min(w, h) * 100000))
            guides = f'<a:gd name="adj" fmla="val {adjust}"/>'
        else:
            guides = ""
        paint = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        border = (
            f'<a:ln w="{emu(line_width)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
            if line else "<a:ln><a:noFill/></a:ln>"
        )
        effect = (
            '<a:effectLst><a:outerShdw blurRad="114300" dist="25400" dir="5400000" algn="bl" rotWithShape="0">'
            '<a:srgbClr val="3A2C94"><a:alpha val="14000"/></a:srgbClr></a:outerShdw></a:effectLst>'
            if shadow else ""
        )
        body = ""
        if paragraphs:
            items = [p if isinstance(p, list) else [p] for p in paragraphs]
            margin = emu(inset)
            body = (
                f'<p:txBody><a:bodyPr wrap="square" lIns="{margin}" tIns="0" rIns="{margin}" bIns="0" rtlCol="0" anchor="{anchor}"><a:noAutofit/></a:bodyPr>'
                f'<a:lstStyle/>{"".join(_paragraph_xml(p, align, spacing) for p in items)}</p:txBody>'
            )
        number = self._id()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="{name} {number}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geometry}"><a:avLst>{guides}</a:avLst></a:prstGeom>{paint}{border}{effect}</p:spPr>{body}</p:sp>'
        )

    def text(self, x, y, w, h, content, size=14, color=DARK, bold=False, align="l", anchor="ctr", font="Poppins", spacing=1.25):
        self.shape("Text", x, y, w, h, [run(content, size, color, bold, font)], align=align, anchor=anchor, spacing=spacing)

    def card(self, x, y, w, h, radius=9, line=BORDER, line_width=1.0):
        self.shape("Card", x, y, w, h, fill=WHITE, line=line, shadow=True, radius=radius, line_width=line_width)

    def rect(self, x, y, w, h, fill, radius=None):
        self.shape("Block", x, y, w, h, fill=fill, radius=radius)

    def line(self, x1, y1, x2, y2, color=MAGENTA, width=2.5, arrow=False, dashed=False):
        flips = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
        extras = ('<a:prstDash val="dash"/>' if dashed else "") + ('<a:tailEnd type="triangle"/>' if arrow else "")
        number = self._id()
        self.shapes.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{number}" name="Line {number}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>'
            f'<a:xfrm{flips}><a:off x="{emu(min(x1, x2))}" y="{emu(min(y1, y2))}"/><a:ext cx="{emu(abs(x2 - x1))}" cy="{emu(abs(y2 - y1))}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{emu(width)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{extras}</a:ln></p:spPr></p:cxnSp>'
        )

    def title(self, main, accent=""):
        """Two-colour slide title with the magenta marker, using the layout's title placeholder."""
        self.shape("Title marker", 64.8, 26.6, 10.1, 36, fill=MAGENTA, radius=5)
        runs = [run(main, 30, PURPLE, True)] + ([run(" " + accent, 30, MAGENTA, True)] if accent else [])
        number = self._id()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="Title {number}"/><p:cNvSpPr/><p:nvPr><p:ph type="title" idx="100"/></p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(86.4)}" y="{emu(19.4)}"/><a:ext cx="{emu(798)}" cy="{emu(50.4)}"/></a:xfrm></p:spPr>'
            '<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
            f'{_paragraph_xml(runs, "l", 1.2)}</p:txBody></p:sp>'
        )

    def subtitle(self, content):
        self.text(64.8, 77.8, 830, 36, content, 16, DARK, True)

    def number(self):
        number = self._id()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="Slide Number {number}"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            '<p:nvPr><p:ph type="sldNum" sz="quarter" idx="4294967295"/></p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(864)}" y="{emu(505.4)}"/><a:ext cx="{emu(64.8)}" cy="{emu(21.6)}"/></a:xfrm></p:spPr>'
            '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr algn="r"/><a:fld id="{F7021451-1387-4CA6-816F-3879F97B5CBC}" type="slidenum">'
            f'<a:rPr lang="id-ID" sz="1000"><a:solidFill><a:srgbClr val="{GRAY}"/></a:solidFill><a:latin typeface="Poppins"/></a:rPr><a:t>1</a:t></a:fld></a:p></p:txBody></p:sp>'
        )

    # -- composite elements ----------------------------------------------------
    def callout(self, x, y, w, h, content, size=16):
        self.shape("Callout", x, y, w, h, [run(content, size, WHITE)], fill=PURPLE, radius=9, align="ctr", inset=14)

    def note(self, x, y, w, h, content, color=MAGENTA, size=12):
        fill = PALE_PINK if color == MAGENTA else LAVENDER
        self.shape("Note", x, y, w, h, [run(content, size, color, True)], fill=fill, radius=9, align="ctr", inset=10)

    def badge(self, x, y, size, label, fill=PURPLE, color=WHITE, text_size=18):
        self.shape("Badge", x, y, size, size, [run(label, text_size, color, True)], fill=fill, radius=size / 2, align="ctr")

    def table(self, headers, rows, widths, y, row_height=44, size=12, x=64.8, gap=6, markers=True, highlight=(),
              marker_colors=None, bold_first=True):
        """Header bar followed by one rounded card per row, as in the template."""
        total = sum(widths) + 36
        self.shape("Table header", x, y, total, 33, fill=PURPLE, radius=6)
        offset = x + 18
        for header, width in zip(headers, widths):
            self.text(offset, y, width - 8, 33, header, 12, WHITE, True)
            offset += width
        top = y + 33 + gap
        for index, row in enumerate(rows):
            marked = index in highlight
            self.card(x, top, total, row_height, radius=8, line=MAGENTA if marked else BORDER, line_width=2 if marked else 1)
            offset = x + 18
            for column, (value, width) in enumerate(zip(row, widths)):
                left, space = offset, width - 8
                if column == 0 and markers:
                    palette = marker_colors or MARKERS
                    self.rect(left, top + row_height / 2 - 6, 12, 12, palette[index % len(palette)])
                    left, space = left + 20, space - 20
                self.text(left, top, space, row_height, value, size, DARK, bold_first and column == 0, spacing=1.18)
                offset += width
            top += row_height + gap
        return top

    def numbered_cards(self, items, y=96, height=88, gap=10, title_size=15, text_size=12):
        for index, (heading, detail) in enumerate(items):
            top = y + index * (height + gap)
            self.card(64.8, top, 830, height)
            self.badge(82, top + height / 2 - 20, 40, index + 1, text_size=16)
            self.text(142, top + 8, 735, 24, heading, title_size, PURPLE, True)
            self.text(142, top + 34, 735, height - 40, detail, text_size, DARK, anchor="t", spacing=1.3)

    def stat(self, x, y, w, h, value, label, caption="", color=PURPLE):
        self.card(x, y, w, h)
        self.text(x + 8, y + 18, w - 16, 70, value, 40, color, True, "ctr")
        self.text(x + 12, y + 94, w - 24, 26, label, 15, DARK, True, "ctr")
        if caption:
            self.text(x + 14, y + 124, w - 28, h - 132, caption, 12, GRAY, align="ctr", anchor="t")

    def strip(self, x, y, w, value, label, color=MAGENTA):
        self.card(x, y, w, 50)
        self.text(x + 14, y, w * 0.55, 50, value, 20, color, True)
        self.text(x + w * 0.5, y, w * 0.5 - 14, 50, label, 11, GRAY, True, "r")

    def column_chart(self, x, y, w, h, categories, series, formatter, label_size=10, maximum=None):
        """series is a list of (name, colour, values) drawn as grouped columns inside a card."""
        self.card(x, y, w, h, radius=9)
        left, right, top, bottom = x + 22, x + w - 22, y + 48, y + h - 34
        offset = left
        for name, color, _ in series:
            self.rect(offset, y + 18, 10, 10, color)
            self.text(offset + 15, y + 12, 100, 22, name, 11, GRAY, True)
            offset += 110
        highest = maximum or max(value for _, _, values in series for value in values)
        slot = (right - left) / len(categories)
        width = slot * 0.78 / len(series)
        for i, category in enumerate(categories):
            start = left + i * slot + slot * 0.11
            for j, (_, color, values) in enumerate(series):
                height = (bottom - top - 18) * values[i] / highest
                self.rect(start + j * width + 1, bottom - height, width - 2, height, color)
                self.text(start + j * width - 12, bottom - height - 18, width + 24, 16, formatter(values[i]), label_size, DARK, True, "ctr")
            self.text(left + i * slot, bottom + 6, slot, 20, category, 11, GRAY, align="ctr")
        self.line(left, bottom, right, bottom, DASH, 1)

    def bar_chart(self, x, y, w, h, caption, labels, values, formatter, colors=None, label_width=110):
        """Horizontal bars inside a card."""
        self.card(x, y, w, h, radius=9)
        self.text(x + 10, y + 10, w - 20, 22, caption, 12, GRAY, True, "ctr")
        left = x + 18 + label_width
        space = w - label_width - 100
        step = (h - 54) / len(labels)
        highest = max(values)
        for index, (label, value) in enumerate(zip(labels, values)):
            top = y + 42 + index * step
            color = colors[index] if colors else PURPLE
            self.text(x + 14, top, label_width - 4, step * 0.7, label, 11, GRAY, align="r")
            length = space * value / highest
            self.rect(left, top, length, step * 0.7, color)
            self.text(left + length + 6, top, 70, step * 0.7, formatter(value), 11, DARK, True)
        self.line(left, y + 38, left, y + h - 12, DASH, 1)

    def xml(self):
        return (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld {NS}><p:cSld><p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
            f'{"".join(self.shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
        ).encode("utf-8")


class Deck:
    def __init__(self, base):
        self.base = base
        self.slides = []

    def add(self, layout="content"):
        slide = Slide(layout)
        self.slides.append(slide)
        return slide

    def save(self, path):
        def serialize(tree):
            return etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)

        with zipfile.ZipFile(self.base) as source:
            parts = {name: source.read(name) for name in source.namelist() if not name.endswith("/")}
        presentation = etree.fromstring(parts["ppt/presentation.xml"])
        relations = etree.fromstring(parts["ppt/_rels/presentation.xml.rels"])
        types = etree.fromstring(parts["[Content_Types].xml"])
        slide_list = presentation.find(f"{{{P_NS}}}sldIdLst")
        for index, slide in enumerate(self.slides, 1):
            name = f"ppt/slides/slide{index}.xml"
            parts[name] = slide.xml()
            parts[f"ppt/slides/_rels/slide{index}.xml.rels"] = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{PKG_NS}">'
                f'<Relationship Id="rId1" Type="{R_NS}/slideLayout" Target="../slideLayouts/slideLayout{slide.layout}.xml"/></Relationships>'
            ).encode("utf-8")
            relation = f"rIdSlide{index}"
            etree.SubElement(relations, f"{{{PKG_NS}}}Relationship", Id=relation, Type=f"{R_NS}/slide", Target=f"slides/slide{index}.xml")
            entry = etree.SubElement(slide_list, f"{{{P_NS}}}sldId", id=str(255 + index))
            entry.set(f"{{{R_NS}}}id", relation)
            etree.SubElement(types, f"{{{CT_NS}}}Override", PartName="/" + name, ContentType=SLIDE_TYPE)
        parts["ppt/presentation.xml"] = serialize(presentation)
        parts["ppt/_rels/presentation.xml.rels"] = serialize(relations)
        parts["[Content_Types].xml"] = serialize(types)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
            for name, data in parts.items():
                target.writestr(name, data)
