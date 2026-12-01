"""Minimal Markdown -> HTML for paper.md (headings, paragraphs, nested lists, pipe tables, images, bold/italic/code, links).
  python md2html.py ../../paper.md paper.html     (images are resolved relative to the paper folder and embedded as data URIs)"""
import base64, html, os, re, sys

src, out = sys.argv[1], sys.argv[2]; base = os.path.dirname(os.path.abspath(src))
lines = open(src, encoding="utf-8").read().splitlines()


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<=[.,\[])\*|\*(?=\])", "\x00", t)  # wildcard in a number label such as [F.C1a.*]: literal
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = t.replace("\x00", "*")
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    return t


def img(alt, path):
    p = os.path.join(base, path); data = base64.b64encode(open(p, "rb").read()).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{data}"></figure>'


o = []; i = 0
while i < len(lines):
    l = lines[i]
    if not l.strip():
        i += 1; continue
    if l.startswith("```"):
        i += 1; code = []
        while i < len(lines) and not lines[i].startswith("```"):
            code.append(html.escape(lines[i])); i += 1
        o.append("<pre><code>" + "\n".join(code) + "</code></pre>"); i += 1; continue
    if l.startswith(">"):
        q = []
        while i < len(lines) and lines[i].startswith(">"):
            q.append(lines[i][1:].strip()); i += 1
        o.append("<blockquote><p>" + inline(" ".join(q)) + "</p></blockquote>"); continue
    if l.startswith("**") and i + 1 < len(lines) and lines[i + 1].startswith("**") and re.match(r"^\*\*[^*]+:\*\*", l):
        meta = []
        while i < len(lines) and re.match(r"^\*\*[^*]+:\*\*", lines[i]):
            meta.append(inline(lines[i])); i += 1
        o.append("<p>" + "<br>".join(meta) + "</p>"); continue
    m = re.match(r"^(#{1,4}) (.*)", l)
    if m:
        n = len(m.group(1)); o.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
    m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", l)
    if m:
        o.append(img(m.group(1), m.group(2))); i += 1; continue
    if l.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
        hdr, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
        o.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in hdr) + "</tr></thead><tbody>"
                 + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>"); continue
    if re.match(r"^\s*([-*]|\d+\.) ", l):
        stack = []
        while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.) ", lines[i]) or (lines[i].startswith("  ") and lines[i].strip() and stack)):
            m = re.match(r"^(\s*)([-*]|\d+\.) (.*)", lines[i])
            if not m:                                   # continuation line of the previous item
                o[-1] = o[-1][:-5] + " " + inline(lines[i].strip()) + "</li>"; i += 1; continue
            ind, tag = len(m.group(1)), ("ol" if m.group(2)[0].isdigit() else "ul")
            while stack and ind < stack[-1][0]:
                o.append(f"</{stack.pop()[1]}>")
            if not stack or ind > stack[-1][0]:
                o.append(f"<{tag}>"); stack.append((ind, tag))
            o.append(f"<li>{inline(m.group(3))}</li>"); i += 1
        while stack:
            o.append(f"</{stack.pop()[1]}>")
        continue
    para = []
    while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,4} |\||!\[|\s*([-*]|\d+\.) )", lines[i]):
        para.append(lines[i].strip()); i += 1
    o.append(f"<p>{inline(' '.join(para))}</p>")

css = """body{font-family:Georgia,'Times New Roman',serif;font-size:10.5pt;line-height:1.42;color:#1f1f1e;max-width:46em;margin:0 auto}
h1{font-size:16pt;line-height:1.25;margin:0 0 .6em}h2{font-size:13pt;margin:1.3em 0 .4em;border-bottom:1px solid #ddd}h3{font-size:11.5pt;margin:1.1em 0 .3em}
p{margin:.45em 0}ul,ol{margin:.3em 0 .5em 1.2em;padding-left:.6em}li{margin:.12em 0}code{font-family:Consolas,monospace;font-size:9pt;background:#f3f2ee;padding:0 .2em}
blockquote{margin:.6em 0;padding:.4em .8em;border-left:3px solid #bbb;background:#f7f6f2;font-size:9.5pt}pre{background:#f3f2ee;padding:.5em;font-size:7.5pt;white-space:pre-wrap;word-break:break-all}figure{margin:.6em 0;text-align:center}figure img{max-width:100%}table{border-collapse:collapse;margin:.6em 0;font-size:9.5pt}th,td{border:1px solid #ccc;padding:.25em .5em;text-align:left}th{background:#f3f2ee}
figure{margin:.8em 0;text-align:center;page-break-inside:avoid}img{max-width:100%}a{color:#1a5fb4;text-decoration:none}
@page{size:A4;margin:18mm 17mm}"""
open(out, "w", encoding="utf-8").write(f'<!doctype html><html><head><meta charset="utf-8"><title>A one-shot aversion term dampens the 46-generation rise of an evolved illness-learning rate in a simulation, at short and medium illness delays</title><style>{css}</style></head><body>{"".join(o)}</body></html>')
print("wrote", out)
