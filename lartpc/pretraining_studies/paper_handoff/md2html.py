"""REPORT_*.md -> report.html (artifact page). Handles the subset used: #-headings, paragraphs, - / 1. lists with wrapped lines, pipe tables, **bold**, `code`."""
import html, re, sys
src = open(sys.argv[1]).read().split("\n")
def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return t.replace("+-", "±").replace("-&gt;", "→")
out, i, n = [], 0, len(src)
def slug(t): return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
toc = []
while i < n:
    l = src[i]
    if not l.strip(): i += 1; continue
    m = re.match(r"(#+) (.*)", l)
    if m:
        lv = len(m.group(1)); t = m.group(2)
        if lv == 1: out.append(f"<h1>{inline(t)}</h1>")
        else:
            if lv == 2: toc.append((slug(t), t))
            out.append(f'<h{lv} id="{slug(t)}">{inline(t)}</h{lv}>')
        i += 1; continue
    if l.startswith("|"):
        rows = []
        while i < n and src[i].startswith("|"): rows.append([c.strip() for c in src[i].strip().strip("|").split("|")]); i += 1
        # cells containing an escaped pipe inside code are not used except |corr|; rejoin if row longer than header
        hd = rows[0]; body = rows[2:]
        fix = []
        for r in body:
            while len(r) > len(hd): r = r[:-3] + ["|".join(r[-3:-1])] + r[-1:] if False else [r[0] + "|" + r[1] + "|" + r[2]] + r[3:]
            fix.append(r)
        h = "<div class='tw'><table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in hd) + "</tr></thead><tbody>"
        for r in fix: h += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
        out.append(h + "</tbody></table></div>"); continue
    m = re.match(r"(\s*)(-|\d+\.) (.*)", l)
    if m and not m.group(1):
        tag = "ul" if m.group(2) == "-" else "ol"; items = []
        while i < n and src[i].strip():
            mm = re.match(r"(-|\d+\.) (.*)", src[i])
            if mm: items.append(mm.group(2))
            elif src[i].startswith(" "): items[-1] += " " + src[i].strip()
            else: break
            i += 1
            while i < n and not src[i].strip() and i + 1 < n and re.match(r"(-|\d+\.) ", src[i + 1]) and tag == "ol": i += 1
        out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
    para = []
    while i < n and src[i].strip() and not re.match(r"(#|\||- |\d+\. )", src[i]): para.append(src[i].strip()); i += 1
    out.append("<p>" + inline(" ".join(para)) + "</p>")
body = "\n".join(out)
nav = "<nav><span>Sections</span>" + "".join(f'<a href="#{s}">{html.escape(t)}</a>' for s, t in toc) + "</nav>"
body = body.replace("</h1>", "</h1>\n" + open("page_note.html").read() + nav, 1)
open("report.html", "w").write(open("page_head.html").read() + "<main>\n" + body + "\n</main>\n")
