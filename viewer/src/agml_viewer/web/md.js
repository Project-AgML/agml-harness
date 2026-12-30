// Markdown to a tree of {tag, attrs, kids} and strings. The page builds DOM nodes from it, so text from the model or
// the knowledge base is never parsed as HTML. Covers headings, paragraphs, lists, tables, code, rules, links, bold
// and italic; images are left as text.

const INLINE = new RegExp([
  "`([^`]+)`",                                                             // 1 code
  "\\*\\*(.+?)\\*\\*",                                                     // 2 bold
  "\\*([^*\\s](?:[^*]*[^*\\s])?)\\*",                                      // 3 italic
  "\\[([^\\]]+)\\]\\((https?:\\/\\/(?:[^\\s()]|\\([^\\s()]*\\))+)\\)",     // 4 text, 5 url
  "(https?:\\/\\/[^\\s<>\"'|)]*[^\\s<>\"'|).,;:])",                        // 6 bare url
].join("|"), "g");

const node = (tag, kids, attrs = {}) => ({ tag, attrs, kids });

export function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    if (m[1] !== undefined) out.push(node("code", [m[1]]));
    else if (m[2] !== undefined) out.push(node("strong", inline(m[2])));
    else if (m[3] !== undefined) out.push(node("em", inline(m[3])));
    else if (m[4] !== undefined) out.push(node("a", [m[4]], { href: m[5] }));
    else out.push(node("a", [m[6]], { href: m[6] }));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isRule = (line) => line !== undefined && line.includes("-") && /^\s*\|?[\s:|-]+\|?\s*$/.test(line);
const ITEM = /^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/;

export function parse(text) {
  const lines = text.split(/\r?\n/);
  const out = [];
  let para = [];
  const flush = () => { if (para.length) out.push(node("p", inline(para.join(" ")))); para = []; };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m;
    if (/^\s*```/.test(line)) {
      flush();
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      out.push(node("pre", [node("code", [code.join("\n")])]));
    } else if (!line.trim()) {
      flush();
    } else if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
      flush();
      out.push(node(`h${Math.min(m[1].length + 2, 6)}`, inline(m[2])));     // h1, h2 are the page's own
    } else if (line.includes("|") && lines[i + 1]?.includes("|") && isRule(lines[i + 1])) {
      flush();
      const row = (tag, l) => node("tr", cells(l).map((c) => node(tag, inline(c))));
      const head = row("th", line), body = [];
      i++;
      while (lines[i + 1]?.includes("|")) body.push(row("td", lines[++i]));
      out.push(node("table", [node("thead", [head]), node("tbody", body)]));
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      flush();
      out.push(node("hr", []));
    } else if ((m = line.match(ITEM))) {
      flush();
      const ordered = m[1] !== undefined, items = [m[2]];
      const start = m[1];
      while (i + 1 < lines.length) {
        const n = lines[i + 1].match(ITEM);
        if (n && (n[1] !== undefined) === ordered) items.push(n[2]);
        else if (!n && /^\s+\S/.test(lines[i + 1])) items[items.length - 1] += " " + lines[i + 1].trim();
        else break;
        i++;
      }
      out.push(node(ordered ? "ol" : "ul", items.map((t) => node("li", inline(t))), ordered ? { start } : {}));
    } else {
      para.push(line.trim());
    }
  }
  flush();
  return out;
}
