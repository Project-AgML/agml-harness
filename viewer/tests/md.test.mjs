// node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";
import { inline, parse } from "../src/agml_viewer/web/md.js";

const tags = (text) => parse(text).map((n) => n.tag);

test("blocks", () => {
  assert.deepEqual(tags("# T\n\nsome\ntext\n\n- a\n- b\n\n1. x\n2. y\n\n---\n```\n# no\n```"),
    ["h3", "p", "ul", "ol", "hr", "pre"]);
  assert.deepEqual(parse("some\ntext")[0].kids, ["some text"]);
});

test("table", () => {
  const [t] = parse("| trait | range |\n|---|:--:|\n| height | 60-100 |\n| tillers | 3-8 |");
  assert.equal(t.tag, "table");
  assert.equal(t.kids[1].kids.length, 2);
  assert.deepEqual(t.kids[1].kids[0].kids.map((c) => c.kids[0]), ["height", "60-100"]);
});

test("inline marks and links, with brackets in a DOI", () => {
  assert.deepEqual(inline("a **b** *c* `d`").map((n) => n.tag ?? n), ["a ", "strong", " ", "em", " ", "code"]);
  assert.equal(inline("[p](https://doi.org/10.1016/S0378(02)1)")[0].attrs.href, "https://doi.org/10.1016/S0378(02)1");
  assert.equal(inline("see https://x.org/a.")[1].attrs.href, "https://x.org/a");
});

test("HTML and script links stay text", () => {
  assert.deepEqual(parse("<img src=x onerror=alert(1)>")[0].kids, ["<img src=x onerror=alert(1)>"]);
  assert.deepEqual(inline("[x](javascript:alert(1))"), ["[x](javascript:alert(1))"]);
});

test("an unfinished block while streaming does not hang or throw", () => {
  for (const s of ["```\ncode", "| a | b |", "- ", "**bo", "[x](https://"]) parse(s);
});
