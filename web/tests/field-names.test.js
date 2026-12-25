import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { parse } from 'svelte/compiler';

// A name an element is given (aria-label) stands in place of the words its
// label prints. Whoever steers by voice says the printed words, and a screen
// reader reads both, so the name has to hold them (WCAG 2.5.3).
const FIELDS = ['select', 'input', 'textarea', 'AgentSelect'];

/** The markup's own words, with every expression as it stands in the source,
 * and `null` for the field, whose place among them it marks. */
function said(node, source, field) {
  if (node === field) return [null];
  if (node.type === 'Text') return [node.data];
  if (node.type === 'ExpressionTag') return [spoken(node.expression, source)];
  return (node.fragment ?? node).nodes?.flatMap(kid => said(kid, source, field)) ?? [];
}
/** What an expression says: a template's words around its values, any other as it is written. */
const spoken = (expression, source) => (expression.type === 'TemplateLiteral'
  ? expression.quasis.map((part, at) => part.value.cooked + (expression.expressions[at] ? spoken(expression.expressions[at], source) : '')).join('')
  : expression.type === 'Literal' ? String(expression.value) : `{${source.slice(expression.start, expression.end)}}`);
function* elements(node) {
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node)) { for (const one of node) yield* elements(one); return; }
  if (['RegularElement', 'Component'].includes(node.type)) yield node;
  for (const [key, value] of Object.entries(node)) if (key !== 'parent' && key !== 'metadata') yield* elements(value);
}

test('the words printed on a field are in the name it is given, for whoever says them to press it', async () => {
  const root = new URL('../src/', import.meta.url), missing = [];
  let named = 0;
  for (const file of (await readdir(root, { recursive: true })).filter(name => name.endsWith('.svelte'))) {
    const source = await readFile(new URL(file, root), 'utf8');
    for (const label of elements(parse(source, { modern: true }).fragment)) {
      if (label.name !== 'label') continue;
      const field = [...elements(label.fragment)].find(node => FIELDS.includes(node.name));
      const given = field?.attributes.find(attribute => attribute.name === (field.name === 'AgentSelect' ? 'label' : 'aria-label'));
      if (!given) continue;
      const name = [given.value].flat().map(part => (part.type === 'Text' ? part.data : spoken(part.expression, source))).join('');
      // What stands before the field names it, up to a note of its own ("Drawn tile · already in hand").
      const words = said(label, source, field), printed = words.slice(0, words.indexOf(null)).join('').replace(/\s+/g, ' ').trim().split(' · ')[0];
      if (!printed) continue;
      named++;
      if (!name.toLowerCase().includes(printed.toLowerCase())) missing.push(`${file}: "${printed}" is named "${name}"`);
    }
  }
  assert.ok(named > 10, `the page has fields that are named and labelled: ${named}`);
  assert.deepEqual(missing, []);
});
