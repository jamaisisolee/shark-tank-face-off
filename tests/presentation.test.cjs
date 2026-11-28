const assert = require('node:assert/strict');
const { makeIllustration } = require('../docs/illustration.js');

const d = makeIllustration();
assert.equal(d.n, 384);
assert.equal(d.split.filter(Boolean).length, 192);
assert.equal(new Set(d.founder).size, 12);
assert.equal(d.test_index.length, 192);
assert.equal(d.pos.none.length, d.n * 3);
assert.equal(d.pos.founder.length, d.n * 3);
assert.notDeepEqual(d.pos.none, d.pos.founder);
for (const mode of ['none', 'founder', 'global', 'random']) {
  assert.equal(d.nbr[mode].length, d.test_index.length);
  assert.ok(d.nbr[mode].every(row => row.length === 8 && row.every(i => d.split[i] === 0)));
}
assert.deepEqual(makeIllustration(), d, 'illustration must be deterministic');
console.log('presentation illustration: OK');
