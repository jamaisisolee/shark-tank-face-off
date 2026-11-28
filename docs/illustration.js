// Deterministic illustration for the public deck. No individual study records are included.
function makeIllustration() {
  let seed = 17;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const n = 384, perFounder = 32, split = [], founder = [], label = [], talking = [];
  const pos = { none: [], founder: [], global: [], random: [] };
  const modes = Object.keys(pos);

  for (let i = 0; i < n; i++) {
    const f = Math.floor(i / perFounder), c = rand();
    founder.push(f);
    split.push(f >= 6 ? 1 : 0);
    label.push(c < .6 ? 0 : c < .82 ? 1 : c < .91 ? 2 : 3);
    talking.push(rand() < .35);
    const a = 2 * Math.PI * f / 12;
    const jitter = [rand() - .5, rand() - .5, rand() - .5];
    const cloud = [rand() - .5, rand() - .5, rand() - .5];
    const raw = [.75 * Math.cos(a) + .14 * jitter[0], .55 * Math.sin(a) + .14 * jitter[1], .45 * Math.sin(2 * a) + .14 * jitter[2]];
    pos.none.push(...raw);
    pos.global.push(raw[0] + .06, raw[1] - .04, raw[2] + .03);
    pos.random.push(raw[0] - .28 * Math.cos(a + 1.7), raw[1] - .28 * Math.sin(a + 1.7), raw[2] + .1);
    pos.founder.push(.95 * cloud[0], .85 * cloud[1], .8 * cloud[2]);
  }

  const test_index = Array.from({ length: n / 2 }, (_, i) => i + n / 2);
  const nbr = {};
  for (const mode of modes) {
    const p = pos[mode];
    nbr[mode] = test_index.map(i => {
      const x = 3 * i;
      return Array.from({ length: n / 2 }, (_, j) => j)
        .sort((a, b) => {
          const dist = j => (p[3 * j] - p[x]) ** 2 + (p[3 * j + 1] - p[x + 1]) ** 2 + (p[3 * j + 2] - p[x + 2]) ** 2;
          return dist(a) - dist(b);
        }).slice(0, 8);
    });
  }

  // These are published aggregate measurements; the dots and neighbours above are illustrative.
  const stats = {
    none: { nn_same_founder: .981, mem16_distinct_founders: 5.61, mem16_same_label: .457 },
    founder: { nn_same_founder: .666, mem16_distinct_founders: 11.98, mem16_same_label: .537 },
    global: { nn_same_founder: .98, mem16_distinct_founders: 5.63, mem16_same_label: .461 },
    random: { nn_same_founder: 1, mem16_distinct_founders: 3.98, mem16_same_label: .457 },
  };
  return { labels: ['neutral', 'happy', 'surprised', 'negative'], n, split, founder, label,
    talking, pos, nbr, stats, test_index, example: test_index[83] };
}

if (typeof module !== 'undefined') module.exports = { makeIllustration };
if (typeof window !== 'undefined') window.makeIllustration = makeIllustration;
