import assert from 'node:assert/strict';
import test from 'node:test';
import { existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { render } from 'svelte/server';
import { TILE_TYPES, tileFile, tileShorthand, tileWords } from '../src/lib/tiles.js';
import { MATISSE_DRAGON_URL, TILE_FACE_CONTEXT, TILE_FACE_OPTIONS, TILE_IMAGE_URLS, tileImage } from '../src/lib/tile-faces.js';
import { MATISSE_APPROVED } from '../src/lib/matisse-faces.js';
import { VAN_GOGH_APPROVED } from '../src/lib/van-gogh-faces.js';
import { readSettings } from '../src/lib/session.js';
import { componentLoader } from './fixtures/load-component.js';

const publicRoot = new URL('../public/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('tiles/matisse/manifest.json', publicRoot), 'utf8'));
const faces = TILE_FACE_OPTIONS.map(face => face.value);
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

/** The size in pixels of a WebP, read from its header: a lossy one's frame,
 * a lossless one's, or the canvas of one that carries transparency. */
function webpSize(bytes) {
  assert.equal(bytes.toString('latin1', 0, 4), 'RIFF');
  assert.equal(bytes.toString('latin1', 8, 12), 'WEBP');
  const kind = bytes.toString('latin1', 12, 16);
  if (kind === 'VP8 ') return { width: bytes.readUInt16LE(26) & 0x3fff, height: bytes.readUInt16LE(28) & 0x3fff };
  if (kind === 'VP8L') { const bits = bytes.readUInt32LE(21); return { width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 }; }
  assert.equal(kind, 'VP8X');
  return { width: bytes.readUIntLE(24, 3) + 1, height: bytes.readUIntLE(27, 3) + 1 };
}

/** The raster a face's SVG carries, checked against what its manifest entry
 * says ships: the face of that digest, carrying a WebP of a pixel to a unit
 * of the box it is drawn in. Answers the raster's size. */
function shippedRaster(svg, entry) {
  assert.equal(sha256(svg), entry.svgSha256, entry.svg);
  const embedded = svg.match(/<image clip-path="url\(#face\)" x="[-\d.]+" y="[-\d.]+" width="([\d.]+)" height="([\d.]+)" preserveAspectRatio="none" href="data:(image\/[a-z]+);base64,([A-Za-z0-9+/=]+)"\/>/);
  assert.ok(embedded, entry.svg);
  assert.equal(embedded[3], 'image/webp');
  assert.equal(entry.rasterMimeType, 'image/webp');
  const size = webpSize(Buffer.from(embedded[4], 'base64'));
  assert.deepEqual(size, { width: Math.ceil(Number(embedded[1])), height: Math.ceil(Number(embedded[2])) }, entry.svg);
  return size;
}

/** The size of the raster a face carries where it is a WebP, and nothing
 * for an AVIF, whose header this does not read. */
function webpOrAvifSize(svg) {
  const embedded = svg.match(/href="data:image\/webp;base64,([A-Za-z0-9+/=]+)"/);
  return embedded ? webpSize(Buffer.from(embedded[1], 'base64')) : {};
}

test('Van Gogh preserves selected Almond Branches, East A and Winter B, excludes K and uses Almond Blossom C for white dragon and Painter C for red dragon', () => {
  const approved = ['1p', '5p', '3s', '3m', '7z', '1s', '2p', '9p', '6s', '5z', '1z', '4z', '2m', '4m', '2s', '4s', '7s', '8s', '5s', '9s', '3p', '5m', '6m', '7m', '4p', '8m', '6p', '7p', '9m', '8p', '6z', '1m', '2z', '3z'];
  assert.deepEqual(VAN_GOGH_APPROVED, approved);
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  assert.deepEqual(set.tiles.map(tile => tile.tile), approved);
  assert.deepEqual(set.tiles.map(tile => tile.candidate), ['A', 'B', 'Vase A', 'Characters A', 'Painter C', 'G', 'H', 'Disks C', 'Six B (green)', 'Almond Blossom C', 'East A', 'Winter B', 'Roof Garden C', 'Characters C', 'Flutes B', 'Sunlit Garden B', 'Seven C', 'Bamboo Raft', 'Copper Sunset Standalone B', 'Wind Chime A', 'Lanterns B', 'Vineyard A', 'Scarlet Loom C', 'Irises C', 'Oranges A', 'Starry Olive Grove', 'Kitchen B', 'Seven Apples (corrected)', 'Poppy Hillside B', 'Eight Lemons', 'Vineyard Dragon C', 'Red Sail C', 'South A', 'West B (cloud strokes)']);
  assert.deepEqual(set.rejected.map(tile => tile.candidate), ['K']);
  assert.equal(tileImage('1z', 'van-gogh'), 'tiles/van-gogh/approved/Ton.svg');
  assert.equal(set.tiles.find(tile => tile.tile === '1z').source,
    'docs/design/van-gogh/studies/03-east-wind-alternatives.png');
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  const three = set.tiles.find(tile => tile.tile === '3m');
  assert.equal(three.source, 'docs/design/van-gogh/studies/06-three-characters-new-directions.png');
  assert.deepEqual(three.crop, { x: 25, y: 93, width: 523, height: 782 });
  assert.equal(hash(readFileSync(new URL(`../../${three.source}`, import.meta.url))),
    'a0d0c325a5f63f6121555e099afcbba65cfaeb2941aee3962572b371282bfdd7');
  assert.equal(set.superseded.find(tile => tile.candidate === 'D').activeCandidate, 'Characters A');
  const north = set.tiles.find(tile => tile.tile === '4z');
  assert.equal(tileImage('4z', 'van-gogh'), 'tiles/van-gogh/approved/Pei.svg');
  assert.equal(north.source, 'docs/design/van-gogh/studies/28-north-wind-winter-b-approved.svg');
  assert.deepEqual(north.crop, { x: 0, y: 0, width: 300, height: 400 });
  assert.equal(hash(readFileSync(new URL(`../../${north.source}`, import.meta.url))),
    '731701567e7f7ee83311e8d19953e339f87b4997d9932f24f0c92aa6c3cb142f');
  for (const source of set.sources) {
    assert.equal(hash(readFileSync(new URL(`../../${source.source}`, import.meta.url))), source.sha256);
  }
  for (const tile of TILE_TYPES) {
    const entry = set.tiles.find(entry => entry.tile === tile);
    const url = tileImage(tile, 'van-gogh');
    if (!entry) {
      assert.equal(url, null);
      continue;
    }
    assert.equal(url, `tiles/van-gogh/${entry.svg}`);
    const svg = readFileSync(new URL(url, publicRoot), 'utf8');
    assert.match(svg, /viewBox="0 0 300 400"/);
    assert.match(svg, /rx="26"/);
    if (entry.png) {
      // The approved pixels are the lossless crop, which is kept and not
      // published; the face ships that crop at its own size (face-fit.mjs).
      const png = readFileSync(new URL(`tiles/van-gogh/${entry.png}`, publicRoot));
      assert.equal(hash(png), entry.pngSha256);
      assert.deepEqual(shippedRaster(svg, entry), entry.raster, tile);
    } else {
      assert.equal(hash(svg), entry.svgSha256);
      assert.equal(entry.rasterMimeType, ['5s', '2m', '2s', '3s', '4s', '9m', '6z', '1m', '2z', '4z', '3z', '5z', '7z', '6m'].includes(tile) ? 'image/avif' : 'image/webp');
      assert.ok(svg.includes(`data:${entry.rasterMimeType};base64,`));
      const embedded = svg.match(/href="data:image\/(?:webp|avif);base64,([A-Za-z0-9+/=]+)"/);
      assert.ok(embedded);
      assert.equal(hash(Buffer.from(embedded[1], 'base64')), entry.rasterSha256);
    }
  }
  assert.equal(tileImage('not-a-tile', 'van-gogh'), 'tiles/Front.svg');
});

test('all 34 Matisse faces resolve to approved art with no placeholders', () => {
  assert.equal(TILE_TYPES.length, 34);
  assert.deepEqual(manifest.tiles.map(tile => tile.tile).sort(), [...TILE_TYPES].sort());
  assert.equal(manifest.placeholders.length, 0);
  for (const tile of TILE_TYPES) {
    const url = tileImage(tile, 'matisse');
    const svg = readFileSync(new URL(url, publicRoot), 'utf8');
    assert.match(svg, /viewBox="0 0 300 400"/);
    assert.match(url, /\/approved\//);
    const entry = manifest.tiles.find(entry => entry.tile === tile);
    assert.equal(url, `tiles/matisse/${entry.svg}`);
    assert.equal(sha256(readFileSync(new URL(`tiles/matisse/${entry.png}`, publicRoot))), entry.pngSha256, tile);
    assert.deepEqual(shippedRaster(svg, entry), entry.raster, tile);
  }
  assert.equal(tileImage('8m', 'matisse'), 'tiles/matisse/approved/Man8.svg');
  // The white dragon's lit twin ships the same way.
  const foil = manifest.tiles.find(entry => entry.tile === '5z').foil;
  assert.equal(sha256(readFileSync(new URL(`tiles/matisse/${foil.png}`, publicRoot))), foil.pngSha256);
  assert.deepEqual(shippedRaster(readFileSync(new URL(`tiles/matisse/${foil.svg}`, publicRoot), 'utf8'), foil), foil.raster);
});

test('no artist face is sent at more than its own size', () => {
  // A face is drawn at most 60 CSS pixels wide. Each used to carry its
  // lossless crop, up to 1086 by 1448 pixels and 4 MB, and the two sets
  // together were 61 MB of a first visit's download. Now a face carries a
  // raster of about a pixel a unit, and the sets stay small.
  let total = 0;
  for (const url of TILE_IMAGE_URLS.filter(url => /^tiles\/(matisse|van-gogh)\//.test(url))) {
    const svg = readFileSync(new URL(url, publicRoot));
    total += svg.length;
    assert.ok(svg.length <= 160 * 1024, `${url} is ${svg.length} bytes`);
    assert.doesNotMatch(svg.toString('utf8'), /data:image\/png/, url);
    const { width, height } = webpOrAvifSize(svg.toString('utf8'));
    if (width) assert.ok(width <= 340 && height <= 500, `${url} carries ${width}x${height} pixels`);
  }
  assert.ok(total <= 4 * 1024 * 1024, `the artists' faces are ${total} bytes`);
});


test('hidden tiles cannot reveal their identity through any face set', () => {
  for (const face of faces) {
    for (const tile of TILE_TYPES) assert.equal(tileImage(tile, face, true), 'tiles/Back.svg');
    assert.equal(tileImage(null, face), 'tiles/Back.svg');
  }
  assert.equal(tileImage('5z'), 'tiles/Haku.svg');
  assert.equal(tileImage('5z', 'matisse'), 'tiles/matisse/approved/Haku.svg');
  assert.equal(tileImage('7m', 'classic'), 'tiles/Man7.svg');
});

test('all selectable face sets are in the preload inventory with valid files', () => {
  assert.equal(new Set(TILE_IMAGE_URLS).size, TILE_IMAGE_URLS.length);
  assert.ok(TILE_IMAGE_URLS.includes('tiles/matisse/approved/Haku-foil.svg'));
  assert.equal(TILE_IMAGE_URLS.some(url => url.includes('/placeholders/')), false);
  assert.equal(TILE_IMAGE_URLS.some(url => url.startsWith('tiles/cubist/')), false);
  assert.equal(TILE_IMAGE_URLS.filter(url => url.startsWith('tiles/van-gogh/')).length, VAN_GOGH_APPROVED.length);
  for (const face of faces) {
    for (const tile of TILE_TYPES) {
      const url = tileImage(tile, face);
      if (url) assert.ok(TILE_IMAGE_URLS.includes(url), `${face} ${tile}`);
    }
  }
  for (const url of TILE_IMAGE_URLS) assert.match(readFileSync(new URL(url, publicRoot), 'utf8'), /<svg/);
});

test('an artist\'s set names exactly the tiles it has not painted, and fetches nothing for them', () => {
  for (const [face, approved] of [['matisse', MATISSE_APPROVED], ['van-gogh', VAN_GOGH_APPROVED]]) {
    for (const tile of TILE_TYPES) {
      assert.equal(tileImage(tile, face), approved.includes(tile) ? `tiles/${face}/approved/${tileFile(tile)}.svg` : null, `${face} ${tile}`);
    }
    // The offline copy holds the set's approved pictures and nothing else.
    assert.equal(TILE_IMAGE_URLS.filter(url => url.startsWith(`tiles/${face}/`) && url !== MATISSE_DRAGON_URL).length, approved.length, face);
  }
  for (const tile of TILE_TYPES) assert.equal(tileImage(tile, 'classic'), `tiles/${tileFile(tile)}.svg`);
  assert.equal(TILE_IMAGE_URLS.includes(null), false);
  // Where the words do not fit: a suited tile as the notation writes it,
  // its number and its suit's letter, so a suit never rests on its colour
  // alone; a wind's compass point and a dragon's colour, the white one
  // apart from the west.
  assert.deepEqual(TILE_TYPES.filter(tile => tile[1] === 'z').map(tileShorthand), ['E', 'S', 'W', 'N', 'Wh', 'G', 'R']);
  for (const tile of TILE_TYPES.filter(tile => tile[1] !== 'z')) assert.equal(tileShorthand(tile), tile);
  assert.deepEqual(['2m', '2p', '2s'].map(tileShorthand), ['2m', '2p', '2s']);
  assert.equal(tileShorthand('not-a-tile'), '');
  assert.equal(tileShorthand(null), '');
});

test('the exports record that an unpainted tile is written out, and ship no stand-in picture for it', () => {
  const read = name => JSON.parse(readFileSync(new URL(`tiles/${name}/manifest.json`, publicRoot), 'utf8'));
  const vanGogh = read('van-gogh');
  assert.equal(vanGogh.fallback, 'text');
  // So does the Van Gogh design record, which once said Classic stood in.
  const design = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/manifest.json', import.meta.url), 'utf8'));
  assert.equal(design.deployment.fallback, 'text');
  assert.deepEqual(vanGogh.remaining, TILE_TYPES.filter(tile => !VAN_GOGH_APPROVED.includes(tile)));
  for (const name of ['matisse', 'van-gogh']) assert.equal(existsSync(new URL(`tiles/${name}/placeholders`, publicRoot)), false, name);
  // The previews say so, and show only painted faces in their hands.
  const preview = name => readFileSync(new URL(`tiles/${name}/preview.html`, publicRoot), 'utf8');
  // The Van Gogh page names them in its own words: by suit, in disks where
  // the game says circles, and 1 character, never 1 characters.
  const series = items => items.length > 1 ? `${items.slice(0, -1).join(', ')} and ${items.at(-1)}` : items.join('');
  const unpainted = [['m', 'character', 'characters'], ['p', 'disk', 'disks'], ['s', 'bamboo', 'bamboo']].map(([suit, one, many]) => {
    const ranks = vanGogh.remaining.filter(tile => tile[1] === suit).map(tile => tile[0]);
    return ranks.length ? `${series(ranks)} ${ranks.join() === '1' ? one : many}` : '';
  }).concat(series(vanGogh.remaining.filter(tile => tile[1] === 'z').map(tileWords))).filter(Boolean).join('; ');
  if (vanGogh.remaining.length) {
    assert.match(preview('van-gogh'), new RegExp(`remaining ${vanGogh.remaining.length} tiles show their names until their artwork is approved: ${unpainted}\\.`));
  } else {
    assert.match(preview('van-gogh'), /Every tile type now has approved artwork\./);
    assert.doesNotMatch(preview('van-gogh'), /remaining 0 tiles/);
  }
  assert.doesNotMatch(preview('van-gogh'), /\b1 characters\b|circles/);
  for (const name of ['van-gogh']) assert.doesNotMatch(preview(name), /Classic artwork|study placeholder|placeholders\/|src="\.\.\//, name);
  for (const name of ['export-van-gogh-tiles', 'export-matisse-tiles']) {
    assert.doesNotMatch(readFileSync(new URL(`../scripts/${name}.mjs`, import.meta.url), 'utf8'), /placeholders\/|fallback: 'classic'|<text /, name);
  }
});

test('tile face survives preference restoration and retired or invalid settings use Classic', () => {
  const read = value => readSettings({ getItem: () => JSON.stringify(value) });
  assert.equal(read({ version: 1, tileFace: 'matisse' }).tileFace, 'matisse');
  assert.equal(read({ version: 1, tileFace: 'matisse' }).tileFace, 'matisse');
  assert.equal(read({ version: 1, tileFace: 'cubist' }).tileFace, 'classic');
  assert.equal(read({ version: 1, tileFace: 'van-gogh' }).tileFace, 'van-gogh');
  for (const tileFace of [undefined, null, '', false, {}, 'other', '../other']) {
    assert.equal(read({ version: 1, tileFace }).tileFace, 'classic');
  }
  // No settings reset touched the tile face, and a newer version's record is
  // read as this one's; what is no version of any is not read.
  for (const version of [2, 3, 4, 5, 6, 7]) assert.equal(read({ version, tileFace: 'matisse' }).tileFace, 'matisse');
  for (const version of [0, '6', undefined]) assert.equal(read({ version, tileFace: 'matisse' }).tileFace, 'classic');
});

test('the real Tile component respects the selected face and hidden state', async () => {
  const Tile = await componentLoader()('Tile.svelte');
  for (const interactive of [false, true]) {
    const show = (tile, face, props = {}) => render(Tile, {
      props: { tile, ...(interactive ? { onclick() {} } : {}), ...props },
      context: new Map([[TILE_FACE_CONTEXT, () => face]]),
    }).body;
    for (const tile of TILE_TYPES) {
      for (const face of ['matisse', 'van-gogh']) {
        const html = show(tile, face), url = tileImage(tile, face);
        if (url) {
          assert.ok(html.includes(`src="${url}"`), `${face} ${tile}`);
          assert.doesNotMatch(html, /\bunpainted\b|class="name\b/, `${face} ${tile}`);
          continue;
        }
        // Not painted yet: the tile's own words on the set's rounded face,
        // with nothing to load, and the letters that stand in for them where
        // they cannot be read: a suit's letter under its number, or an
        // honour's letters in place of its words.
        const [lead, rest] = tileWords(tile).split(' ');
        const letters = tile[1] === 'z' ? tileShorthand(tile) : tile[1];
        assert.equal(tile[1] === 'z' ? letters : `${lead}${letters}`, tileShorthand(tile), `${face} ${tile}`);
        assert.doesNotMatch(html, /<img\b/, `${face} ${tile}`);
        assert.match(html, new RegExp(`class="tile [^"]*\\b${face}\\b`), `${face} ${tile}`);
        assert.match(html, /class="face[^"]*\bunpainted\b/);
        assert.match(html, new RegExp(`<span class="name[^"]*" aria-hidden="true"><b class="lead[^"]*">${lead}</b><span class="rest[^"]*">${rest}</span><b class="letters[^"]*">${letters}</b></span>`), `${face} ${tile}`);
        assert.match(html, new RegExp(`aria-label="${tileWords(tile)}"`));
        assert.match(html, new RegExp(`data-tile="${tile}"`));
      }
      for (const face of faces) {
        const hidden = show(tile, face, { facedown: true, dora: true });
        assert.match(hidden, /src="tiles\/Back.svg"/);
        assert.doesNotMatch(hidden, /matisse\/|van-gogh\/|class="foil|haku-dragon-reveal|\bunpainted\b|class="name\b/);
      }
    }
    const white = show('5z', 'matisse', { dora: true });
    assert.match(white, /approved\/Haku.svg/);
    assert.match(white, /class="foil/);
    assert.match(white, /haku-dragon-reveal/);
    assert.match(white, /approved\/Haku-foil.svg/);
    assert.doesNotMatch(show('5z', 'matisse'), /haku-dragon-reveal/);
    assert.match(show('5z', 'classic', { dora: true }), /haku-dragon-reveal/);
    assert.match(show('7m', 'classic'), /src="tiles\/Man7.svg"/);
    const vanGoghWhite = show('5z', 'van-gogh', { dora: true, rotated: true, size: 'small' });
    assert.match(vanGoghWhite, /tiles\/van-gogh\/approved\/Haku.svg/);
    assert.match(vanGoghWhite, /\bvan-gogh\b/);
    assert.match(vanGoghWhite, /\bringed\b/);
    assert.match(vanGoghWhite, /class="foil/);
    assert.doesNotMatch(vanGoghWhite, /haku-dragon-reveal|Haku-foil/);
    for (const tile of ['1z', '4z', '2m', '4m', '2s', '3s', '4s', '6s', '7s', '8s', '5s', '9s', '3p', '5m', '6m', '7m', '4p', '8m', '6p', '6z']) {
      const wind = show(tile, 'van-gogh', { dora: true, size: 'small' });
      assert.match(wind, /\bvan-gogh\b/);
      assert.match(wind, /\bringed\b/);
    }

  }
});

test('Van Gogh 4 characters preserves its exact approved source image', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  assert.equal(set.remaining.length, 34 - VAN_GOGH_APPROVED.length);
  for (const [tile, filename, expectedBlob] of [
    ['4m', '08-four-characters-cypress-fields.png', 'e3410ae633e835c6300a24bbce86e59e8999eab0'],
  ]) {
    const entry = set.tiles.find(entry => entry.tile === tile);
    assert.ok(entry);
    assert.equal(entry.source, `docs/design/van-gogh/studies/${filename}`);
    const source = readFileSync(new URL(`../../${entry.source}`, import.meta.url));
    const header = Buffer.from(`blob ${source.length}\0`);
    assert.equal(createHash('sha1').update(header).update(source).digest('hex'), expectedBlob);
    assert.deepEqual(readFileSync(new URL(`tiles/van-gogh/${entry.png}`, publicRoot)), source);
    assert.deepEqual(entry.crop, { x: 0, y: 0, width: source.readUInt32BE(16), height: source.readUInt32BE(20) });
    assert.ok(!set.remaining.includes(tile));
    assert.ok(TILE_IMAGE_URLS.includes(tileImage(tile, 'van-gogh')));
  }
});


test('Van Gogh Flutes B replaces two bamboo while Garden Rhythm remains recoverable', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  const entry = set.tiles.find(tile => tile.tile === '2s');
  assert.equal(set.tiles.length, 34);
  assert.equal(set.remaining.length, 0);
  assert.equal(set.tiles.filter(tile => tile.tile === '2s').length, 1);
  assert.equal(entry.candidate, 'Flutes B');
  assert.equal(entry.name, 'Sou2');
  assert.equal(entry.source, 'docs/design/van-gogh/studies/34-two-bamboo-flutes-b-approved.svg');
  assert.equal(tileImage('2s', 'van-gogh'), 'tiles/van-gogh/approved/Sou2.svg');
  assert.ok(TILE_IMAGE_URLS.includes(tileImage('2s', 'van-gogh')));
  const previous = set.superseded.find(tile => tile.tile === '2s' && tile.candidate === 'Bamboo B (green)');
  assert.equal(previous.activeCandidate, 'Flutes B');
  const bytes = readFileSync(new URL(`../../${previous.source}`, import.meta.url));
  assert.equal(createHash('sha256').update(bytes).digest('hex'),
    '528acc47e037fdce2fc9f48f827bbe554da35a1cc0186a4b74f1ac9fea0ad7ec');
  const provenance = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/two-bamboo-green.json', import.meta.url), 'utf8'));
  assert.equal(provenance.originalSha256, 'ba6cb69a60cc24173125750b412e3899a4406f28557256995ce81d4b34893748');
  assert.deepEqual(provenance.originalCrop, { x: 508, y: 143, width: 433, height: 667 });
  assert.equal(provenance.sourceSha256, createHash('sha256').update(bytes).digest('hex'));
});

test('Van Gogh Vase A replaces three bamboo while Triple Shoots remains recoverable', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  const entry = set.tiles.find(tile => tile.tile === '3s');
  assert.equal(set.tiles.length, 34);
  assert.equal(set.remaining.length, 0);
  assert.equal(set.tiles.filter(tile => tile.tile === '3s').length, 1);
  assert.equal(entry.candidate, 'Vase A');
  assert.equal(entry.name, 'Sou3');
  assert.equal(entry.source, 'docs/design/van-gogh/studies/33-three-bamboo-vase-a-approved.svg');
  assert.equal(tileImage('3s', 'van-gogh'), 'tiles/van-gogh/approved/Sou3.svg');
  assert.ok(TILE_IMAGE_URLS.includes(tileImage('3s', 'van-gogh')));
  const previous = set.superseded.find(tile => tile.tile === '3s' && tile.candidate === 'Bamboo A (green)');
  assert.equal(previous.activeCandidate, 'Vase A');
  const bytes = readFileSync(new URL(`../../${previous.source}`, import.meta.url));
  assert.equal(createHash('sha256').update(bytes).digest('hex'),
    'f2e1617a2e894622a28922f309747a8c2d0bb681fedd4ca37c1ba4b810135c7c');
  const provenance = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/three-bamboo-green.json', import.meta.url), 'utf8'));
  assert.equal(provenance.originalBoardSha256, '054b1a1a246a33a03d6594027b312a70e35c0c7c8ebbf2b58247dcb5e82ad48f');
  assert.deepEqual(provenance.originalCrop, { x: 38, y: 143, width: 439, height: 673 });
  assert.equal(provenance.productionSha256, createHash('sha256').update(bytes).digest('hex'));
  assert.equal(set.superseded.find(tile => tile.tile === '3s' && tile.candidate === 'C').activeCandidate, 'Vase A');
});

test('Van Gogh Sunlit Garden B replaces four bamboo while Moonlit Four remains recoverable', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  const entry = set.tiles.find(tile => tile.tile === '4s');
  assert.equal(set.tiles.length, 34);
  assert.equal(set.remaining.length, 0);
  assert.equal(set.tiles.filter(tile => tile.tile === '4s').length, 1);
  assert.equal(entry.candidate, 'Sunlit Garden B');
  assert.equal(entry.name, 'Sou4');
  assert.equal(entry.source, 'docs/design/van-gogh/studies/35-four-bamboo-sunlit-garden-b-approved.svg');
  assert.equal(tileImage('4s', 'van-gogh'), 'tiles/van-gogh/approved/Sou4.svg');
  assert.ok(TILE_IMAGE_URLS.includes(tileImage('4s', 'van-gogh')));
  const previous = set.superseded.find(tile => tile.tile === '4s' && tile.candidate === 'Bamboo C (green)');
  assert.equal(previous.activeCandidate, 'Sunlit Garden B');
  const bytes = readFileSync(new URL(`../../${previous.source}`, import.meta.url));
  assert.equal(createHash('sha256').update(bytes).digest('hex'),
    '4d1e76c1716b6086524dfcf94ec8141fa9196a78fce5ecffa517e904204304fb');
  const provenance = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/four-bamboo-green.json', import.meta.url), 'utf8'));
  assert.equal(provenance.source, previous.source);
  assert.equal(provenance.sourceSha256, createHash('sha256').update(bytes).digest('hex'));
  assert.deepEqual(provenance.originalCrop, { x: 974, y: 144, width: 438, height: 671 });
  assert.equal(provenance.originalBoardSha256,
    '8aa09c5f197667a94effffd037e506a02064a409444667923e7a46de3d09a450');
});

test('Van Gogh Seven with Irises C is the approved seven bamboo', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  const entry = set.tiles.find(tile => tile.tile === '7s');
  assert.ok(entry);
  assert.equal(entry.candidate, 'Seven C');
  assert.equal(entry.name, 'Sou7');
  assert.equal(entry.source, 'docs/design/van-gogh/studies/14-seven-bamboo-irises-c.webp');
  assert.deepEqual(entry.crop, { x: 0, y: 0, width: 300, height: 400 });
  const source = readFileSync(new URL(`../../${entry.source}`, import.meta.url));
  const sourceHash = createHash('sha256').update(source).digest('hex');
  assert.equal(sourceHash, '68713fe1b285477dd38fd38bb329f59753f02fb263dd76bbe06d72eb4ae5cf4f');
  const png = readFileSync(new URL(`tiles/van-gogh/${entry.png}`, publicRoot));
  assert.equal(png.readUInt32BE(16), 300);
  assert.equal(png.readUInt32BE(20), 400);
  assert.equal(tileImage('7s', 'van-gogh'), 'tiles/van-gogh/approved/Sou7.svg');
  assert.ok(TILE_IMAGE_URLS.includes(tileImage('7s', 'van-gogh')));
  assert.ok(!set.remaining.includes('7s'));
  const provenance = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/seven-bamboo-irises.json', import.meta.url), 'utf8'));
  assert.equal(provenance.source, entry.source);
  assert.equal(provenance.sourceSha256, sourceHash);
  assert.equal(provenance.candidate, entry.candidate);
  assert.equal(provenance.title, 'Seven with Irises');
  assert.deepEqual(provenance.originalCrop, { x: 1043, y: 115, width: 479, height: 793 });
  assert.equal(provenance.originalBoardSha256,
    '4908b6b85b891c064037d783005a0a5f11c78f7d23001c134b4c9fccb1e8bd0c');
  assert.equal(provenance.fullResolutionCropSha256,
    '553840fd892b8e4ffe15528ace354965f7b8910b8c26743aaabb9bf66f8a3825');
});

test('Van Gogh five bamboo uses confirmed Standalone B and preserves the original copper study', () => {
  const set = JSON.parse(readFileSync(new URL('tiles/van-gogh/manifest.json', publicRoot), 'utf8'));
  const entry = set.tiles.find(tile => tile.tile === '5s');
  assert.ok(entry);
  assert.equal(entry.candidate, 'Copper Sunset Standalone B');
  assert.equal(entry.name, 'Sou5');
  assert.equal(entry.source, 'docs/design/van-gogh/studies/38-five-bamboo-standalone-b-approved.svg');
  const previous = set.superseded.find(tile => tile.tile === '5s' && tile.candidate === 'Copper Sunset');
  assert.equal(previous.activeCandidate, 'Copper Sunset Standalone B');
  assert.equal(previous.source, 'docs/design/van-gogh/studies/15-five-bamboo-copper-sunset.webp');
  assert.deepEqual(entry.crop, { x: 0, y: 0, width: 300, height: 400 });
  const source = readFileSync(new URL(`../../${previous.source}`, import.meta.url));
  assert.equal(createHash('sha256').update(source).digest('hex'),
    '16552f26fc7e7090adbc13cf659afcdb9b2549cd1a543441b93eed7d5f742d81');
  const provenance = JSON.parse(readFileSync(new URL('../../docs/design/van-gogh/five-bamboo-copper.json', import.meta.url), 'utf8'));
  assert.equal(provenance.sourceSha256, createHash('sha256').update(source).digest('hex'));
  assert.equal(provenance.originalSha256, '20f7812e84d67802c9768baf28c7a2b7d89fa0e68a2a42783fa655380dca51c0');
  assert.deepEqual(provenance.originalCrop, { x: 0, y: 0, width: 1086, height: 1448 });
  assert.ok(TILE_IMAGE_URLS.includes(tileImage('5s', 'van-gogh')));
  assert.ok(!set.remaining.includes('5s'));
});
