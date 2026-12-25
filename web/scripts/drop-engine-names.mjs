/** Takes the names of the engine's functions out of the built module: 241 KB,
 * 28 KB as it is sent, that every first visit waited for and only a stack
 * trace shows. `npm run wasm` runs it after wasm-pack. The other sections
 * stay, the one that says what the module needs of a browser among them. */
import { readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/** A WebAssembly module without its "name" section. */
export function withoutNames(bytes) {
  const kept = [bytes.subarray(0, 8)];
  let at = 8;
  // A length in the format's LEB128, seven bits a byte, the lowest first.
  const length = () => {
    let value = 0, shift = 0, byte;
    do { byte = bytes[at++]; value += (byte & 127) * 2 ** shift; shift += 7; } while (byte & 128);
    return value;
  };
  while (at < bytes.length) {
    const from = at, custom = bytes[at++] === 0, size = length(), end = at + size;
    const title = custom ? length() : 0;
    if (!custom || Buffer.from(bytes.subarray(at, at + title)).toString() !== 'name') kept.push(bytes.subarray(from, end));
    at = end;
  }
  return Buffer.concat(kept);
}

// Started, not imported. Node says where a module really lies, and the path it
// was started by as it was typed, which may lead through a link.
if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const file = fileURLToPath(new URL('../src/wasm/riichi_bg.wasm', import.meta.url));
  const built = readFileSync(file), sent = withoutNames(built);
  if (!WebAssembly.validate(sent)) throw new Error('The engine without its names is no valid module');
  writeFileSync(file, sent);
  console.log(`engine: ${built.length} bytes, ${sent.length} without its function names`);
}
