/** Cache Storage in memory, for the page's modules and the service worker to
 * share as they share the browser's: entries by address, in caches by name.
 * `room` is what it takes in all, in bytes of the bodies: a write that does
 * not fit beside what is there, the entry it would replace included, is
 * refused as Chrome refuses it, and `writing()`, where given, is how long a
 * write takes. An entry deleted while an answer of it is about, its body
 * neither read nor cancelled, still takes its room, as in Chrome, where that
 * lasts until the answer is collected. `used()` is what it holds, and
 * `held(name)` the addresses of one cache. */
export function cacheStorage({ room = Infinity, writing = () => {} } = {}) {
  const stores = new Map(), address = request => String(request.url ?? request), gone = new Set();
  const storage = { room, refusals: 0,
    used: () => [...stores.values()].flatMap(entries => [...entries.values()]).concat([...gone].filter(entry => entry.about)).reduce((sum, { bytes }) => sum + bytes.length, 0),
    held: name => [...(stores.get(name)?.keys() ?? [])],
    async open(name) {
      if (!stores.has(name)) stores.set(name, new Map());
      const entries = stores.get(name), answer = entry => {
        entry.about++;
        return new Response(new ReadableStream({ pull(controller) { if (entry.bytes.length) controller.enqueue(entry.bytes.slice()); controller.close(); entry.about--; },
          cancel() { entry.about--; } }, { highWaterMark: 0 }), { headers: entry.headers });
      };
      return {
        async match(request) { const entry = entries.get(address(request)); return entry && answer(entry); },
        async put(request, response) {
          const bytes = new Uint8Array(await response.arrayBuffer());
          await writing();
          if (storage.used() + bytes.length > storage.room) { storage.refusals++; throw new DOMException('Quota exceeded.', 'QuotaExceededError'); }
          entries.set(address(request), { bytes, headers: [...response.headers], about: 0 });
        },
        async delete(request) { gone.add(entries.get(address(request)) ?? {}); return entries.delete(address(request)); },
        async keys() { return [...entries.keys()].map(url => new Request(url)); },
      };
    } };
  return storage;
}
