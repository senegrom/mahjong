/** Content-addressed inventory of the actual production output. */
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve, relative, basename } from 'node:path';
import { RUNTIME_FILES } from '../src/lib/model-package.js';
import { NETWORKS } from '../src/lib/model-manifest.js';
import { heldBytes, validateNetwork } from '../src/lib/network-transfer.js';
import { copyRuntimeAssets } from './runtime-assets.mjs';
import { runtimeDirectory, webgpuDirectory } from './copy-runtime.mjs';

async function walk(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  return (await Promise.all(entries.map(entry => entry.isDirectory()
    ? walk(resolve(directory, entry.name)) : resolve(directory, entry.name)))).flat();
}
/** The worker with network-cache.js inlined: only the part of the network
 * transfer it uses, since it never downloads the network itself. */
export async function serviceWorkerTemplate() {
  const [template, shared] = await Promise.all([
    readFile(new URL('../src/offline/service-worker.js', import.meta.url), 'utf8'),
    readFile(new URL('../src/lib/network-cache.js', import.meta.url), 'utf8'),
  ]);
  return template.replace('/* NETWORK_TRANSFER */ null', `(() => {\n${shared.replace(/^export /gm, '')}\nreturn { storageError, hasStoredNetwork, pruneNetworkCache, makeNetworkRoom, dropPiece, verifiedDownload };\n})()`);
}
/** runtime names the folder holding the runtime the page loads. networks are
 * the trained networks the build lists, its default first: the worker
 * reports on the one a page plays and never deletes any of them. */
export async function buildOffline(root, { networks = NETWORKS, runtime } = {}) {
  if (!Array.isArray(networks) || !networks.length) throw new Error('Offline build lists no trained network');
  for (const network of networks) {
    validateNetwork(network);
    if (typeof network.version !== 'string' || !network.version) throw new Error('Offline build lists a trained network without a version');
  }
  if (new Set(networks.map(network => network.version)).size !== networks.length) {
    throw new Error('Offline build lists two trained networks under one version');
  }
  const files = (await walk(root)).filter(file => !['sw.js', 'offline-manifest.json'].includes(basename(file)));
  const entries = await Promise.all(files.sort().map(async file => {
    const data = await readFile(file), url = relative(root, file).split('\\').join('/');
    if (/\.onnx$/i.test(url)) throw new Error('Offline build contains an unsupported network; use the remote model manifest');
    // The WebGPU runtime is never prepared with a group: the worker saves
    // each of its files when a page first fetches it, so a desktop that
    // played on its graphics card once can again offline, and the AI package
    // every player saves stays without its 29.9 MB.
    const group = url.startsWith('ort/') ? 'ai' : url.startsWith('ort-webgpu/') ? 'webgpu' : 'core';
    return { url, hash: createHash('sha256').update(data).digest('hex'), bytes: data.length, group };
  }));
  for (const required of ['index.html', 'tiles/Back.svg', 'tiles/Haku.svg']) {
    if (!entries.some(entry => entry.url === required)) throw new Error(`Offline build is missing ${required}`);
  }
  const hasModel = Boolean(runtime) && RUNTIME_FILES.every(name => entries.some(entry => entry.url === `${runtime}${name}`));
  if (!hasModel) throw new Error('Offline build is missing the AI runtime');
  const networkCacheVersion = 2;
  const version = createHash('sha256').update(JSON.stringify({ entries, networks, networkCacheVersion })).digest('hex').slice(0, 20);
  const unique = [...new Map(entries.map(entry => [entry.hash, entry])).values()];
  const bytes = {
    core: unique.filter(entry => entry.group === 'core').reduce((sum, entry) => sum + entry.bytes, 0),
    runtime: unique.filter(entry => entry.group === 'ai').reduce((sum, entry) => sum + entry.bytes, 0),
    webgpu: unique.filter(entry => entry.group === 'webgpu').reduce((sum, entry) => sum + entry.bytes, 0),
    // A page saves the one network it plays, the default unless its player
    // picked another: what it downloads, packed where the network is.
    network: heldBytes(networks[0]),
  };
  const manifest = { version, hasModel, networkCacheVersion, entries, networks, bytes };
  const template = await serviceWorkerTemplate();
  await writeFile(resolve(root, 'sw.js'), template.replace('/* OFFLINE_CONFIG */ null', JSON.stringify(manifest)));
  await writeFile(resolve(root, 'offline-manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  return manifest;
}
/** `networks`, when given, are listed instead of the manifest's: for a build
 * a browser check makes of its own (packed-network-check.mjs). */
export function offlineBuild({ networks } = {}) {
  let web, output, source;
  return {
    name: 'mahjong-offline', apply: 'build',
    configResolved(config) {
      web = config.root;
      output = resolve(config.root, config.build.outDir);
      source = resolve(config.root, 'public');
    },
    async closeBundle() {
      // The folder vite.config.js gave the page, from the same sources.
      const runtime = await runtimeDirectory(web), webgpu = await webgpuDirectory(web);
      const assets = await copyRuntimeAssets(source, output, runtime, webgpu);
      const { bytes } = await buildOffline(output, { runtime, networks });
      console.log(`Offline bytes: core=${bytes.core}, AI runtime=${bytes.runtime}, WebGPU runtime saved when first used=${bytes.webgpu}, remote network=${bytes.network}; excluded art-workspace bytes=${assets.excludedBytes}`);
    },
  };
}
