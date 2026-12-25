import { tick } from 'svelte';

/** Keeps `node` where it is on the screen through the change about to be
 * drawn: what comes or goes above it would move it under the player's finger.
 * Safari before 27 has no scroll anchoring, and no browser holds a list still
 * that grows over its own buttons, so the page is scrolled by as far as the
 * node was moved in it, alike in every browser. The node is measured in the
 * page, not on the screen: a page that gets shorter is scrolled back by the
 * browser. Of two nodes held for one change the last one stays, so hold what
 * was pressed, before the change is made; two that it moves alike, as a
 * palette and the details around it, may both be held.
 * Let go is a node that goes with the change, and one wholly below the screen:
 * what is looked at stands above it, and has not moved. What is brought into
 * view on purpose after the change (land, a refusal) comes later, and stands. */
export async function holdStill(node) {
  if (!node || node.getBoundingClientRect().top >= window.innerHeight) return;
  const place = () => node.getBoundingClientRect().top + window.scrollY;
  const scrolled = window.scrollY, was = place();
  await tick();
  if (!node.isConnected) return;
  const moved = place() - was;
  if (Math.abs(moved) >= 0.5) window.scrollTo({ top: scrolled + moved, behavior: 'instant' });
}
