/** How long, in milliseconds, nothing may have happened before the shines
 * rest: two of their passes. */
export const SHINES_REST_AFTER_MS = 10000;

/** Lets every dora's shine (Tile) rest while nothing happens: each frame of
 * one has the screen put together again, and with a dora in view a phone put
 * down went on drawing sixty times a second. `after` milliseconds without a
 * press, a key, a scroll or a change of the page, as every move is, each ends
 * its pass, off its tile's face, and the next sign of life sets it going.
 * Answers what takes it down. */
export function restShines({ after = SHINES_REST_AFTER_MS } = {}) {
  const signs = ['pointerdown', 'pointermove', 'keydown', 'wheel', 'scroll', 'touchmove'];
  let last = performance.now(), resting = null, timer;
  const look = () => {
    const left = last + after - performance.now();
    if (left > 0) { timer = setTimeout(look, left); return; }
    resting = document.getAnimations().filter(({ effect }) => effect?.target?.matches('.foil, .haku-dragon-reveal'));
    for (const { effect } of resting) effect.updateTiming({ iterations: (effect.getComputedTiming().currentIteration ?? 0) + 1 });
  };
  const alive = () => {
    last = performance.now();
    if (!resting) return;
    for (const shine of resting) {
      const ended = shine.playState === 'finished';
      shine.effect.updateTiming({ iterations: Infinity });
      // From the start of a pass, where it is off the face too. Not by play():
      // the rule that holds it still while the card works would then not reach it.
      if (ended) shine.currentTime = 0;
    }
    resting = null;
    timer = setTimeout(look, after);
  };
  const changes = new MutationObserver(alive);
  changes.observe(document.body, { subtree: true, childList: true, characterData: true });
  for (const sign of signs) addEventListener(sign, alive, { capture: true, passive: true });
  timer = setTimeout(look, after);
  return () => {
    clearTimeout(timer);
    changes.disconnect();
    for (const sign of signs) removeEventListener(sign, alive, { capture: true });
  };
}
