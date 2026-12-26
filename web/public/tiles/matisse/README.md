# Matisse mahjong tile studies

A complete set of 34 tile faces inspired by Henri Matisse's cut-paper designs and the mass vestments for the Chapelle du Rosaire. The artwork was generated and refined with Carl in ChatGPT on 7–8 September 2026, and comes under the project's licence, the GNU AGPL ([LICENSE.md](../LICENSE.md)).

Each face's approved pixels are a lossless crop of its study, kept as `approved/<Name>.png` and not published. The playable `approved/<Name>.svg` carries that crop scaled to the box the face draws it in, about 306 × 408 pixels, as a quality-90 WebP (`web/scripts/face_raster.py`): the game draws a face at most 60 CSS pixels wide, and a full-size crop cost about 2 MB a face to send. The [manifest](manifest.json) records the digest of each crop (`pngSha256`) and of each face as it ships (`svgSha256`).

## Approved faces

| File | Tile | Selected treatment |
| --- | --- | --- |
| [Pin1.svg](approved/Pin1.svg) | 1 dot | Rim-free B: black disk and ivory rosette on edge-to-edge golden yellow |
| [Pin2.svg](approved/Pin2.svg) | 2 disks | B: yellow and magenta rosettes with contrasting petals on ultramarine |
| [Pin3.svg](approved/Pin3.svg) | 3 disks | C: apricot, mint and carmine rosettes in a loose S on deep purple |
| [Pin4.svg](approved/Pin4.svg) | 4 disks | Éclipse A: four irregular ultramarine rings with vermilion wedges on warm ivory |
| [Pin5.svg](approved/Pin5.svg) | 5 disks | Five Suns: varied cobalt, vermilion, raspberry and mint cut-outs on full-face sunflower yellow |
| [Pin6.svg](approved/Pin6.svg) | 6 disks | C: six coral, chartreuse and orange rosettes with broad open cuts on forest green |
| [Pin7.svg](approved/Pin7.svg) | 7 disks | Ivory Garden A: seven blue, vermilion and green rosettes in a loose 2-3-2 arrangement on ivory |
| [Pin8.svg](approved/Pin8.svg) | 8 disks | Cut & Swap C: eight indigo and chartreuse disks across a sweeping divided field, with coral inserts |
| [Pin9.svg](approved/Pin9.svg) | 9 disks | Red Rhythm C: eight lemon-yellow, ivory and mint disks around a larger cobalt disk with a curling mint frond on vermilion |
| [Sou2.svg](approved/Sou2.svg) | 2 bamboo | Cut & Swap C: two mint and forest-green bamboo cut-outs across a sweeping divided green field |
| [Sou3.svg](approved/Sou3.svg) | 3 bamboo | Chapel Windows B: three deep-forest bamboo silhouettes cut through a flowing mint-green field on emerald |
| [Sou4.svg](approved/Sou4.svg) | 4 bamboo | Chapel B: four pale-green sculptural cut-outs on deep forest green |
| [Sou5.svg](approved/Sou5.svg) | 5 bamboo | Cut & Swap C: two mint and two forest-green bamboo cut-outs across a sweeping divided green field, with a vermilion fifth stalk |
| [Sou6.svg](approved/Sou6.svg) | 6 bamboo | Green Carnival D: six distinct abstract green cut-outs dance around an open centre on deep forest green |
| [Sou7.svg](approved/Sou7.svg) | 7 bamboo | Leap A: one coral and six green forms leaping and curling across edge-to-edge electric blue |
| [Sou8.svg](approved/Sou8.svg) | 8 bamboo | Wild Growth C: eight mint and dark-forest fronds bursting around an open centre on emerald |
| [Sou9.svg](approved/Sou9.svg) | 9 bamboo | Emerald surround: three triads of green, ivory and yellow ribbons on wavy ultramarine, with emerald to every outer edge |
| [Ton.svg](approved/Ton.svg) | East wind | Chapel Stencil C: sculptural deep-forest-green 東 with an ivory crossbar on coral pink |
| [Nan.svg](approved/Nan.svg) | South wind | Paper Window D: vermilion 南 through a lemon-yellow chasuble, with a blush-pink corner on vermilion |
| [Shaa.svg](approved/Shaa.svg) | West wind | Cut-out C: ivory 西 and a cobalt-blue top stroke on vermilion |
| [Pei.svg](approved/Pei.svg) | North wind | Ribbon Dance B: lemon and coral-pink 北 with a mint accent on ultramarine |
| [Chun.svg](approved/Chun.svg) | Red dragon | Chapel Flame C: pale-pink enclosure and a sweeping lemon-yellow ribbon form 中 on vermilion |
| [Sou1.svg](approved/Sou1.svg) | 1 bamboo | Carnival C: pink bird with a vermilion wing, curling purple tail and yellow accents on green |
| [Hatsu.svg](approved/Hatsu.svg) | Green dragon | Chapel B: forest-green 發 cut through an organic mint-green silhouette, with an emerald accent on forest green |
| [Man1.svg](approved/Man1.svg) | 1 characters | Dance B: sweeping yellow 一 and sculptural vermilion 萬 on deep purple |
| [Man2.svg](approved/Man2.svg) | 2 characters | Jazz Dance: coral 萬 over cobalt, yellow and ivory 二, with a magenta accent on deep purple |
| [Man3.svg](approved/Man3.svg) | 3 characters | Jazz A: yellow, ivory and pink 三 above a vermilion-and-pink 萬 with an oversized kicking stroke |
| [Man4.svg](approved/Man4.svg) | 4 characters | Interlock C: ivory-white 四 with yellow upright inner strokes and a sweeping pink 萬 on deep purple |
| [Man5.svg](approved/Man5.svg) | 5 characters | Dance: mint and vermilion 五, yellow 萬 and a cobalt crescent on deep purple |
| [Man6.svg](approved/Man6.svg) | 6 characters | Chasuble: purple 六 cut through yellow, with vermilion 萬 and teal offcuts |
| [Man7.svg](approved/Man7.svg) | 7 characters | Rim-free Cut-out C: pink 萬, oversized pale-yellow 七 and a red accent on edge-to-edge deep purple |
| [Man8.svg](approved/Man8.svg) | 8 characters | Open wings D: sweeping yellow and coral 八 below ivory 萬, with cobalt on edge-to-edge deep purple |
| [Man9.svg](approved/Man9.svg) | 9 characters | Jazz: fragmented coral 九 over cobalt, ivory 萬 and a yellow wedge on deep purple |
| [Haku.svg](approved/Haku.svg) | White dragon | Tidal A: irregular cobalt-blue surround to every edge, with a quiet ivory dragon and matching silver dora reveal |

## In the game

Choose **Options → Tile face → Matisse**. All 34 approved faces, including every character, bamboo, disk, wind and dragon, appear throughout the game: hands, discards, melds, indicators, waits, reviews and scoring. Every tile type now has approved artwork. Face-down tiles retain the shared back. The selection is saved on this device, and both sets are available offline after preparation completes.

White dragon uses the quiet and [lit](approved/Haku-foil.svg) **Tidal A** exports. When it is dora, the matching silver state appears beneath the moving shine. Both use the same full 1086 × 1448 canvas and crop, so the irregular cobalt border and dragon remain aligned. The approved quiet artwork is preserved exactly in `white-dragon-a-tidal-approved.png`; its silver counterpart is `white-dragon-a-tidal-silver.png`.

## Next design directions

The 7 bamboo tile uses **Leap A**, the explicitly selected blue-background candidate, from `seven-bamboo-a-leap-approved.png`: one coral and six green cut-paper silhouettes leap and curl across electric blue. All seven forms remain separate and countable. The complete flat 1086 × 1448 source is exported losslessly, with colour reaching all four edges and corners, no white rim, and the shared 3:4 face, bleed and rounded clipping. The earlier yellow Cut-out C study remains in `09-seven-bamboo-approved.png` as a design reference.

The rim-free 1 disk and 7 characters revisions use `one-disk-rimless-approved.png` and `seven-characters-rimless-approved.png`. Golden yellow and deep purple now reach every edge without ivory rims, photographed bevels or surrounding shadows. Each complete 1086 × 1448 source is preserved at native resolution and uses the shared 3:4 face, bleed and rounded clipping. The former source studies remain available in the same directory.

The 5 disks tile uses **Five Suns** from `five-disks-five-suns-approved.png`: five distinct cobalt, vermilion, raspberry and mint cut-paper disks surround an oversized centre on sunflower yellow. Hooked petals, a pinwheel, leaf forms and a crescent give each disk its own character. Yellow reaches every edge, with no ivory rim, bevel or shadow. The full approved 1086 × 1448 artwork is exported losslessly using the shared 3:4 face, bleed and rounded clipping. The earlier black-and-ivory full-bleed version and original rimmed study remain as design references.

The 8 disks tile uses **Cut & Swap C** from `eight-disks-c-approved.png`: eight indigo and chartreuse disks in four pairs exchange colours across a sweeping divided field, with two coral accents inside the disks. The lossless export preserves all eight complete symbols and excludes the study label and surrounding board. It uses the shared 3:4 face, bleed and rounded clipping and completes the disk suit.

Red dragon uses **Chapel Flame C** from `red-dragon-c-chapel-flame-approved.png`: a pale-pink sculptural enclosure and a long, sweeping lemon-yellow central ribbon form 中 on a vermilion field. The two open counters preserve the character's identity. The lossless crop preserves the selected artwork, excludes the candidate label and surrounding board, and uses the shared 3:4 face, bleed and rounded clipping. It replaces the earlier red-on-pink direction B.

The green dragon uses **Chapel B** from `green-dragon-b-chapel-approved.png`: forest-green 發 cut through an organic mint-green silhouette, with an emerald accent on a forest-green field. All parts of the visible face stay in shades of green, preserving the All Green palette. The lossless crop keeps the selected artwork exactly, excludes the study caption and surrounding board, and uses the shared 3:4 face, bleed and rounded clipping. It replaces the original ivory-on-emerald design, whose source remains in `05-characters-bird-green-dragon.png`.

The 4 characters tile uses **Interlock C** from `four-characters-c-ivory-approved.png`, with the requested red section of the outer 四 stroke changed to matching ivory-white. The two upright interior strokes remain yellow, and the sweeping 萬 remains pink on deep purple. The complete flat 1086 × 1448 artwork is exported without cropping its motifs or changing its pixels, using the shared 3:4 face, bleed and rounded clipping.

The 6 disks tile uses **C** from `six-disks-c-approved.png`: six coral, chartreuse and orange rosettes in three loose pairs on forest green. The broad open cuts and contrasting centres preserve six distinct disks. The lossless export keeps the selected source pixels, excludes the study label and surround, and uses the shared 3:4 face, bleed and rounded clipping.

South wind uses **Paper Window D** from `south-wind-d-paper-window-approved.png`: vermilion 南 appears as negative space through a sweeping lemon-yellow chasuble, with a blush-pink shape at the lower left on a vermilion field. Both interior horizontal bars remain clear. The lossless crop preserves the selected source pixels and excludes the presentation label and surrounding board, with the shared 3:4 face, bleed and rounded clipping removing any inset rim. It replaces Sirocco A; both `south-wind-a-sirocco-approved.png` and the earlier `south-wind-c-approved.png` remain as design references.

North wind uses **Ribbon Dance B** from the corrected board `north-wind-b-approved.png`: lemon and coral-pink 北 with a mint accent on ultramarine. The complete character includes its diagonal right-hand arm. The crop preserves the approved source pixels, excludes the study label and surround, and uses the shared 3:4 face, bleed and rounded clipping.

The 4 disks tile uses **Éclipse A** from `four-disks-a-eclipse-approved.png`: four irregular ultramarine rings with vermilion wedges on warm ivory, arranged in an asymmetric cut-paper dance. It replaces the earlier turquoise C design, whose source remains in `four-disks-c-approved.png`. The export preserves the newly selected source pixels and excludes the study label and board, using the shared 3:4 face, bleed and rounded clipping.

The 3 disks tile uses **C** from `three-disks-c-approved.png`: three separate apricot, mint and carmine rosettes on deep purple. It replaces the earlier ivory design, whose source remains in `03-dots-and-bamboo.png`. The export excludes the study label and surrounding board and uses the shared 3:4 face, bleed and rounded clipping.

The 7 disks tile uses **Ivory Garden A** from `seven-disks-a-approved.png`: seven blue, vermilion and green rosettes with contrasting centres, arranged in a loose 2-3-2 dance on ivory. The crop contains exactly seven complete rosettes and excludes the study label and surround. It preserves the approved artwork and uses the shared 3:4 face, bleed and rounded clipping.

The 9 disks tile uses **Red Rhythm C** from `nine-disks-c-red-rhythm-approved.png`: eight smaller lemon-yellow, ivory and mint disks with varied botanical, spiral and lobed cut-outs encircle a larger cobalt-blue disk with a curling mint frond on vermilion. The complete approved 1086 × 1448 artwork is preserved losslessly; all nine disks remain complete and distinct, and vermilion reaches every edge without an ivory rim or physical bevel. It uses the shared 3:4 face, bleed and rounded clipping. The previous Orbit B source remains in `nine-disks-b-approved.png` as a design reference.

The 1 bamboo tile uses **Carnival C** from `one-bamboo-c-green-background-approved.png`: one dancing pink bird with an oversized vermilion wing, curling purple tail and yellow accents on green. At Carl's request, the former red background and green wing colours have exchanged places; the bird's composition and other colours are retained. The lossless crop preserves the revised source pixels and excludes the presentation label and surrounding board. It uses the shared 3:4 face, bleed and rounded clipping. The previous colour arrangement remains in `one-bamboo-c-carnival-approved.png`, and the earlier blue-and-green bird remains in `05-characters-bird-green-dragon.png` as a design reference.

The 2 bamboo tile uses **Cut & Swap C** from `two-bamboo-c-cut-and-swap-approved.png`: two jointed mint and forest-green bamboo cut-outs exchange foreground and background colours across a sweeping divided green field. Both complete forms remain distinct, and every visible part of the face stays green for All Green. The lossless crop preserves the exact selected artwork, excludes the presentation label and surrounding board, and uses the shared 3:4 face, bleed and rounded clipping with no inset rim. It replaces the earlier Dance B design, whose source remains in `08-two-bamboo-approved.png`.

The 3 bamboo tile uses **Chapel Windows B** from `three-bamboo-b-chapel-windows-approved.png`: three deep-forest bamboo silhouettes, one above two, cut through a flowing mint-green field on emerald. All artwork stays green for All Green. The exact selected 1086 × 1448 artwork is preserved in full, with colour reaching every edge and no ivory rim, bevel or shadow. The lossless export uses the shared 3:4 face, bleed and rounded clipping. It replaces Chasuble B; the earlier `three-bamboo-rimless-approved.png` and original `three-bamboo-original-b-approved.jpg` remain as design history.

The 4 bamboo tile uses **Chapel B** from `four-bamboo-b-approved.png`: four pale-green sculptural cut-outs on a deep forest-green field. The lossless crop contains only the flat artwork, preserving the all-green palette. It uses the same 3:4 face, bleed and rounded clipping as the other approved tiles.

The 5 bamboo tile uses **Cut & Swap C** from `five-bamboo-c-cut-and-swap-approved.png`: two mint and two forest-green bamboo cut-outs exchange foreground and background colours across a sweeping divided green field, with a sinuous vermilion fifth stalk. All five plants remain separate and countable. The exact approved 1086 × 1448 source is exported losslessly, with green reaching every edge and corner and no ivory rim. It uses the shared 3:4 face, bleed and rounded clipping. The former Fan C study remains in `09-five-bamboo-approved.png` as a design reference.

The 6 bamboo tile uses **Green Carnival D** from `six-bamboo-d-green-carnival-approved.png`: six distinct abstract cut-paper silhouettes dance around an open centre on deep forest green. The selected source is the final crisp version with the glow removed. All artwork stays green for All Green. The lossless 3:4 crop preserves the six complete shapes and excludes the presentation label and surrounding board, using the shared full-face fitting, corner radius and bleed. It replaces the earlier staggered-pair C design, whose source remains in `six-bamboo-c-approved.png`.

The 8 bamboo tile uses **Wild Growth C** from `eight-bamboo-c-wild-growth-approved.png`: eight separate jointed fronds, four mint and four dark forest, burst around an open centre on emerald green. The varied scale and all-green artwork preserve the tile count and All Green palette. The lossless crop preserves the selected source pixels, excludes the study label and surround, and uses the shared 3:4 face, 26-unit corners and 1% bleed. It replaces the earlier fan design, which remains in `03-dots-and-bamboo.png`.

The 9 bamboo tile uses **Emerald surround**, the explicitly selected green-border revision, from `nine-bamboo-emerald-surround-approved.png`. Nine green, ivory and yellow jointed ribbons remain in three staggered groups on the wavy ultramarine field. Emerald replaces the former ivory surround and reaches every outer edge and corner, with no physical rim or bevel. The complete approved 1090 × 1443 source is exported losslessly at native resolution and fitted to the shared 3:4 face, 26-unit corners and 1% bleed. The earlier Vestment B source remains in `nine-bamboo-b-approved.png` as a design reference.

The 1 characters tile uses the approved **Dance B rimless revision** from `one-characters-b-rimless-approved.png`: a sweeping yellow 一 and large vermilion 萬 on deep purple. The purple background extends to every edge in place of the old ivory rim. The complete flat 1086 × 1448 source is exported losslessly using the shared full-face fit, bleed and rounded clipping. The earlier study is retained as design history.

The 7 characters tile uses the approved rim-free **Cut-out C** from `seven-characters-rimless-approved.png`, with pink 萬, sweeping pale-yellow 七 and its red accent on uninterrupted deep purple. The original study remains in `06-character-compositions.png`. Continue varying the scale and placement of the number and 萬 for future character tiles.

The 2 characters tile uses the approved **Jazz Dance** revision from `two-characters-jazz-dance-approved.png`: vivid coral-vermilion 萬 interlocks with a cobalt sweep and a small magenta accent, above separate yellow and ivory strokes forming 二. Deep purple extends to every edge. The full flat 1086 × 1448 source is exported losslessly with the shared full-face fit, bleed and rounded clipping. The earlier Dance B study is retained as design history.

The 3 characters tile uses the approved **Jazz A rim-free revision** from `three-characters-a-jazz-rimless-approved.png`: three separate yellow, ivory and pink strokes form 三 above a vermilion-and-pink 萬 with a large kicking stroke. Deep purple reaches every edge, removing the former ivory rim and physical bevel while retaining the colourful composition. The complete flat 1086 × 1448 source is exported losslessly with the shared 3:4 face, bleed and rounded clipping. The earlier rimmed study remains as design history.

The 5 characters tile uses **Dance** from `five-characters-dance-approved.png`: mint and vermilion strokes form 五 above a yellow 萬, with a cobalt crescent on deep purple. The 6 characters tile uses **Chasuble** from `six-characters-chasuble-approved.png`: four purple openings form 六 through a yellow cut-paper silhouette, with vermilion 萬 and teal offcuts. Both complete 1086 × 1448 flat sources are preserved with the shared 3:4 face, bleed and rounded clipping.

The 8 characters tile uses **Open wings D** from `eight-characters-d-open-wings-approved.png`: two separate sweeping yellow and coral strokes form 八 beneath ivory 萬, with a broad cobalt cut-paper field on deep purple. The exact approved candidate is preserved as a complete 1086 × 1448 flat source, using the shared 3:4 face, bleed and rounded clipping with no inset rim. It replaces the final placeholder and completes the full set.

The 9 characters tile uses **Jazz** from `nine-characters-jazz-approved.png`: the exact sixth alternative selected by Carl, with fragmented coral 九 on a tilted cobalt shape, ivory 萬 at lower left and a yellow wedge on deep purple. The complete 1086 × 1448 flat source is exported losslessly, with the shared 3:4 face, bleed and rounded clipping. The later seventh alternative is not the selected artwork. See the [approved design notes](../../../../docs/design/matisse/character-directions.md).

East uses **Chapel Stencil C** from the second, bolder board `east-wind-c-chapel-stencil-approved.png`: a broad deep-forest-green 東 with four coral-pink cut-out windows and an ivory upper crossbar on coral pink. The lossless crop preserves the selected source pixels while excluding the study label and surrounding board. It uses the shared 3:4 face, bleed and rounded clipping with no inset border. The earlier Ribbon B remains in `04-wind-calligraphy.png` as a historical reference.

West uses **Cut-out C** from `west-wind-c-approved.png`: ivory 西 with a cobalt-blue top stroke on a full vermilion field. The lossless export uses the same 3:4 face, bleed and rounded clipping as the other tiles, with no inset border. Keep the flowing black calligraphy of East A available for another tile.

White dragon uses **Tidal A** from `white-dragon-a-tidal-approved.png`: cobalt blue fills the entire outer edge, while its loose asymmetric inner contour surrounds a quiet ivory ribbon dragon. The full flat artwork is exported losslessly with the shared 3:4 face, bleed and rounded clipping. `white-dragon-a-tidal-silver.png` provides the matching pale pearly silver dora state at the same dimensions and crop. The previous Dance B pair remains in `white-dragon-b-dance-approved.png`, and the earlier C/C1 blend in `07-white-dragon-approved.png`, as historical references.

## Preview and exports

Open [preview.html](preview.html) locally, or visit `/tiles/matisse/preview.html` when running the web project. It loads the approved SVG assets beside the page and includes a CSS-pixel hand preview at 390 or 844 pixels wide. The sample hand is for visual comparison only.

Every face has a lossless PNG crop at its native resolution and a self-contained SVG wrapper on the game's 300 × 400 canvas. The SVGs contain raster artwork; they are not vector redrawings. The preview uses those same SVG files, keeping its HTML compact as the set grows. The study tile is fitted to the full 3:4 face with no ivory side padding. A 1% bleed hides the study's outside backdrop, and approved faces and the foil overlay share 26-unit rounded corners. The raw PNGs and approved motifs remain unchanged. These exports cover the full tile set.

A crop that is not 3:4 is not stretched to the face. Nine of them (3p, 4p, 6p, 7p, 2s, 4s, East, West and the red dragon) were more than 2% out of shape until October 2026; each now has a fit in the exporter that crops the picture a little further, keeping its proportions to within 2% and centring the cut unless that would clip a counted object or character. Where the shared bleed would hide content, the fit narrows it to the one pixel that still hides the study's edge. Two faces keep more than 2%, and no face keeps more than 4%: 3 disks, whose rosettes span 92% of the width, is squeezed by 3.8% to show them whole, and the red dragon, whose ribbon runs through 96% of the height, is stretched by 4%, so the ribbon's two rounded tips are trimmed slightly where they meet the top and bottom edges. Only the SVG's picture box changes; the PNG crops are untouched.

The game clips the face and foil together and draws one outer shadow. Hint rings follow that same outline, including small and rotated tiles, so the artwork cannot sit inside a second tile-shaped frame. The manifest's `facePresentation` field records the shared radius, bleed and fitting rule, and a tile's `fit` records how a crop that is not 3:4 is placed instead.

[manifest.json](manifest.json) records tile IDs, approval status, source paths, SHA-256 hashes and exact crop rectangles. The original boards are in [docs/design/matisse/studies](../../../../docs/design/matisse/studies). They preserve the earlier East studies and the new bolder alternatives; only Chapel Stencil C from the second board is the current approved East face. The earlier regular-grid bamboo in the five-dot board is superseded by the fan design.

To reproduce the exports, install Node.js, ImageMagick (`convert`) and Python with Pillow (set `PYTHON` to the interpreter where it is not `python` on Windows or `python3` elsewhere), then run from the repository root:

```sh
node web/scripts/export-matisse-tiles.mjs
```

The script performs lossless rectangular extraction, canvas wrapping and preview generation. The 34 approved designs are taken directly from the selected source pixels. It also generates the approved tile list used by the game, which writes out the name of any tile without approved artwork, so no placeholder picture is made. If a tile's approval status changes, the script removes its obsolete export.
