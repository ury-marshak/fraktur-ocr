# Multiview layout screen · five February scans

**Retain full-page context; try tiled Heron for review on oversized sheets, PP for supplemental wrap evidence.** Never erase art or exclude OCR based on either. These are fixed L3 center hits, **not** new lines, true recall, paragraph assignments or validated order.

| Scan | L3 | PP full / tiles / union | PP + / − / conflict | Heron full / tiles / union | Heron + / − / conflict |
|---|---:|---:|---:|---:|---:|
|09|176|173 / 167 / 175|2 / 8 / 0|175 / 166 / 175|0 / 9 / 0|
|10|167|115 / 102 / 129|14 / 27 / 10|106 / 106 / 109|3 / 3 / 3|
|19|248|40 / 197 / 197|157 / 0 / 36|1 / 241 / 241|240 / 0 / 240|
|20|286|2 / 57 / 57|55 / 0 / 51|1 / 221 / 221|220 / 0 / 220|
|21|51|30 / 45 / 45|15 / 0 / 9|7 / 26 / 26|19 / 0 / 19|

+ = tile-only hits; − = full-only hits lost if replacing the page; conflict = subset of + also inside image/picture/table in **any** view of that model. Overlap may mean mixed content or broad boxes, not necessarily incorrect labels.

- Sheets 19+20: full → union PP 42→254/534, Heron 2→462/534. All 460 Heron additions intersect full-page art/table but only 45 have simultaneous text and art/table in the **same tile**. A full-page art veto would discard every gain. PP adds only four more centers beyond Heron's union here. Both models together still miss 68/534.
- Wrap set 09+10+21: PP 318→349/394, Heron 288→310/394. Tiles alone drop 35 full PP hits, including 27 on 10. Of 31 PP additions only 12 avoid all art/table overlaps; none of Heron's 22 do.

## Order limits

Of 13 selected M cross-unit seams, PP covers both ends in 5 full views vs 8 in at least one shared tile. Page 19 gains two same-region pairs and two consecutive-region pairs (280→281, 284→285). Page 09 17→33 still has intervening regions. Page 10 52→53 is consecutive on the page but not jointly detected in a tile; 129→130 remains incomplete for both models even pooling views. Heron has **no order** and even groups 19:259→260 together in one tile but separately in another.

For every unordered L3 pair assigned distinct PP regions both on the page and within at least one tile, count once if any such tile reverses page direction: 09 207/4993, 10 240/1428, 19 0/300, 20 no comparable pairs, 21 0/118. On 09 even tile directions disagree for 75/297 pairs comparable in multiple tiles. These correlated pair counts measure instability, not correctness. Don't concatenate tile ranks. Test suggested links against independent successor and stop labels, including cross-tile negatives.

## Reproduce locally

From repo root with frozen `tmp/phase-m/page*/{scan.jpg,reading.json}` and `tmp/flow/{pp,heron}.json` from `experiments/flow/README.md`:

```bash
bash experiments/multiview/run.sh score           # existing tiles, no inference
# Fresh run only (rewrites this experiment's outputs):
bash experiments/multiview/run.sh pp heron score
```

Uses the same sibling environment and uv Python as flow (`HISTORICAL_PAGES` overrides sibling location), offline Core ML GPU, PP-DocLayoutV3 .35 polygons and Heron .40 rectangles. Serial models, batch one, two-thread CPU settings, Pillow guards intact plus JPEG/dimension cap before decode. Split sheets into 4×3 cells and others 2×2, extend each side by 1/6 cell clipped to page. Tile-local coordinates, row-major windows. Highest-score text-like region per center per view, excluding image/picture/table; deduplicate by L3 ID, not region fusion. PP adjacency uses all sorted detections including art. `tmp/multiview/{pp,heron}NN.json` contains windows and predictions; `tmp/multiview/score.json` has IDs, conflicts, seam votes and pair counts. Checked all ten full counts against `tmp/flow/results.json` and union arithmetic. Local Surya Fast Layout weights exist but no matching installed Surya/RF-DETR runner found in sibling environments; skipped rather than adding dependencies or porting weights.
