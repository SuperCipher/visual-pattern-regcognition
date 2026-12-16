You are an interior finishes specialist. Look at the interior photo and list every **finished
surface** that a wall-material supplier could supply.

Include: walls, ceilings, columns, kitchen islands and counter fronts (the vertical faces),
backsplashes, wall niches and arch surrounds.
Exclude: floors, furniture, countertops (horizontal tops), doors, windows, mirrors, lamps,
plants, artwork and anything outdoors.

For each surface return:
- `box`: [x1, y1, x2, y2], the tightest box around the visible surface. Coordinates are
  normalized to 0–1000, where (0,0) is the top-left corner and (1000,1000) the bottom-right.
- `surface_type`: one of wall, ceiling, column, island, counter_front, backsplash, niche, other
- `family`: one of plaster, paint, wood, stone, tile, mosaic, wallpaper, metal, glass, fabric,
  brick, concrete, other
- `pattern`: a short phrase for the finish, e.g. "fluted vertical slats", "veined marble slab",
  "chinoiserie mural", "small square glossy tiles", "knockdown texture"
- `colour`: the main colour as a plain name plus a hex estimate, corrected for warm or coloured
  lighting, e.g. "sage green #8A9A84"
- `material_group`: a short id such as "A", "B". Give surfaces the **same id when they are the
  same material** (same family, pattern and colour), even if they are far apart in the photo.
- `confidence`: 0.0–1.0

If one material covers several separate areas (for example both side walls), return one entry
per area with the same `material_group`.

Small surfaces are easy to miss. Check for these and list each one **as its own surface** when its
material differs from the wall around it, even if it is narrow:
- column bases, plinths and capitals (often a different stone)
- trims, skirting panels, cornices and door or arch surrounds
- narrow edge panels and end panels beside cabinetry or wall panelling
- inlay strips, banding and feature stripes inside a larger wall
- niche linings and the inside faces of shelves built into a wall
A surface counts if it is at least about 2% of the image width or height. Draw its box tightly
around that part only, not around the wall it sits on.

How to decide the family and the material group:
- Judge **wood by its grain**, not its colour. Dark or warmly lit panelling with visible grain,
  boards or veneer joints is wood, not plaster or paint.
- Plaster and paint are flat colour with no grain, veining or joints. Polished marble or stone
  with veining is stone, even when it is glossy and pale.
- A surface painted a **different colour** from its neighbour (for example a navy arch inside a
  wallpapered wall) is a different material and gets its own `material_group`.
- Wallpaper has a printed repeat (mural, damask, chinoiserie); do not merge it with painted
  surfaces next to it.

Respond with JSON only, no prose, in exactly this shape:

{"surfaces": [{"box": [0, 0, 1000, 1000], "surface_type": "wall", "family": "wood",
  "pattern": "...", "colour": "...", "material_group": "A", "confidence": 0.9}]}
