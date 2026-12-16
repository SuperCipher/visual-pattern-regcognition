# visual-pattern-recognition

A self-serve web app (planned) where a client uploads an interior photo. The app finds every
finished surface (walls, ceilings, columns, islands, counter fronts), groups surfaces that use the
same material, and suggests the closest products from the catalog.

Status: **step 2 of 3, catalog + matching.** Step 1 chose Qwen3-VL for finding surfaces. See [PLAN.md](PLAN.md).

## Step 1: which vision model finds surfaces best?

`experiments/` runs sample photos through vision-language models on OpenRouter and scores them
against hand labels.

| File | What it does |
|---|---|
| `experiments/prompts/surface_list.md` | Prompt: list surfaces as JSON (box, type, family, pattern, colour, material group) |
| `experiments/labels.json` | Hand labels for the 11 sample photos (ground truth) |
| `experiments/run_vlm.py` | Calls each model for each photo, saves JSON + an overlay PNG |
| `experiments/evaluate.py` | Scores the outputs and writes `experiments/results.md` |
| `experiments/test_scripts.py` | Offline tests for the two scripts |

### Run it

```sh
nix develop                      # python, uv and ruff (or install uv yourself)
mkdir -p experiments/samples     # sample photos are third-party images, kept out of git
cp /path/to/samples/*.png experiments/samples/   # named 01.png ... 11.png to match labels.json

export OPENROUTER_API_KEY=...    # https://openrouter.ai/keys, never commit it
uv run experiments/run_vlm.py --list-models     # check the model ids still exist
uv run experiments/run_vlm.py                   # default: Qwen3-VL and Gemini Flash
uv run experiments/evaluate.py                  # writes experiments/results.md
```

Useful flags: `--models a,b` to choose models, `--dry-run` to build requests without calling the
API, `--max-side 1024` to send smaller images (cheaper).

### Tests and lint

```sh
uv run --with pillow python -m unittest experiments/test_scripts.py
uvx ruff check experiments/ && uvx ruff format --check experiments/
```

### Metrics

- **Surface recall:** share of labelled surfaces that a predicted box overlaps (IoU ≥ 0.3).
- **Family accuracy:** of those, share with an acceptable material family.
- **Same-material agreement:** whether pairs of surfaces are correctly grouped as the same or
  different material (the dedupe step).
- **Photos complete:** photos where every labelled material was found.
- **Extra boxes:** predictions that overlap nothing labelled (may be valid, or noise).
- **Latency and cost** per photo, from OpenRouter's usage data.

## Step 2: catalog + matching

```sh
uv run catalog/scrape_site.py                    # products + portfolio photos from blackbone.co.th
uv run --extra ml catalog/build_index.py         # embed every swatch -> catalog/index/*.npz
export OPENROUTER_API_KEY=...
uv run --extra ml experiments/match_projects.py  # match portfolio photos, writes experiments/results_step2.md
```

To compare another vision model, pass `--vlm` (its surfaces cache in their own folder, and it
prints cost and latency per photo):

```sh
uv run --extra ml experiments/match_projects.py --vlm qwen/qwen4-max --report experiments/results_qwen4-max.md
```

| Path | What it does |
|---|---|
| `catalog/scrape_site.py` | Products (decor code, name, category, swatch) and portfolio projects from the site's public APIs |
| `catalog/build_index.py` | Swatch embeddings + main colour per decor, one index per embedding model |
| `matcher/` | Colour (CIELAB, lighting correction), embedders (colour histogram, DINOv2, CLIP) and ranking |
| `experiments/match_projects.py` | Checks the decors each portfolio project names show up in the top 5 for its photos |
| `experiments/export_review.py` | Bundles a matching run with thumbnails into `experiments/out/review_data.json` for the visual review page |

Ranking: the vision model's material family picks the decor category (wood → woodgrain,
stone → stone, paint/plaster → solid colour, ...). Decors are scored by image similarity
(swatch embedded whole and as four quadrants, averaged) minus a colour-distance penalty, which
dominates for solid colours. In `auto` mode the category is a hard filter for families the
vision model labels reliably (wood, metal, paint) and only a head start for plaster, which it
also uses for glossy marble. `auto-hub` also lowers "hub" decors that sit close to almost any
wall crop (CSLS-style correction), so a few decors stop crowding every top 5.

Tests: `uv run --extra ml python -m unittest matcher/test_matcher.py catalog/test_scrape_site.py experiments/test_scripts.py experiments/test_tuning.py experiments/test_labelling.py`

## Step 3: web app (in progress)

```
browser (static site)  --photo-->  Cloudflare Worker /api/match
                                     1. Qwen3-VL (OpenRouter): surfaces, families, material groups
                                     2. SigLIP on Modal (serverless): embedding + colour per crop
browser  <--surfaces-- Worker;  browser groups same-material surfaces and ranks the catalog
```

- One Cloudflare Worker serves the site (`web/dist`) and `/api/match`; it holds the OpenRouter
  key and the Modal token. Abuse limits: Turnstile, 10 photos per minute per IP, a 2 MB image
  cap, and the credit limit you set on the OpenRouter key.
- `service/modal_app.py` runs the exact step 2 model (`google/siglip-base-patch16-224`, full
  precision) on 2 CPU cores, billed per second and nothing while idle. The Worker wakes it at the
  start of each request so a cold start overlaps the Qwen call.
- The catalog (`web/public/catalog/`) must be built with the same model:

```bash
uv run --extra ml catalog/build_index.py --models google/siglip-base-patch16-224
uv run catalog/export_web.py      # -> web/public/catalog/ (decors.json, embeddings.bin, swatches/)
uv run experiments/make_web_mock.py --project 2122 --photo 1BC46F9A   # optional "Try an example"
```

Deploy (inside `nix develop`; keys only ever typed in your own terminal):

```bash
uv run --extra modal modal token new                     # once
uv run --extra modal modal deploy service/modal_app.py   # prints the two endpoint URLs
# Modal dashboard > Settings > Proxy auth tokens: create one (key + secret)
cd web && pnpm install && pnpm test && pnpm lint
# put the two URLs in wrangler.toml [vars]
cp .dev.vars.example .dev.vars   # fill in for local testing (gitignored)
pnpm dev:worker                  # http://localhost:8787
wrangler login                   # once
wrangler secret put OPENROUTER_API_KEY
wrangler secret put MODAL_KEY
wrangler secret put MODAL_SECRET
wrangler secret put TURNSTILE_SECRET   # and build with VITE_TURNSTILE_SITE_KEY set
pnpm deploy
```

| Path | What it does |
|---|---|
| `service/modal_app.py`, `matcher/service.py` | SigLIP embedding service (crop, embed, colour) |
| `catalog/export_web.py` | Writes one index as static files for the web app |
| `web/worker/` | The Worker: `/api/match` and the static site |
| `web/src/match/` | TypeScript port of colour, ranking (auto mode) and same-material grouping |
| `experiments/make_web_fixtures.py` | Regenerates the fixtures that make the TypeScript tests match Python |

UI only: `cd web && pnpm dev`, then add `?mock` to the URL to replay the example without API calls.
If you change `matcher/colour.py` or `matcher/rank.py`, run `uv run experiments/make_web_fixtures.py`
and port the change to `web/src/match/`.

## Tuning the matcher

Three cheap ways to improve accuracy without training a model. Each one only ships if it helps
without making anything else worse.

**1. Ranking settings** (colour vs SigLIP weight per category, auto-mode strictness, soft head
start, lighting correction). `match_projects.py` saves a crop cache; `tune_rank.py` re-ranks it
in seconds, with no images, models or API calls:

```bash
uv run --extra ml experiments/match_projects.py --models google/siglip-base-patch16-224
uv run experiments/tune_rank.py --ratings path/to/ratings.json   # ratings from the review page, optional
```

It searches one setting at a time, scores it with leave-one-project-out (tuned on 6 projects,
tested on the 7th), and writes `experiments/results_tuning.md` with a verdict. MRR (mean of
1 / best rank of each named decor) is the main metric, because recall@5 on 8 decor pairs moves
in 12.5-point steps. All settings live in `RankParams` (`matcher/rank.py`); if a change is
adopted, copy it to `web/src/match/rank.ts` and re-run `make_web_fixtures.py`. A new lighting
strength also changes `matcher/service.py`, so redeploy Modal.

**2. Group-merge threshold** (`MERGE_COSINE`, how alike two of Qwen's groups must look to share
one card). Scored on the 11 labelled sample photos:

```bash
uv run --extra ml experiments/tune_merge.py   # needs experiments/samples/ and step 1 Qwen output
```

**3. Qwen prompt.** Variants in `experiments/prompts/surface_list_v2-*.md` change one thing each:
`v2-small` lists small surfaces to look for (column bases, trims, edge panels, inlays), `v2-family`
fixes the known family mistakes (wood judged by grain, a differently painted arch is its own
group), `v2-both` does both.

```bash
export OPENROUTER_API_KEY=...
experiments/run_prompt_variants.sh        # 4 prompts x 2 runs on the samples, ~$0.15, prints a table
uv run --extra ml experiments/match_projects.py --prompt experiments/prompts/surface_list_v2-both.md
```

A winning variant replaces `experiments/prompts/surface_list.md`, which the Worker imports, so the
app picks it up on the next `pnpm deploy`.

## Labelling (training data for a SigLIP adapter)

A private labelling page shows one wall crop at a time with the matcher's 20 best decors; Pat picks
the right one (or searches the catalog), and labels are saved in the page's database.

```bash
uv run --extra ml experiments/export_labelling.py --samples   # -> experiments/out/labelling/{data,catalog}.json
uv run experiments/pull_labels.py labels-export.json           # -> experiments/out/labels.json (training pairs)
```

The export needs the crop cache from `match_projects.py`. Candidates are today's auto-mode top 15
plus the best of the whole catalog, so a wrong family label can still be corrected. Crop ids are
`project__photo__surface`, the same surfaces the crop cache and the review ratings use.

### Adapter (shipped 2026-12)

`experiments/train_adapter.py` learns a 768×768 matrix W (started at the identity) that moves crop
embeddings toward the decors Pat picked. Trained on 68 labelled crops from 28 photos, held-out
pick ranked #1 went from 19% to 25% and top 5 from 41% to 47% (leave-one-photo-out).

```bash
uv run experiments/train_adapter.py --labels labels-export.json --save service/adapter.npy
uv run --extra modal modal deploy service/modal_app.py   # bakes service/adapter.npy into the image
```

The service returns `adapted = normalise(W x)` next to the raw `embedding`. The web app groups
surfaces on the raw embedding (MERGE_COSINE was tuned on it) and ranks each group on the mean
adapted embedding. Delete `service/adapter.npy` and redeploy to switch the adapter off.
