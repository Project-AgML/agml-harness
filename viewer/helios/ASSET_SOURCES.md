# Where scene images come from

Agents working in a viewer workspace may download sky and ground images for a field's scene with the workshop tools
`asset_browse` (read a site's catalogue) and `asset_fetch` (download into the workspace's `assets/`). Only these
sites are allowed (`ASSET_SITES` in `workshop.py`); everything else is refused, including redirects to other hosts.

| Site | Hosts used | Licence | What we take |
|---|---|---|---|
| Poly Haven, https://polyhaven.com | `api.polyhaven.com` (catalogue: `/assets?t=hdris`, `/assets?t=textures`, `/info/<id>`, `/files/<id>`), `dl.polyhaven.org` (files) | CC0 1.0, https://polyhaven.com/license | sky panoramas (the "tonemapped" JPG of an HDRI), ground textures (`Diffuse` JPG) |
| ambientCG, https://ambientcg.com | `ambientcg.com` (catalogue: `/api/v2/full_json?q=<words>&include=downloadData`; downloads: `/get?file=<id>_<res>-JPG.zip`), `acg-download.struffelproductions.com` (where ambientCG's downloads redirect) | CC0 1.0, https://docs.ambientcg.com/license/ | ground textures (zips: their JPG/PNG maps are unpacked) |

Both are CC0: no attribution is required, but we record the source anyway.

## What is recorded
Every downloaded file gets an entry in the workspace's `assets/lock.yaml`:
- `file`: the path in the workspace;
- `url`: the address asked for, and `downloaded_from` when the site redirected;
- `site`, `licence`, `licence_url`;
- `fetched`: the date and time;
- `bytes`, `sha256`;
- `why`: what the agent said it was for.

Every call is also in the workspace's `traces/workshop.jsonl`. To rebuild a scene elsewhere, fetch each `url` in the
lock and check its `sha256`.

## What is sent to the sites
Only the address asked for, with the User-Agent `agml-viewer-workshop/1.0`. Nothing about the user or the project.

## Earlier use
The 21 Dec 2026 wheat deck's field clip used two Poly Haven files fetched by hand (not through these tools), in
`sim/out/field/assets/`: the sky `farm_field` (4K tonemapped JPG) and the ground `soil_diff_2k.jpg`.
