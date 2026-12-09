<p align="center"><img src="logo.png" width="140"></p>

# ChATlas

ChATlas is a desktop app for exploring the mouse retina electron-microscopy connectome in CAVE / Neuroglancer (built for `stroeh_mouse_retina`).
It measures where each cell's dendrites stratify relative to the OFF and ON starburst (ChAT) bands (ChAT depth 0 = OFF band, 1 = ON band), using surfaces fitted to the starburst amacrine cells around the region you look at.
With it you can identify and classify the synaptic partners of an annotated cell, map cell-type mosaics, search for cells in a chosen layer and view everything in 3D or open it in Neuroglancer.

## Screenshots

All screenshots show synthetic demo data, not real dataset records.

![Synapse partners tab: an annotated wide-field amacrine cell with its bipolar and amacrine partners in 3D between the ChAT surfaces, and a table of partner types.](docs/screenshots/synapse_partners.jpg)

![Partner depth plots: the target cell's stratification next to the ChAT depth of its synapse annotations, split by partner type.](docs/screenshots/partner_depth.jpg)

![Cell types tab: all type 3a bipolar cells within 42 µm of a chosen point, shown in 3D above the fitted ChAT surfaces with nearby somata as dots.](docs/screenshots/cell_type_mosaic.jpg)

![Stratification and mosaic plots for type 3a bipolar cells: depth profiles, soma positions with nearest-neighbour regularity, and depth versus arbor size.](docs/screenshots/stratification_mosaic.jpg)

![Stratification search tab: finding wide-field cells whose arbors run through the type 3a layer inside a 30 µm search square.](docs/screenshots/stratification_search.jpg)

![Cell viewer tab: cells opened by root ID, shown together in 3D with their ChAT surfaces and the selected cell's type, size and ChAT depth.](docs/screenshots/cell_viewer.jpg)

## Download and install

**Easiest:** download the installer for your computer from the [latest release](https://github.com/jerjely/ChATlas/releases/latest) — no Miniconda or Python needed:

| Computer | File |
|---|---|
| Windows (64-bit) | `ChATlas-<version>-Windows-x86_64.exe` |
| Mac with Apple silicon | `ChATlas-<version>-MacOSX-arm64.pkg` |
| Mac with Intel processor | `ChATlas-<version>-MacOSX-x86_64.pkg` |

The installers are not code-signed yet. On Windows, if SmartScreen appears, click **More info → Run anyway**; on macOS, **right-click the .pkg → Open** (or allow it in *System Settings → Privacy & Security*).
Windows: **ChATlas** in the Start menu (and on the desktop unless you untick it). macOS: **ChATlas** in Applications.

### From source (with Miniconda)

Download the code (**Code → Download ZIP**, or `git clone https://github.com/jerjely/ChATlas.git`), then run **`install.bat`** (Windows) or **`install.command`** (macOS; if blocked, right-click → Open, or `bash install.command` in Terminal). This creates a conda environment called `chatlas`.

### First start
Open **Settings**:
- **Open token page**, log in with the Google account you use in Neuroglancer, copy the token, paste it and click **Save token**. Then **Test connection**.
- Optional: point **mesh cache** to a folder of meshes you already downloaded, so nothing is downloaded twice. Click **Save settings**.

To update: run the new installer; it installs over the old version (Windows: into `%LOCALAPPDATA%\Programs\ChATlas`, no admin rights needed; the first 1.7 install also removes an old `ChATlas-app` installation from 1.6 and earlier); macOS: from 1.8.5 each version installs into its own folder, `~/Library/chatlas-app-<version>`, and the older folders are removed, so you no longer need to uninstall first). Your data folder (`~/ChATlas`: settings, mesh cache, outputs) is never touched by installing or uninstalling.

## Synapse partners

For a cell annotated with **line annotations** in Neuroglancer (one end on the target cell, the other on a partner):

1. **Load Neuroglancer state…** – a `.txt`/`.json` file containing the JSON state (text before the first `{` is ignored, so a pasted email works).
2. **Analyse partners** – looks up the segment at both ends of every line (current root IDs), identifies the target cell, looks every partner up in the manual and machine cell-type tables, fits the ChAT surfaces from nearby SACs, measures the stratification of bipolar-like partners, and classifies unlabelled ones with a classifier trained on labelled bipolars nearby (cross-validated accuracy in the log).
3. **Partner types** – tick types to show/hide; hover any point or mesh for type and root ID. **Load partner meshes** adds the 3D partner cells for the ticked types.
4. **Distance** – **Pick origin** and click on the target cell where the primary dendrite leaves the soma (or type a Neuroglancer voxel). **Distance plots** shows distance per type, cumulative distributions, a map around the origin, depth vs distance, and polar plots per type; the log lists KS tests per type.
5. **Spatial pattern in x–y** – per ticked partner type, with one point per partner cell (its contact on the target):
   - *clustered or even*: are the contacts closer together or further apart than those of random partners, and does the cell contact a clump or an evenly spread part of that type's mosaic under its arbor (null weighted by how much arbor passes over each cell)? Maps per type and L-function plots;
   - *centre or periphery*: distance of contacts from the soma, against the other partners (permutation, Mann–Whitney) and the arbor itself, with a type-vs-type matrix;
   - *direction or orientation*: polar plots per type, tested for one preferred direction and for one axis, against random partners and against the arbor's own shape.
   The origin is the picked origin, or otherwise the target's soma from the cell-type table. Verdicts use Bonferroni-corrected p < 0.05.
   - **Two types: mixed or segregated?** – pick type A and B (default t3a / t3b). With contact positions fixed and the A/B labels shuffled 999 times, it tests whether neighbours tend to be the other type (intermixed, alternating) or the same type (patches), whether each A contact is closer to a B contact than chance, and what fraction of input sites hold both types over a range of site sizes, plus a cross-type L function.
   - **Network schematic** – a side view of the target cell and one cartoon cell per ticked partner type at its measured ChAT depth (bipolar terminals at their q10–q90, synapse depths as red dots sized by synapse count). Save it as SVG or PDF from the window to edit it in Illustrator or Inkscape.
6. **Depth plots**, **Export tables** (partners, annotations with distances, classifier report, spatial and two-type statistics with all p-values, network table, screenshot).

Clicking a table row copies the root ID and centres the view on that partner.

## Cell types

1. **Load cell-type tables**, choose label source (manual or manual+machine), class and type (any class: BC, AC, RGC, …).
2. Set the region: centre voxel (Neuroglancer x, y) or **Centre on cell** by root ID, and a radius.
3. **Show cells** – meshes of all cells of that type with soma in the region, optional ChAT surfaces and somata of all labelled cells nearby (hover for class/type/ID).
4. **Stratification & mosaic** – per-cell depth profiles, outlines at the main stratification depth (mosaic) and depth vs size; the table gains the measurements.

## Annotate synapses

Annotate the synapses of one cell in Neuroglancer while ChATlas tracks your progress on the cell's 3D mesh.

1. **Load cell**: paste the root ID (outdated IDs are updated). An earlier session for the same cell can be continued.
2. **Open Neuroglancer**: ChATlas starts its own Neuroglancer in your browser with the EM at full resolution, the target cell and an empty `synapses` layer (log in when it asks, as on the CAVE sites). For each synapse draw a line from the presynaptic to the postsynaptic side: **Ctrl+click** the presynaptic cell, then **Ctrl+click** the postsynaptic one. A line that starts on another cell and ends on the target is an **input**; one that starts on the target is an **output**. Lines with both or neither end on the target are flagged.
3. Inputs and outputs have separate progress. Choose what you are **checking for** (inputs, outputs or both); as you scroll through the sections, the parts of the cell you have looked at (within the radius around the view centre and the sections above and below) are marked for that kind, with a percentage bar for each. On the 3D mesh, grey is unchecked, red is checked for inputs, blue for outputs and purple for both. Synapses appear as dots in the same colours (yellow when flagged). **Go to the next unchecked part** moves Neuroglancer there; clicking a synapse in the table jumps to it.
4. Sessions save automatically (`~/ChATlas/annotation_sessions/`) as Neuroglancer states with each synapse's direction; **Analyse these synapses in Synapse partners** runs the partner analysis on them, with input and output counts per partner.
5. **Cell-only EM** adds a Neuroglancer layer with only the target and a band around its membrane (default 0.5 µm); the rest of the EM is dimmed (slider `dim`) or hidden (`only_cell`). The cell's outline comes from its mesh (no segmentation download); the EM is downloaded in blocks and cached in `~/ChATlas/em_cache/`. **Download the EM around the whole cell** fetches it all in advance.
6. **Learn synapses** trains a small 3D neural network on your annotations: your lines are the synapses, your rejections (and, for cells marked as fully annotated, the rest of the membrane) are the "no synapse" examples. It then proposes synapses in the parts not checked yet.
   - **Add a reference cell** (a Neuroglancer state or ChATlas session of another cell) to learn from more examples. Say what its lines are (*all outputs*, *all inputs*, *drawn presynaptic → postsynaptic* or *direction unknown*) and tick *(nearly) all synapses of this kind annotated* only if they are, so the rest of its membrane can count as "no synapse".
   - After training ChATlas reports how well the model finds synapses it did not train on (a part of each cell held out) and sets the certainty cut-off to the value that found 90 % of them.
   - **Find synapses** scans the membrane; candidates that are parts of one synapse are merged. Review them in order along the cell or most certain first, either in Neuroglancer or in the faster **Review here** window: **Y** accept (becomes a line, presynaptic → postsynaptic), **N** reject, **J** / **K** next / back, **<** **>** (or the wheel) sections. The partner cell is outlined in magenta; **P** switches to the next likely partner and a click on the right cell moves the line's end there. Train again after each round of reviews.
   - **Check the partner ends on lines already drawn** tests the automatic partner choice on existing lines.
   - Needs PyTorch, installed from the panel on first use (about 200–300 MB). It uses the Mac's GPU (Apple silicon) or an NVIDIA GPU when available, the CPU otherwise (keep Low Power Mode off). Models are saved in `~/ChATlas/synapse_models/`.
   - The model proposes, you decide: every synapse is still confirmed by you.
7. When the dataset's servers are down, sessions, cell tables and the EM already downloaded still work (offline mode); downloads that get no answer time out and are retried.

## Tables, 3D views and colours

- **Tables** (Synapse partners, Stratification search, Cell types) have a **3D** tick box per cell. **Select all / Select none** act on the rows listed; the filter above the table narrows them by class (BC / AC / RGC / other) and type. **Show selected in 3D** loads the ticked cells and shows exactly those.
- **Right-click a cell in any 3D view** to change its colour or hide it (partner cells: also *change the colour of the whole type*). Right-clicking a table row offers the same colour change.
- **Colours** of types are kept in every tab, graph and session. Pick a colour scheme (including a colour-blind safe one), the target and ChAT surface colours in **Settings → Colours**; right-click a partner type or a Cell viewer cell to give it its own colour.

## Viewing in Neuroglancer

Every tab has an **Open in Neuroglancer** button. It builds a Neuroglancer state with the current selection (cells coloured as in ChATlas, synapse points / somata / search square as annotation layers), uploads it to the dataset's CAVE state server and opens the link in the browser (the link is also copied). Neuroglancer streams multi-resolution meshes, so it is the fastest way to look at many large cells; use ChATlas for selection and analysis.

## Notes

- Meshes are cached in the mesh cache folder; the first look at a region downloads them, later views are fast.
- Distances: choose **straight line in 3D** or **along the cell** in the Partners tab. Path distances use the target's L2 chunk graph (chunked-graph adjacency + L2-cache positions; Dijkstra from the origin), falling back to the mesh surface. Annotations on pieces not connected to the origin get no path distance.
- In Synapse partners, direction is read from each line's description (written by the Annotate tab); lines drawn elsewhere carry none.
- Data folder: `~/ChATlas` (Windows: `%USERPROFILE%\ChATlas`) — settings, mesh cache, outputs, `chatlas.log`.

## Releases (maintainers)

Installers are built automatically by GitHub Actions (`.github/workflows/build-installers.yml`) from one conda-forge environment (package list in `installer/construct.yaml`): macOS `.pkg` files with conda **constructor**; the Windows `.exe` with **conda-pack** + **Inno Setup** (`installer/chatlas.iss`), which upgrades in place. The Windows build is test-installed twice (fresh install, then an upgrade over it) before it is published.

1. Set the new version in `chatlas/__init__.py` and `pyproject.toml`.
2. Commit, then tag and push: `git tag v1.9.0 && git push origin v1.9.0` (in GitHub Desktop: *History → right-click the commit → Create Tag…*, then *Push*).
3. About 20–30 minutes later the release appears under **Releases** with the three installers attached.

The workflow can also be started by hand from the **Actions** tab (installers are then kept as workflow artifacts for one day).

Private repository: GitHub Free includes 2,000 Actions minutes a month, and macOS / Windows jobs count 10× / 2×, so one release uses roughly 550 minutes (about three releases a month for free). Public repositories build for free. Only collaborators can download releases of a private repository.

## License

MIT — see [LICENSE](LICENSE). © 2026 Gergely Szarka, Szentágothai Research Centre, University of Pécs.
