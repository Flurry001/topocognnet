# TopoCognNet

Code for the paper **"Topology-Cognitive Learning and Graph Refinement for 3D Reconstruction of Buried
Pipeline Networks"**.

TopoCognNet takes a dense ground-penetrating radar (GPR) survey and returns the buried pipe network as a 3D
graph: centerlines with radii, joined at junctions.

![Overview](docs/img/overview.png)

The Patch Reconstructor predicts occupancy and radius from the raw A-scans of each 32 cm patch.
Sliding-window fusion merges the patches into one field for the whole survey, and the Graph Refiner repairs
the graph extracted from it. The Corruption Injector is only used in training, where it makes broken and
clean graph pairs for the Graph Refiner.

## Dataset

We release the data used in the paper on Hugging Face:
**[Theratul/topocognnet-data](https://huggingface.co/datasets/Theratul/topocognnet-data)** (about 50 GB,
CC BY 4.0). It is synthetic GPR data simulated with gprMax. Every scan comes with voxel labels and the
ground-truth pipe network as a graph, so it can be used to train or test any GPR pipe detection or
reconstruction method, not only ours. You are welcome to download it and use it as a benchmark for your
own work.

The scenes are buried pipe networks in soil, scanned by a 16 by 16 antenna grid at 2 cm spacing. A survey
covers 4 m by 4 m. Soil, clutter and noise define four tiers:

| Tier | Soil and clutter | Released as |
|---|---|---|
| Light | dry soil, no rocks, mesh or pavement | 5 000 training patches, 20 training surveys |
| Medium | moister soil, rocks, some reinforcing mesh and pavement, antenna jitter | 12 000 training patches, 200 training surveys, Medium-T test set (20 surveys) |
| Heavy | wetter and more clayey soil, more rocks, mesh and pavement | 4 999 test patches, Heavy-T test set (40 surveys) |
| X-Heavy | Heavy soil plus dense clutter, tree roots, objects above ground, 20 dB noise | X-Heavy test set (64 surveys) |

Light and Medium are for training, Heavy and X-Heavy only for testing. In the 124 test surveys every
location is scanned, including areas without pipes, so false detections can be measured too. The dataset
page lists the full settings of each tier and the file format. To score your own reconstructions the same
way as in the paper, save one graph per survey as `<survey>_swgraph.json` in the format described under
Usage and run `scripts/04_eval_maps.sh` on that folder.

## Installation

```bash
conda create -n topocognnet python=3.10 -y && conda activate topocognnet
pip install -r requirements.txt     # exact versions used for the paper (PyTorch with CUDA 11.8)
pip install -e .
bash third_party/fetch_3dinvnet.sh  # only for the 3DInvNet baseline and PR-Inv
```

Training was done on A100 80 GB GPUs. Survey evaluation runs on CPU, where skeletonization takes most of
the time.

## Data and checkpoints

The trained checkpoints (about 490 MB) are attached to the
[v1.0 release](https://github.com/Flurry001/topocognnet/releases/tag/v1.0). Unpack them at the repository
root:

```bash
curl -LO https://github.com/Flurry001/topocognnet/releases/download/v1.0/topocognnet_checkpoints.tar
tar -xf topocognnet_checkpoints.tar     # creates checkpoints/
```

The [dataset](#dataset) is downloaded and unpacked with:

```bash
pip install huggingface_hub
bash scripts/download_data.sh test    # the three test sets only, 16 GB
bash scripts/download_data.sh         # everything
```

With the checkpoints and the data in place, the repository root looks like this:

```
data/patches/<pool>/<sample>/   32 cm patches for training and the patch-level test
data/maps/<map>/                4 m surveys: training, calibration and the three test sets
checkpoints/
  reconstructor/      patch_reconstructor.pt, pr_inv.pt, and the two *_without_soilrand.pt models
  graph_refiner/      completer.pt, linker.pt (inv/, inv3d/, without_soilrand/ for the other backbones)
  field_refiner/      field_refiner.pt and its corruption settings
  corruption_injector/ diffusion model, calibrated parameters, confidence and ghost libraries
  baselines/          3DInvNet, UNet3D, SwinUNETR, TransUNet3D, UNet2D, DMRF-UNet
```

The named sets of surveys are listed in [configs/maps.json](configs/maps.json) and the patch splits in
[configs/splits/](configs/splits/). Questions about the data: Yifan Liu, brn877@mocs.utc.edu.

## Usage

All scripts run from the repository root and write to `runs/`.

Reconstruct one survey with the released models:

```bash
export MAPS_OVERRIDE=map_env3_112
bash scripts/02_sliding_window.sh reconstructor heavy_t   # GPU, fused field and initial global graph
bash scripts/03_refine.sh reconstructor heavy_t           # CPU, Graph Refiner
bash scripts/04_eval_maps.sh runs/refine/reconstructor/heavy_t/final heavy_t
```

The result is `runs/refine/reconstructor/heavy_t/final/map_env3_112_swgraph.json`: nodes with a position
(z, y, x) in metres and edges with a polyline and a radius profile.

Reproduce the tables of the paper:

```bash
bash scripts/reproduce.sh sw       # GPU, sliding window on every test survey
bash scripts/reproduce.sh refine   # CPU, Graph Refiner and the comparisons
bash scripts/reproduce.sh eval     # CPU, scores in runs/RESULTS.md
bash scripts/08_eval_patches.sh    # patch-level table
```

`ARMS` and `SETS` narrow `reproduce.sh`, and `MAPS_OVERRIDE` limits any script to a few surveys.

Train everything from scratch:

| Step | Command |
|---|---|
| Patch Reconstructor | `bash scripts/01_train_reconstructor.sh` |
| Sliding window on the training surveys | `bash scripts/02_sliding_window.sh reconstructor refiner_train` |
| Corruption Injector | `bash scripts/05_corruption.sh` |
| Training pool for Graph Refiner | `bash scripts/06_refiner_pools.sh` |
| Graph Refiner | `bash scripts/07_train_refiner.sh` |
| Field Refiner | `bash scripts/10_field_refiner.sh calibrate`, then `train` |
| Baselines | `bash scripts/09_train_baselines.sh` |

Each script uses the released checkpoints for the stages before it, so any step can be retrained on its
own. `01_train_reconstructor.sh` also trains PR-Inv, the models without soil randomization and the head
ablation (see the header of the script).

## Repository layout

```
topocognnet/
  reconstructor/   Patch Reconstructor: model, losses, graph extraction, sliding-window fusion, evaluation
  refiner/         Graph Refiner (completion, linking, rules) and Field Refiner
  corruption/      Corruption Injector
  baselines/       3DInvNet, UNet3D, SwinUNETR, TransUNet3D, UNet2D, DMRF-UNet, cluster and fit
  procedural/      procedural pipe-network generator used to train the Graph Refiner
scripts/           one script per stage, plus reproduce.sh
configs/           survey sets and patch splits
figures/           figure scripts
```

## Notes

- The 3DInvNet repository has no license file, so it is fetched by `third_party/fetch_3dinvnet.sh` and
  not copied here. `topocognnet/reconstructor/models/invnet_topo.py` contains three building blocks from
  it, with attribution.
- The real-data experiments of the paper (sandbox, test pit and the GPRbase street surveys) are not part
  of this release.

## License

MIT, see [LICENSE](LICENSE). The three blocks taken from 3DInvNet keep their original terms.
