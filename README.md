<div align="center">

# Photo Layer Model

Split a photo into layers: matte, foreground and completed background.

[![CI](https://github.com/Gitguy268/photo-layer-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/photo-layer-model/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Photo-Layer-1)

</div>

One 8.0-million-parameter PyTorch network turns an RGB image into an opaque background and editable foregrounds. It predicts one soft alpha matte, foreground color and completed background per pass. The same checkpoint processes the exposed background on the next pass. The default allows two foregrounds and stops early on an empty or repeated mask.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Photo-Layer-1), with [GGUF](https://huggingface.co/Lucasgitguy-co/Photo-Layer-1-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Photo-Layer-1-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Photo-Layer-1 --include "weights/*" --local-dir .
```

## Separate a photo

On the Mac where this project was built, run the following from the project directory. Replace the input filename with your own. Choose a new output directory for each export.

```sh
~/.venvs/spot-snake/bin/python separate.py photo.jpg photo-layers
```

On another machine, install Python 3.12 and the packages in `requirements.txt`, then use `python separate.py`. Output includes a layered OpenRaster document (`layers.ora`), full-size straight-alpha PNGs numbered from back to front, and the recomposited preview. Open the ORA file in Krita or GIMP to move, hide or reorder each layer. Use `--max-foregrounds 1` for one cutout. The local checkpoint analyzes the long edge at 168 pixels and preserves the source dimensions at export. It groups visible subjects and estimates missing colors. Fine hair, text, overlapping subjects and texture hidden behind foregrounds remain difficult.

## Train on Modal

Run `photo-layer-coco-v1` completed all 1,800 steps. The selected checkpoint from step 1,700 is on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Photo-Layer-1) as `weights/modal/photo-layer-coco-v1/model.safetensors`. Front-mask IoU on the 40 validation scenes improved from 0.443 to 0.674. The selected checkpoint scored 0.658 on 128 additional scenes sampled from the same validation source pool.

With an authenticated Modal CLI, run

```sh
modal run modal_train.py --run-id photo-layer-coco-v1
```

The home launcher reuses an existing SD project when the training code and initial weights match. Repeating the command after a completed download prints the saved checkpoint path. The launcher can use `MODAL_BIN` or the existing Modal installation on this Mac. On a new machine, install and authenticate the Modal CLI first.

The CPU preparation task downloads COCO 2017 data, selects 1,100 training source images and 200 separate validation source images, and builds instance cutouts and low-foreground background crops. Images in the official COCO validation archive are partitioned for this experiment. Its scores are internal experiment scores. Source files are downloaded in Modal. The launcher uploads the training scripts and local checkpoint. The default fine-tune uses one L4, 1,800 steps, batch size 12, and a 224-pixel training size. The GPU function has a one-hour timeout per invocation. Modal bills according to workspace usage.

Checkpoints and optimizer state are committed every 100 steps to the named Modal volume `photo-layer-training-v1`. Reuse the run ID for a sequential retry after interruption. The launcher downloads and checksums the selected checkpoint into `weights/modal/<run-id>/`. To use it, run

```sh
python separate.py photo.jpg cloud-layers --weights weights/modal/photo-layer-coco-v1/model.safetensors --size 224
```

## Model and training

The patch embedding and first four transformer blocks come from DA3 Small revision `e08cab65ca0ec38e7826075418411ab90cab4da3`. They stay frozen during training. A learned decoder combines those features with a convolutional image pyramid. Separate heads estimate opacity, foreground decontamination, and a correction to background colors propagated from surrounding visible pixels. Inference uses only `weights/model.safetensors`. The transferred encoder is documented in [NOTICE](NOTICE) and [the upstream model card](https://huggingface.co/depth-anything/DA3-SMALL).

The local experiment uses original stock macOS pictures with approximate silhouettes and synthetic occlusions with known foregrounds and backgrounds. Local training uses 15 training subjects and 12 training textures. Model selection uses five different subjects and four other textures. A development check uses five further subjects and two further textures. Its results informed the final refinement. Four additional photos bundled with darktable were reserved for a separate final check. The scripted local experiment takes four stages. Install ImageMagick for HEIC decoding and point `BASE` to the upstream DA3 Small safetensors file.

```sh
python stock_data.py ./stock-data
python train.py --stage initial --data ./stock-data --output runs/initial --base "$BASE" --steps 600 --size 112 --batch-size 6
python train.py --stage boundary --data ./stock-data --output runs/boundary --initial runs/initial/model.safetensors --steps 900 --size 168 --batch-size 6
python train.py --stage stack --data ./stock-data --output runs/stack --initial runs/boundary/model.safetensors --steps 700 --size 168 --batch-size 6
python framing.py --data ./stock-data --initial runs/stack/model.safetensors --output runs/framing --steps 800
python check_photos.py --weights runs/framing/model.safetensors --output separate-photos.json
python evaluate.py --weights runs/framing/model.safetensors --data ./stock-data --size 168 --output test-results.json
```

The first two stages select by foreground intersection over union (IoU). The third stage trains the second pass on the model's own predicted background, then selects by the mean of front and lower-layer validation IoU. The final stage learns an alpha correction from image color, border contrast, pixel position and the main decoder prediction. It selects by a weighted average of source-photo, first-pass and second-pass validation IoU. Step 300 of that stage supplied the shipped checkpoint. An intact recomposition can conceal a poor object mask. Inspect the individual layers as well as the preview.

## Measured quality

| Evaluation | Shipped model | Border-color baseline |
| --- | ---: | ---: |
| Five stock originals, mean subject mask IoU | 0.241 | 0.599 |
| Four separate darktable photos, mean subject mask IoU | 0.434 | 0.422 |

The darktable images cover a bird on sand, a person in front of buildings, a rock formation and leaves. The respective mask IoUs were 0.89, 0.14, 0.48 and 0.23 against approximate outlines. These small samples show how strongly quality varies with the scene.

On 64 two-object composites formed from the development subjects, the exporter returned two foregrounds in 56 cases. Mean front-layer IoU was 0.426 and mean lower-layer IoU was 0.281, counting a missing layer as empty. The recomposited image had a mean absolute RGB error of 0.021 on a 0–1 scale. The included OpenRaster example is the first evaluation scene by seed. The JSON files in `results/` contain the measurements and per-image scores.

## Relationship to the suggested models

The proposed references informed the design choice. ReDesign combines a visual controller with several editing tools. CLD loads FLUX, an inpainting adapter and layer-specific weights. LayerD-BiRefNet is the matting component of the larger LayerD system. Depth Pro 2 predicts metric depth, and DepthPro2-H is one size in that family. The local build uses the available DA3 encoder and trains the layer decoder directly. No comparison against the five linked references has been run. [ReDesign](https://github.com/jintae-00/ReDesign) · [CLD](https://huggingface.co/thuteam/CLD) · [LayerD matting](https://huggingface.co/cyberagent/layerd-birefnet) · [Depth Pro 2](https://huggingface.co/apple/DepthPro2) · [DepthPro2-H](https://huggingface.co/apple/DepthPro2-H).
