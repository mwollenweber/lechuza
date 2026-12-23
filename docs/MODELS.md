# Models

Every model the pipeline loads, with its pinned name, the URL the library
downloads it from, and the SHA-256 of the downloaded file. The libraries
fetch these once from their own GitHub releases into `~/.cache` on first
use; nothing else leaves the host. Verified on 2026-11-04.

| Model | Used by | Library | Source URL | SHA-256 | Size | License |
|-------|---------|---------|------------|---------|------|---------|
| `yolo-v9-t-640-license-plate-end2end` (plate detector, 640 px input, NMS built in) | edge ALPR | open-image-models 0.6.0 | https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx | `c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076` | 7,835,770 B | MIT |
| `cct-xs-v2-global-model` (plate OCR) | edge ALPR | fast-plate-ocr 1.1.0 | https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global.onnx | `8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44` | 3,344,292 B | MIT |
| `rf-detr-nano-384-coco` (vehicle and person detector, COCO classes, 384 px input) | edge detection | open-image-models 0.6.0 | https://github.com/ankandrew/open-image-models/releases/download/assets/rf-detr-nano-384-coco.onnx | `fdcdd1c566ed4ab4d3700ca1ce6f03edadfec2a0655432e40e4c2734623feaec` | 119,942,013 B | Apache 2.0 |
| `cct-xs-v2-global-model` config | edge ALPR | fast-plate-ocr 1.1.0 | https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global_plate_config.yaml | `0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6` | 1,725 B | MIT |

Cache locations: `~/.cache/open-image-models/<model>/` and
`~/.cache/fast-plate-ocr/<model>/`. To verify a cached file:

```
shasum -a 256 ~/.cache/open-image-models/yolo-v9-t-640-license-plate-end2end/yolo-v9-t-640-license-plates-end2end.onnx
```

Both run through ONNX Runtime 1.31.1 on the CPU execution provider. The
640 px detector was chosen over the design's 384 px variant because the
edge analyses the 2560x1440 main stream directly for now (see
docs/DECISIONS.md); at 384 px a plate 150 px wide would shrink to 22 px.
Measured on an Apple Silicon laptop: 21 ms per 2560x1440 frame for
detection plus OCR.

| `buffalo_l` pack (zip) | edge face detection, worker face recognition | insightface 2.1 | https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` | 288,621,354 B | non-commercial research only |
| `det_10g.onnx` (SCRFD-10GF face detector, from the pack) | edge | insightface 2.1 | in the zip above | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | 16,923,827 B | non-commercial research only |
| `w600k_r50.onnx` (ArcFace ResNet-50 embedder, from the pack) | worker | insightface 2.1 | in the zip above | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` | 174,383,860 B | non-commercial research only |

The worker also loads `genderage.onnx` from the pack
(`4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb`) to
estimate each face's age, so faces that look like children's are kept off
the timeline and out of identities (`api.facefilter`, the "Youngest age"
limit at `/faces/excluded`). The gender half of its output is never read.
The pack also contains `1k3d68.onnx` (3D landmarks, `df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc`)
and `2d106det.onnx` (2D landmarks, `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf`);
the pipeline never loads them.
Cache: `~/.insightface/models/buffalo_l/`. Measured: SCRFD 35 ms on a
600x1000 person crop, detection plus embedding 72 ms on a face crop, CPU.

Measured RF-DETR nano on the same laptop: 33 ms per 704x576 sub-stream
frame.

## Scene text (police vehicle lettering)

The scene text reader comes from the `rapidocr` wheel (3.10.0, Apache 2.0),
which bundles PaddleOCR's PP-OCRv6 models; nothing is downloaded at run
time. The wheel is pinned by hash in `uv.lock`
(`rapidocr-3.10.0-py3-none-any.whl`,
`2fc34e26cd0f48514804a94f8832283039c7334076bff60768b1fed9ad068050`, from
https://files.pythonhosted.org/packages/59/07/203065283bba0c5e9c10af3602dc25ab3e59ee54dc2d1d22c8faeabf5ed8/rapidocr-3.10.0-py3-none-any.whl).
The models inside it, under `rapidocr/models/`, verified on 2026-12-04:

| Model | Used by | SHA-256 | Size | License |
|-------|---------|---------|------|---------|
| `PP-OCRv6_det_small.onnx` (text detector) | edge police detection | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` | 9,929,594 B | Apache 2.0 (PaddleOCR; see the wheel's `MODEL_LICENSES.md`) |
| `PP-OCRv6_rec_small.onnx` (text recogniser) | edge police detection | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` | 21,234,383 B | Apache 2.0 |
| `ch_ppocr_mobile_v2.0_cls_mobile.onnx` (angle classifier) | not loaded (`use_cls` is off) | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` | 585,532 B | Apache 2.0 |

Both run through ONNX Runtime on the CPU execution provider (RapidOCR's
default; `use_coreml` stays off). Measured on an Apple Silicon laptop: about
600 ms for the first read (lazy model load) and 90 ms for a blank 300x200
crop; see `lechuza_police_inference_ms` for the figure on the edge host.

## Police appearance (look-alike units)

The optional police appearance score (``police.appearance``, off by default; evidence only)
runs the image tower of TinyCLIP-ViT-39M-16 (Microsoft, MIT) from the
onnx-community export. The agent never downloads it: ``edge fetch-models
--config edge.yaml`` fetches the combined export, verifies it, keeps only
the image branch (``onnx.utils.extract_model``, deterministic) and writes
it to ``police.appearance.models_dir`` (``models/`` under the working
directory, ``/data/models`` in the container); ``vision/appearance.py``
verifies the hash again before every session. Pinned on 2026-12-04:

| File | Used by | Source URL | SHA-256 | Size | License |
|------|---------|------------|---------|------|---------|
| `model.onnx` (combined text and image towers; downloaded, verified, not kept) | `edge fetch-models` | https://huggingface.co/onnx-community/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M-ONNX/resolve/main/onnx/model.onnx | `1fceb2a58ec3bfb7c75e7313571b5abc2c54a23d71a3039af92033480c7f098a` | 332,805,969 B | MIT (weights: wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M, microsoft/Cream) |
| `tinyclip-vit-39m-16-image.onnx` (the image branch of the above, `pixel_values` to `image_embeds`) | edge police detection | extracted from the file above | `5ee50c531dcf29f22688f7ac2565218503f67a80cfadc9ad697c14922cf8e22c` | 154,580,716 B | MIT |
| text branch of the same export (`input_ids`, `attention_mask` to `text_embeds`) | `scripts/police_head.py prompts`, offline only | extracted from the file above | `81f4a03a6e763746584df047e92ba735178e913bb90c7e88d5ae05f0e2f58e03` | 178,225,394 B | MIT |
| `tokenizer.json` | `scripts/police_head.py prompts`, offline only | https://huggingface.co/onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX/resolve/main/tokenizer.json (the CLIP BPE vocabulary, identical across the TinyCLIP exports) | `6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35` | 3,642,073 B | MIT |

The head the edge applies to the embedding ships in the repository:
`vision/heads/police-tinyclip-vit-39m-16.npz` (6 KB; the prompts it was
made from and the hashes of the text tower and tokenizer are in its
metadata). Input: shorter side resized to 224 (bicubic), centre crop, RGB
scaled to 0..1 and normalised with the CLIP mean and std. Measured on an
Apple Silicon laptop: 20 ms per crop at 2 intra-op threads, 17 ms at 4;
the comparison with MobileCLIP-S0, TinyCLIP-ViT-8M-16 and CLIP ViT-B/32 is
in `docs/DECISIONS.md` (2026-12-04).

The person looks (``police.personnel.looks``, off by default) use the same
image encoder and three more heads:
`vision/heads/personnel-uniform-tinyclip-vit-39m-16.npz`,
`personnel-tactical-...` and `personnel-badge-...` (about 5 KB each).
Since 2026-12-22 they are trained on labelled person crops
(`scripts/person_set.py` makes the set; `scripts/police_head.py train
--set <set> --look <look> --l2 0.1` makes a head). Each head's metadata
holds the number of crops and photographs, the labels it was trained on
and what it scored on photographs held out; the method is in
`docs/DECISIONS.md` (2026-12-22). The photographs, the crops and the
labels are not in the repository, so the heads cannot be rebuilt from it.

The heads they replace were made on 2026-12-08 from the text branch and
tokenizer pinned above, both verified against the hashes in the table, and
`scripts/police_head.py prompts --subject uniform|tactical|badge` still
makes them. Rebuilding the vehicle head from the same inputs reproduced
the shipped one to within 3e-7, so the inputs are the ones it was made
from.
