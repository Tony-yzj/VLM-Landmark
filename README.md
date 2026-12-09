<h1 align="center">VLMark</h1>

<p align="center">
  <strong>Vision-Language Guided Geometry Grounding for Cross-Domain Facial Landmark Detection</strong>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#dataset-downloads">Datasets</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/vlmark-teaser.png">
    <img src="assets/vlmark-teaser.png" width="820" alt="VLMark teaser showing how VLM geometry helps a frozen landmark detector refine facial landmarks on artwork and caricatures">
  </a>
</p>

VLMark improves facial landmark localization under domain shift. It uses geometry from a source-trained vision-language model to guide a frozen detector and refines selected landmarks with direction-aware heatmap decoding. The cross-domain experiments use 300W supervision without target-domain fine-tuning.

## Results

| Method | ArtFace | CariFace | FSW |
| --- | ---: | ---: | ---: |
| STAR | 4.41 | 8.02 | 3.52 |
| VLMark + STAR | **3.88** | **7.14** | **3.36** |

Outer-eye normalized mean error (NME, %). Lower is better. Both rows use the same frozen STAR weights.

## Quick start

| Directory | Entry point |
| --- | --- |
| [train/](train/) | Train the landmark and facial-state LoRA adapters. |
| [inference/](inference/) | Predict landmarks on one image with the shared STAR decoder. |
| [evaluate/](evaluate/) | Evaluate the cross-domain pipeline or score saved benchmark predictions. |

Use Python 3.11, a CUDA-enabled PyTorch environment, and a local [Qwen3-VL-4B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17).

## Dataset downloads

| Dataset | Source | VLMark protocol |
| --- | --- | --- |
| 300W | [iBUG downloads for AFW, HELEN, LFPW, and iBUG](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/) | 68 landmarks, 3,148 training faces and 689 test faces |
| COFW | [CaltechDATA, `COFW_color.zip`](https://data.caltech.edu/records/bc0bf-nc666) | 29 landmarks, 1,345 training faces and 507 test faces |
| ArtFace | [Artistic-Faces dataset page](https://faculty.runi.ac.il/arik/site/foa/artistic-faces-dataset.asp) and [Face of Art release](https://github.com/papulke/face-of-art#datasets) | 160 test portraits |
| CariFace | [Authors' release](https://github.com/Juyong/CaricatureFace#3d-caricature-dataset) and [`CariFace_dataset.zip`](https://drive.google.com/file/d/1M9NVRWpd_L_Cz2yrgEggkpQJ1YV_wBh6/view?usp=sharing) | 1,560 test faces from the comparison split |
| FSW | [Author's `FSW.tar` listing](https://www.researchgate.net/publication/270214831_FSW) | 450 annotated faces |

Use the training JSON layout below and the [evaluation manifest format](#evaluation) with the downloaded images and landmarks.

## Checkpoints

[Download the VLMark checkpoints from Google Drive](https://drive.google.com/drive/folders/1yDSR9XcvFwB2sCXxECeBquDSTLVGnkHF?usp=share_link).

| VLMark adapter | Optimizer step |
| --- | ---: |
| 300W landmark predictor | 39,000 |
| COFW landmark predictor | 13,460 |
| Facial-state predictor | 300 |

## Training

### Landmark predictors

| Dataset | Input to the trainer |
| --- | --- |
| 300W | `dataset/300W/train.json` in the original training format, with image paths relative to `dataset/ibug/`. |
| COFW | `dataset/COFW/train.json`, with image paths relative to `dataset/COFW/`. The launcher creates the mirrored training list on the first run. |

```bash
python train/train_landmarks.py --dataset 300w --base /path/to/qwen --output outputs/300w
python train/train_landmarks.py --dataset cofw --base /path/to/qwen --output outputs/cofw
```

The 300W launcher defaults to LoRA rank 32 and 39,000 optimizer updates. COFW uses the original 29-point training configuration.

### Facial-state predictor

The final run fine-tunes the base model in a single stage for 300 optimizer steps on 200 distinct 300W training images. The exact prompts and eight-field annotations are in `train/facial_state_300w_200.json`. Use `--image-root` to point to the 300W image directory containing `afw/`, `helen/`, and `lfpw/`. Its default is `dataset/ibug/`.

```bash
python train/train_facial_state.py --base /path/to/qwen --image-root /path/to/300w --output outputs/facial_state
```

Run with one visible CUDA device. The final LoRA adapter is saved in `outputs/facial_state/adapter/` with the example command.

## Inference

`inference/predict.py` runs the 68-point cross-domain pipeline from an RGB image and a supplied face box. It writes the final landmarks in original-image pixels, the facial-state record when requested by the disagreement gate, and the decoder trace.

Use PyTorch 2.6 with matching torchvision in your CUDA environment. The verified inference environment uses Transformers 5.5.4, PEFT 0.14.0, Accelerate 1.5.2, qwen-vl-utils 0.0.14, NumPy 1.26.4, OpenCV 4.11, and SciPy 1.11. Install the remaining image and plotting dependencies imported by the upstream STAR code if your environment lacks them.

Supply the 300W landmark adapter and the single-stage 300-step facial-state adapter. The paper runs used the 300W checkpoint at step 39,000. Use [STAR at revision `9b12574`](https://github.com/ZhenglinZhou/STAR/tree/9b125749b0d35766ed83d047036d1aa5e384984c) and its [released 300W weights](https://drive.google.com/file/d/1NFcZ9jzql_jnn3ulaSzUlyhS05HWB9n_/view?usp=sharing).

```bash
python inference/predict.py /path/to/image.jpg \
    --bbox 64 48 340 380 \
    --base /path/to/qwen \
    --landmark-adapter /path/to/landmark-adapter \
    --state-adapter /path/to/facial-state/adapter \
    --star-root /path/to/STAR \
    --star-weights /path/to/STAR_300W.pkl \
    --output outputs/prediction.json
```

Use the default `--crop vlm` for the ArtFace and FSW protocol. Use `--crop native` for the CariFace protocol. Both crops use the shared decoding rules.

## Evaluation

Run the shared pipeline on ArtFace, CariFace, or FSW with a benchmark manifest. The test runner uses the corresponding STAR crop and reports NME (%), FR10 (%), and AUC10 for VLMark and STAR.

```bash
python evaluate/evaluate.py --dataset artface --manifest /path/to/artface/eval.json \
    --image-root /path/to/artface \
    --base /path/to/qwen \
    --landmark-adapter /path/to/landmark-adapter \
    --state-adapter /path/to/facial-state/adapter \
    --star-root /path/to/STAR \
    --star-weights /path/to/STAR_300W.pkl \
    --output outputs/artface_eval.json
```

The canonical manifest format is a JSON or JSONL list of face records. Each record supplies a unique `id`, an `image` path, a face box `bbox` in `[x1, y1, x2, y2]` order, and the `gt` landmark pairs. The runner also accepts the original ArtFace and CariFace `image_path` and `annotation` records and the FSW `bbox_xywh` and `landmarks_xy` manifest. Use the annotated face ID for FSW so multiple faces from one image are scored separately.

For saved predictions, use `--predictions` with a JSON or JSONL list of matching `id` and `landmarks` fields. An optional `star` field gives the expert prediction for the same face. Scoring requires ground truth and predictions in the same coordinate frame. It supports all five benchmarks, including the saved source-protocol predictions for 300W and COFW. It uses outer-eye NME and reports pupil-center NME separately for COFW.

```bash
python evaluate/evaluate.py --dataset cofw --manifest /path/to/cofw/eval.json \
    --predictions /path/to/cofw_predictions.jsonl --output outputs/cofw_eval.json
```

## Citation

If you use VLMark in your research, please cite the manuscript.

```bibtex
@unpublished{ying2026vlmark,
  title  = {{VLMark}: Vision-Language Guided Geometry Grounding for Cross-Domain Facial Landmark Detection},
  author = {Ying, Zhoujun and Chang, Qing and Li, Linzhou and Geng, Jiahao
            and Hou, Qiming and Ding, Yao-Xiang and Ren, Zhong},
  year   = {2026},
  note   = {Manuscript}
}
```
