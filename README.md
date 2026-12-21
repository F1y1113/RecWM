<h1 align="center">
  Reciprocal World Models:<br>
  Mutual Refinement of Planning and Imagination
</h1>

<p align="center">
  Yifei Dong<sup>1,*</sup>,
  Fengyi Wu<sup>1,*</sup>,
  Yetong Sha<sup>1,*</sup>,
  Lingdong Kong<sup>1</sup>,
  Wei Chow<sup>1</sup>,<br>
  Qi Dai<sup>2</sup>,
  Jiachen Li<sup>3</sup>,
  Karen Leung<sup>1</sup>,
  Zhi-Qi Cheng<sup>1,†</sup><br>
  <nobr><sup>1</sup>&nbsp;<img src="assets/uw.png" height="16" align="absmiddle" alt="">&nbsp;University&nbsp;of&nbsp;Washington</nobr> &nbsp;&nbsp;
  <nobr><sup>2</sup>&nbsp;<img src="assets/microsoft.png" height="16" align="absmiddle" alt="">&nbsp;Microsoft&nbsp;Research</nobr> &nbsp;&nbsp;
  <nobr><sup>3</sup>&nbsp;<img src="assets/gt.png" height="16" align="absmiddle" alt="">&nbsp;Georgia&nbsp;Institute&nbsp;of&nbsp;Technology</nobr><br>
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41827"><img src="https://img.shields.io/badge/arXiv-2611.41827-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2611.41827"></a>
  <a href="https://github.com/F1y1113/RecWM"><img src="https://img.shields.io/badge/Project-RecWM-1f6feb?style=flat-square" alt="RecWM GitHub repository"></a>
  <img src="https://img.shields.io/badge/Hugging_Face-Coming_Soon-ffd21e?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face: coming soon">
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#data">Data</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="#custom-inference">Custom inference</a> &nbsp;·&nbsp;
  <a href="#visual-results">Visual Results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="Separate, unified one-way and reciprocal world models compared on planning success, action–observation consistency and rollout FID"></a>
</p>

## Overview

**Reciprocal World Model (RecWM)** lets planning and imagination refine each other within a single rollout step. In grid-based gaming and egocentric navigation, the proposed action guides the next frame, and the emerging frame can change the action.

- **Two-stage training** first teaches RecWM to predict visual outcomes from actions and infer actions from visual changes. It then learns to generate reasoning, actions and future frames jointly through masked discrete diffusion.
- **Reciprocal Decoding (RecD)** checks the proposed action against the partially generated frame and rechecks visual tokens in light of the updated action. RecWM selectively re-masks and regenerates unsupported predictions.

<p align="center">
  <a href="assets/rollout.png"><img src="assets/rollout.png" width="100%" alt="A MiniBehavior rollout showing two reciprocal checks during the step where the agent picks up a hamburger"></a>
  <br>
  <em>At step 10, the emerging frame leads RecWM to replace “move right” with “pick up” before it finishes generating the frame.</em>
</p>

<details>
<summary><strong>Inside a decoding step</strong> · Action and image revisions</summary>

<p align="center">
  <a href="assets/reciprocal-checks.png"><img src="assets/reciprocal-checks.png" width="100%" alt="Denoising traces for MiniBehavior and ReCon showing which action and image tokens RecWM re-masks"></a>
</p>

In **MiniBehavior**, the action check rejects “move left” twice before the model predicts “pick up.” In **ReCon**, RecWM keeps the action and refines uncertain regions of the street scene.

</details>

---

## Installation

```bash
git clone https://github.com/F1y1113/RecWM.git
cd RecWM
conda env create -f environment.yml
conda activate recwm
```

Download the [Lumina-DiMOO base checkpoint](https://huggingface.co/Alpha-VLLM/Lumina-DiMOO/tree/f014549e17679e41b119959754cdd9320af9bdc8), tokenizer and image codec.

```bash
huggingface-cli download Alpha-VLLM/Lumina-DiMOO --revision f014549e17679e41b119959754cdd9320af9bdc8 --include 'config.json' 'tokenizer.json' 'model*.safetensors*' 'vqvae/config.json' 'vqvae/*.safetensors' --local-dir weights/Lumina-DiMOO
```

## Data

The train and test directories contain complete sample episodes for inspecting the data format and debugging. Eight Gaming episodes cover all five Global and three Ego settings. Six Navigation episodes come from ReCon and GoStanford. Each sample includes the original frames, an instruction, and an action with four reasoning fields per step. [Train samples](data/recwm/train) · [Test samples](data/recwm/test) · [Sources and episode format](data/README.md) · [Prompts and action spaces](cfg/domains.json)

## Training

<details>
<summary><strong>Training diagram</strong> · Forward, reverse and joint prediction</summary>

<p align="center">
  <a href="assets/training.png"><img src="assets/training.png" width="620" alt="Masking patterns for forward and reverse prediction in Stage 1 and joint prediction in Stage 2"></a>
</p>

</details>

### Stage 1 · Forward and reverse prediction

Starting from Lumina-DiMOO, RecWM learns to predict the next frame given the action and to infer the action given the next frame. The forward and reverse sampling ratio defaults to 1:1 and is set by `stage1_mix` in [cfg/train.json](cfg/train.json).

```bash
bash train_stage1.sh
```

### Stage 2 · Joint prediction

Stage 2 continues from `weights/stage1/final/` and jointly predicts reasoning, actions and the next observation.

```bash
bash train_stage2.sh --carry-stage1-optimizer
```

The [training launcher](train.sh) starts one process per GPU and defaults to four. Append `--num-processes N` to either command to use N GPUs, or `--num-processes 1` for a single GPU.

## Inference

Evaluate the Stage 2 checkpoint on the test split. To override its saved decoding settings, pass `--inference-config cfg/inference.json`.

```bash
bash eval.sh --weights weights/stage2/final --data data/recwm --split test --output results
```

The default report in `results/metrics.json` covers SR, SPL, and both final and rollout FID and DreamSim. Add `--visualize` to save the generated frames, actions and reasoning. See which samples support alternative-action replay in the [replay guide](data/README.md#planning-references-and-replay).

### Optional GPT scoring

To score Consistency (Cons.) and Reasoning Grounding (RG), set `OPENAI_API_KEY` in your shell. Paste the key at the `read` line and press Enter. Replace `YOUR_VISION_MODEL` with a model that accepts images and returns JSON. [API key setup](https://developers.openai.com/api/docs/quickstart)

```bash
python -m pip install openai
read -rs OPENAI_API_KEY
export OPENAI_API_KEY
bash eval.sh --weights weights/stage2/final --data data/recwm --split test --output results/judged --gpt-judge --judge-model YOUR_VISION_MODEL
```

## Custom inference

Pass a single `episode.json` to generate its rollout. This command saves the predicted observations, actions and reasoning under `results/hamburger/`. For your own episode, provide the instruction and context frames in the [episode format](data/README.md#episode-format).

```bash
bash eval.sh --weights weights/stage2/final --episode data/recwm/test/global_gaming/hamburger_grid6_traj0298/episode.json --output results/hamburger
```

---

## Visual Results

### Gaming

<p align="center">
  <a href="assets/gaming.png"><img src="assets/gaming.png" width="100%" alt="Selected rollout steps comparing RecWM and four baselines with ground truth on three global-grid tasks"></a>
  <br>
  <em>Actions and predicted observations at selected steps in Maze, FrozenLake and MiniBehavior.</em>
</p>

### Navigation

<p align="center">
  <a href="assets/navigation.png"><img src="assets/navigation.png" width="100%" alt="Outdoor and indoor navigation examples with predicted observations and trajectories plotted against ground truth"></a>
  <br>
  <em>Predicted first-person views and corresponding trajectories for outdoor and indoor navigation.</em>
</p>

---

## Citation

If you use RecWM in your research, please cite our paper.

```bibtex
@article{dong2026reciprocal,
  title={Reciprocal World Models: Mutual Refinement of Planning and Imagination},
  author={Dong, Yifei and Wu, Fengyi and Sha, Yetong and Kong, Lingdong and Chow, Wei and Dai, Qi and Li, Jiachen and Leung, Karen and Cheng, Zhi-Qi},
  journal={arXiv preprint arXiv:2611.41827},
  year={2026}
}
```

## Acknowledgments

RecWM builds on [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO). The bundled backbone files are covered by the [upstream license](recwm/lumina/UPSTREAM.md).
