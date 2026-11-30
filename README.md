<h1 align="center">RecWM</h1>
<p align="center"><strong>Reciprocal World Models: Mutual Refinement of Planning and Imagination</strong></p>

Given a language instruction and visual observations, RecWM predicts reasoning, actions and future frames for gaming and navigation. During inference, reciprocal decoding (RecD) checks each proposed action against the partially generated frame and refines low-confidence image tokens.

[Installation](#installation) · [Data](#data) · [Training](#training) · [Inference](#inference) · [Custom inference](#custom-inference)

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

**Stage 1** starts from Lumina-DiMOO. The forward and reverse sampling ratio defaults to 1:1 and is set by `stage1_mix` in [cfg/train.json](cfg/train.json).

```bash
bash train_stage1.sh
```

**Stage 2** continues from `weights/stage1/final/` and jointly predicts reasoning, actions and the next observation.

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

## Acknowledgments

RecWM builds on [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO). The bundled backbone files are covered by the [upstream license](recwm/lumina/UPSTREAM.md).
