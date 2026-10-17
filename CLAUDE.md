# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A research fork of F5-TTS (`src/f5_tts`, upstream README still at the root) used for **speaker unlearning in zero-shot TTS**: making the pretrained `F5TTS_v1_Base` model stop cloning the voices of chosen "forget" speakers while keeping zero-shot quality on "retain" speakers. The unlearning objectives come from Kim et al., *Do Not Mimic My Voice: Speaker Identity Unlearning for Zero-Shot Text-to-Speech* (ICML 2025, arXiv 2507.20140), which introduces both SGU (Sample-Guided Unlearning) and TGU (Teacher-Guided Unlearning) plus the spk-ZRF metric. This repo's own contributions are the parameter-efficient fine-tuning strategies and the continual (sequential) unlearning framework. The paper draft's LaTeX sections live in `paper/`.

Results and experiment tables are tracked in the Google Sheet https://docs.google.com/spreadsheets/d/1cGtEwhxMnKf-Xl06xlYb0qFmr1ZhJfMktPugu0LNmEs (tabs: "Finetuning experiments", "SGU loss computation variations", "Retain Undersample experiments", "Continual Unlearning results", …). New experiment rows use the metric columns of that sheet.

## Commands

The package is installed editable (`pip install -e .`, plus `pip install -e .[eval]` for the eval metrics). There is no unit-test suite; `tests/` only holds sample wavs. Linting runs through pre-commit (ruff check, black and isort at line length 120, autoflake):

```bash
pre-commit run --all-files
```

Single-shot unlearning (Hydra config name from `src/f5_tts/configs/`; use `accelerate launch` for multi-GPU):

```bash
python3 -m f5_tts.train.unlearn --config-name F5TTS_v1_Base_unlearn.yaml
```

Continual unlearning (one forget speaker per step, in the order of `unlearn.forget_speakers`):

```bash
python3 -m f5_tts.train.unlearn_continual --config-name F5TTS_v1_Base_unlearn_continual.yaml
```

Inference on the LibriTTS validation split. `--expname` is a **config name**: the checkpoint dir and forget speakers are read from that YAML. Pass `--svdiff` / `--svdiff_uv` for single-shot checkpoints trained with an SVD strategy:

```bash
python3 -m f5_tts.eval.eval_libritts_infer_batch --expname F5TTS_v1_Base_unlearn --ckptstep last --processed_libritts_dataset_path <LibriTTS>/train-clean-100_val_intra_speaker_split_0.2/
```

Metrics: `--eval_task` is one of `sim | wer | spk-ZRF | diversity | utmosv2 | delta_sim | sim_gt_matching`. Every task reports `retain_avg` and `forget_avg`, using `--config_name` (default `F5TTS_v1_Base_unlearn`) to know which speakers are forgotten:

```bash
python3 -m f5_tts.eval.eval_libritts --eval_task sim --gen_wav_dir <results dir> --processed_libritts_path <LibriTTS split>
```

`src/f5_tts/remote/local_eval.sh` runs all metrics in sequence. The continual counterparts are `eval/eval_libritts_infer_batch_continual.py` and `eval/eval_libritts_continual.py`, which loop over every step checkpoint. `commands.txt` has full worked examples with real paths. Cluster runs use the SLURM scripts in `src/f5_tts/remote/` (and `remote/continual/`). They are submitted from inside `src/f5_tts` (paths like `./train/unlearn.py`, logs in `./remote/logs/`).

## Architecture

### Unlearning methods (`unlearn.unlearn_methods`, exactly one `use: True`)
- **TGU** (`TrainerUnlearn.train_TGU`): a frozen **teacher** (pretrained `CFM`) samples an unconditioned, no-reference-audio generation for each forget utterance. `CFM.forward_unlearn(forget=True, flow_inp=...)` then trains the student to flow toward that random-voice output instead of the forget speaker. Retain samples use the normal flow-matching loss. `lambda` weights retain against forget.
- **SGU** (`TrainerUnlearn.train_SGU`): the forget mel is concatenated with a retain mel, and `CFM.forward_unlearn_SGU` masks and predicts the whole retain segment. In effect: given a forget-speaker prompt, produce a retain speaker's voice. Each step optimizes the forget loss with probability `forget_ratio`, otherwise the retain loss. `always_retain_and_forget` switches to a combined loss `L_r + forget_ratio·L_f`. `use_torchjd` (Jacobian descent, UPGrad) requires `always_retain_and_forget: True`. SGU **requires** `datasets.batch_size_type: balanced_unlearn_sample` (`BalancedUnlearningSampleBatchSampler` in `model/dataset.py`, which pairs forget and retain samples, optionally oversampling forget).

Data comes from `CustomUnlearningDataset`, which needs a `speaker_id` column. It is produced by `train/datasets/prepare_libritts_unlearning.py` from an intra-speaker train/val split (`utils/split_dataset_intra_speaker.py`). The usual dataset is `data/LibriTTS_100_train_intra_speaker_split_0.2_pinyin`, and speaker 196 is the default forget speaker.

### Fine-tuning strategies (`model.finetune.*`, `model/finetune_strategies/`)
`build_finetune_strategy` (factory.py) turns the config into a `FineTuningStrategy`. When several are enabled it builds a `CompositeStrategy` applied in the fixed order **[freezer, selector, SVD]**:
- freezer (at most one): `diffit` (bias/norm/gamma, v1–v6; it also changes the DiT constructor via `diffit=True`), `dit_blocks_mlp` (FFN + `attn.to_out` in the listed blocks, v1; v2 adds q/k/v), `fim_dit_blocks_mlp` (picks the top-K blocks by aggregated Fisher, then applies the dit_blocks_mlp filter).
- selector (at most one): `fim`, which keeps the top-k tensors (`granularity: layer`) or top-k elements via grad hooks (`weight`). `weight` granularity cannot be combined with SVD strategies.
- SVD (at most one): `svdiff` (trains `delta_S` on the singular values) or `svdiff_uv` (additive `delta_U`/`delta_V` via `torch.nn.utils.parametrize`). Its pre-training hook profiles mean |grad| per column and keeps `pre_grad_top_k` columns trainable through grad masks.

Each later stage only touches parameters still `requires_grad=True` after the earlier stages. For example, SVD parametrization is registered only on weights the freezer/FIM left trainable. Strategies hook in through `apply()` (called right after the pretrained checkpoint loads) and `run_pre_training_hook()` (Fisher and gradient profiling, using `TrainerUnlearn._compute_pre_grad_losses`). If they change the trainable set they set `requires_optimizer_reset`. Shared Fisher code lives in `_fisher_profiling.py`. The arg-validation asserts in `train/unlearn.py` / `unlearn_continual.py` mirror the factory's rules, so update both when adding a strategy.

Single-shot checkpoints from an SVD strategy store the parametrized keys (`...parametrizations.weight.original` + U/S/Vh/delta). That is why inference needs `--svdiff` / `--svdiff_uv`.

### Continual unlearning (`TrainerUnlearnContinual`, `model/continual_utils.py`)
- Subclasses `TrainerUnlearn` without modifying it. Single-shot runs must stay bit-identical, and step 1 of a chain follows the single-shot code path exactly.
- Each step (`step{NN}_spk{id}`) re-runs the full single-shot algorithm with a fresh optimizer, EMA and LR schedule. It starts from the previous step's final checkpoint, the EMA payload when `continual.init_from_ema` is set.
- At the start of each step the model is de-parametrized (`strip_parametrizations`), so FIM/SVD selection is recomputed on the current weights. Every continual checkpoint is **materialized** (`materialized_state_dict` bakes the deltas into plain `.weight`), so it loads with stock loaders and needs no svdiff flags.
- `build_step_dataset` makes the current speaker the only forget speaker. Earlier forget speakers are always dropped. Future forget speakers are dropped too unless `include_future_forget_speakers_in_retain` is set.
- An optional EWC term (`continual.lambda`, `fisher`, `anchor`, …) acts on the step's *trainable* parameters (the SVD deltas under svdiff), anchored at their step-start or pretrained values. `fisher_loss_source: retain` keeps the current forget speaker out of the Fisher.
- `continual.resume` skips steps whose final checkpoint already exists. `TRACKED_CONTINUAL_SETTINGS` are stored in checkpoint metadata and a mismatch on resume triggers a warning. The naming helpers at the bottom of `continual_utils.py` are shared by the trainer, inference and eval scripts, so change them in one place.

### Config and path conventions
- Training entrypoints `chdir` to the repo root. Checkpoints go to `ckpts.save_dir`, which encodes the experiment in its name, and `ckpts.pretrained_path` points at `ckpts/pretrained/F5TTS_v1_Base/pretrained_model_1250000.safetensors`. Logging goes to the W&B project `F5-TTS-Unlearning`.
- The eval scripts re-read the YAML at eval time (`save_dir`, `forget_speakers`). Editing a config after training changes which checkpoint is evaluated and which speakers count as forget.
- Generated wavs land in `results/<save_dir name>_<ckptstep>/<testset>/seed42_euler_nfe32_vocos_ss-1_cfg2.0_speed1.0/`. `delta_sim` and `spk-ZRF` additionally need the pretrained model's generations and cached ECAPA embeddings under `results/`.
- Metric direction (as in the sheet): retain SIM/UTMOS higher is better and forget SIM lower is better; WER lower is better; Delta-SIM is near 0 for retain and high for forget.
