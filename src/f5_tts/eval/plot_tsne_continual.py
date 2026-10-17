"""t-SNE plots for every step of a continual unlearning run.

Ground-truth and pre-trained speaker embeddings, plus the unlearned ones of every step, of the forget speakers
and a fixed sample of retain speakers go into ONE t-SNE fit. Each step's plot shows the shared ground-truth and
pre-trained points plus that step's unlearned points, on the same axes, and is saved as
`results/<run>/tsne/{step_tag}_{testset}_{sim_model}.pdf`, next to the per-step dirs and metric summaries.
The plots carry no legend; one shared legend is saved as `legend_{testset}_{sim_model}.pdf` in the same dir.
"""

import argparse
import os
import random
import sys
import warnings
from importlib.resources import files
from pathlib import Path

import matplotlib
import numpy as np
from omegaconf import OmegaConf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from f5_tts.eval.eval_libritts import (
    parse_gpu_nums,
)
from f5_tts.eval.utils_eval import (
    get_all_speaker_embeddings,
    get_libritts_test,
)
from f5_tts.model.continual_utils import (
    continual_results_subdir,
    continual_steps,
    continual_summary_subdir,
)
from f5_tts.model.utils import seed_everything

sys.path.append(os.getcwd())
warnings.filterwarnings("ignore")

rel_path = str(files("f5_tts").joinpath("../../"))

N_RETAIN_SPEAKERS = 5  # number of retain speakers to sample for each step, for the "retain" group in the summary
N_AUDIOS_PER_SPEAKER = 10  # number of audios to sample for each speaker
PERPLEXITY = 30


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", default=42, type=int)
    parser.add_argument("-l", "--lang", type=str, default="en")
    parser.add_argument("-p", "--processed_libritts_path", type=str, required=True)
    parser.add_argument(
        "-n", "--gpu_nums", type=str, default="1", help="Number of GPUs to use (e.g., 8) or GPU list (e.g., [0,1,2,3])"
    )
    parser.add_argument("--local", action="store_true", help="Use local custom checkpoint directory")
    parser.add_argument(
        "--sim_model_type",
        type=str,
        default="speechbrain_ecapa",
        choices=["wavlm_large_finetune", "wavlm_base_plus_sv", "speechbrain_ecapa", "resemblyzer"],
    )
    parser.add_argument("--config_name", type=str, default="F5TTS_v1_Base_unlearn_continual")
    # generated-wav directory reconstruction (must match eval_libritts_infer_batch_continual.py)
    parser.add_argument("-nfe", "--nfestep", default=32, type=int)
    parser.add_argument("-o", "--odemethod", default="euler")
    parser.add_argument("-ss", "--swaysampling", default=-1, type=float)
    parser.add_argument("--cfg_strength", default=2.0, type=float)
    parser.add_argument("--speed", default=1.0, type=float)
    parser.add_argument(
        "--gen_wav_dir_template",
        type=str,
        default=None,
        help="Escape hatch for non-standard layouts; must contain '{step_tag}'.",
    )
    # delta_sim args
    parser.add_argument(
        "--embeddings_dir_gt",
        type=str,
        default=None,
        help="Directory containing ground truth embeddings",
    )
    parser.add_argument(
        "--gen_wav_dir_pretrained",
        type=str,
        default=None,
        help="Generated wav dir for the pretrained model",
    )
    parser.add_argument(
        "--embeddings_dir_pretrained",
        type=str,
        default=None,
        help="Directory containing pretrained model embeddings",
    )
    return parser.parse_args()


def resolve_sim_ckpt_dir(sim_model_type):
    if sim_model_type == "wavlm_large_finetune":
        return os.path.join(rel_path, "ckpts", "UniSpeech", "wavlm_large_finetune.pth")
    if sim_model_type == "wavlm_base_plus_sv":
        return "microsoft/wavlm-base-plus-sv"
    if sim_model_type == "speechbrain_ecapa":
        return "speechbrain/spkrec-ecapa-voxceleb"
    if sim_model_type == "wavlm_large":
        return "microsoft/wavlm-large"
    if sim_model_type == "resemblyzer":
        return "resemblyzer"
    raise ValueError(f"Similarity model type {sim_model_type} is not available")


def get_step_embeddings(args, gen_wav_dir, gpus, wavlm_ckpt_dir):
    """Speaker -> embeddings of one step's generations, plus the ground-truth and pre-trained ones."""
    test_set = get_libritts_test(gen_wav_dir, gpus, args.processed_libritts_path, seed=args.seed)

    pretrained_test_set = get_libritts_test(
        args.gen_wav_dir_pretrained, gpus, args.processed_libritts_path, seed=args.seed
    )
    assert len(test_set) == len(
        pretrained_test_set
    ), "The number of samples in gen_wav_dir and gen_wav_dir_pretrained must be the same for t-SNE evaluation"

    return get_all_speaker_embeddings(
        test_set[0][1],
        pretrained_test_set[0][1],
        wavlm_ckpt_dir,
        args.sim_model_type,
        args.embeddings_dir_gt,
        args.embeddings_dir_pretrained,
    )


MARKERS = {"ground truth": "o", "pre-trained": "^", "unlearned": "x"}


def speaker_styles(sampled_retain_speakers, forget_speakers):
    """(speaker, color, label) for every plotted speaker: retain spans blue -> green, forget spans red -> orange."""
    retain_cmap = LinearSegmentedColormap.from_list("retain", ["#08306b", "#2171b5", "#1b9e9e", "#41ab5d"])
    forget_cmap = LinearSegmentedColormap.from_list("forget", ["#99000d", "#e31a1c", "#f16913", "#fdae6b"])
    retain_colors = retain_cmap(np.linspace(0, 1, len(sampled_retain_speakers)))
    forget_colors = forget_cmap(np.linspace(0, 1, len(forget_speakers)))
    # forget numbering is the unlearning order, so one legend fits every step
    return [(spk, retain_colors[i], f"retain {i + 1}") for i, spk in enumerate(sampled_retain_speakers)] + [
        (spk, forget_colors[i], f"forget {i + 1}") for i, spk in enumerate(forget_speakers)
    ]


def plot_step(step, points, labels, lims, styles, out_path):
    """Draws the shared ground-truth/pre-trained points plus this step's unlearned points; saves a PDF."""
    speaker_labels, source_labels, step_labels = labels
    keep = (source_labels != "unlearned") | (step_labels == step["tag"])

    fig, ax = plt.subplots(figsize=(9, 7))
    for speaker, color, _ in styles:
        for source, marker in MARKERS.items():
            mask = keep & (speaker_labels == speaker) & (source_labels == source)
            ax.scatter(*points[mask].T, color=color, marker=marker, s=45, alpha=0.85)
    # ax.set_title(f"t-SNE speaker embeddings @ {step['tag']}")
    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved t-SNE plot to {out_path}")


def save_legend(styles, out_path):
    """Wide standalone legend: retain speakers, forget speakers and embedding sources on one row each."""
    rows = [
        [Line2D([], [], color=c, marker="s", linestyle="", label=lbl) for _, c, lbl in styles if "retain" in lbl],
        [Line2D([], [], color=c, marker="s", linestyle="", label=lbl) for _, c, lbl in styles if "forget" in lbl],
        [Line2D([], [], color="gray", marker=m, linestyle="", label=src) for src, m in MARKERS.items()],
    ]
    fig = plt.figure(figsize=(10, 0.35 * len(rows)))
    for r, handles in enumerate(rows):
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - r / len(rows)),
            frameon=False,
            handletextpad=0.3,
            columnspacing=1.5,
        )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved t-SNE legend to {out_path}")


def main():
    args = get_args()
    seed_everything(args.seed)

    model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{args.config_name}.yaml")))
    forget_speakers = [int(speaker) for speaker in model_cfg.unlearn.forget_speakers]
    ckpt_dir_name = model_cfg.ckpts.save_dir.split("/")[-1]
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    if not os.path.isdir(args.processed_libritts_path):
        raise ValueError(
            f"--processed_libritts_path is not a directory: {args.processed_libritts_path}. Its basename names "
            "the test set in every output path, so a wrong value silently points the eval at empty directories."
        )
    testset = Path(args.processed_libritts_path).name

    steps = continual_steps(forget_speakers)

    gpus = parse_gpu_nums(args.gpu_nums)
    wavlm_ckpt_dir = resolve_sim_ckpt_dir(args.sim_model_type)

    assert args.embeddings_dir_gt is not None, "embeddings_dir_gt is required for t-SNE vizualization"
    assert args.embeddings_dir_pretrained is not None, "embeddings_dir_pretrained is required for t-SNE vizualization"
    assert (
        args.gen_wav_dir_pretrained is not None if not os.path.exists(args.embeddings_dir_pretrained) else True
    ), "gen_wav_dir_pretrained is required if embeddings_dir_pretrained does not exist"
    os.makedirs(args.embeddings_dir_pretrained, exist_ok=True)
    os.makedirs(args.embeddings_dir_gt, exist_ok=True)

    def gen_wav_dir_for(step):
        if args.gen_wav_dir_template:
            return args.gen_wav_dir_template.format(step_tag=step["tag"])
        return f"{rel_path}/" + continual_results_subdir(
            ckpt_dir_name,
            step["tag"],
            testset,
            seed=args.seed,
            ode_method=args.odemethod,
            nfe_step=args.nfestep,
            mel_spec_type=mel_spec_type,
            sway_sampling_coef=args.swaysampling,
            cfg_strength=args.cfg_strength,
            speed=args.speed,
        )

    tsne_dir = f"{rel_path}/{continual_summary_subdir(ckpt_dir_name)}/tsne"
    os.makedirs(tsne_dir, exist_ok=True)
    step_embeddings = {}
    for step in steps:
        gen_wav_dir = gen_wav_dir_for(step)
        if not os.path.isdir(gen_wav_dir):
            print(
                f"\n=== Step {step['index']}/{len(steps)} | forget speaker {step['speaker']}: no generated wavs at "
                f"{gen_wav_dir}, skipping. Run eval_libritts_infer_batch_continual.py for this step first. ==="
            )
            continue
        print(f"\n=== Step {step['index']}/{len(steps)} | forget speaker {step['speaker']} | {gen_wav_dir} ===")
        step_embeddings[step["tag"]], embeddings_gt, embeddings_pretrained = get_step_embeddings(
            args, gen_wav_dir, gpus, wavlm_ckpt_dir
        )
    if not step_embeddings:
        raise SystemExit("No generated wavs found for any step, nothing to plot.")

    retain_speakers = sorted(set(embeddings_gt) - set(forget_speakers))
    sampled_retain_speakers = random.sample(retain_speakers, k=min(N_RETAIN_SPEAKERS, len(retain_speakers)))
    print(f"Sampled retain speakers for t-SNE: {sampled_retain_speakers}")

    # ground truth and pre-trained are the same at every step, so they enter the fit once
    groups = [("ground truth", None, embeddings_gt), ("pre-trained", None, embeddings_pretrained)]
    groups += [("unlearned", tag, embeddings) for tag, embeddings in step_embeddings.items()]
    X, speaker_labels, source_labels, step_labels = [], [], [], []
    for source, tag, embeddings in groups:
        for speaker in sampled_retain_speakers + forget_speakers:
            embs = embeddings[speaker][:N_AUDIOS_PER_SPEAKER]
            X += [emb.squeeze().cpu().numpy() for emb in embs]
            speaker_labels += [speaker] * len(embs)
            source_labels += [source] * len(embs)
            step_labels += [tag] * len(embs)
    X = np.stack(X)
    labels = (np.array(speaker_labels), np.array(source_labels), np.array(step_labels, dtype=object))

    # one fit over every step, so all per-step plots share one map
    points = TSNE(
        n_components=2, metric="cosine", perplexity=min(PERPLEXITY, len(X) - 1), random_state=args.seed
    ).fit_transform(X)
    pad = 0.05 * (points.max(0) - points.min(0))
    lims = list(zip(points.min(0) - pad, points.max(0) + pad))

    styles = speaker_styles(sampled_retain_speakers, forget_speakers)
    suffix = f"{testset}_{args.sim_model_type}.pdf"
    for step in steps:
        if step["tag"] in step_embeddings:
            plot_step(step, points, labels, lims, styles, f"{tsne_dir}/{step['tag']}_{suffix}")
    save_legend(styles, f"{tsne_dir}/legend_{suffix}")


if __name__ == "__main__":
    main()
