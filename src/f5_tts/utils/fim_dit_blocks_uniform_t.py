"""Select the `fim_dit_blocks_mlp` DiT blocks with a Fisher taken over uniform flow times instead of a random t.

Same profiling as `FimDitBlocksMlpStrategy` during single-shot unlearning (pretrained model, same config, losses,
dataloader and block ranking), except that every profiling batch is evaluated at each t in {0.1, 0.2, ..., 1.0}
and the Fisher is the mean squared gradient over all (batch, t) pairs. Nothing is trained or saved; the script
ends by printing the selected blocks.

    python3 -m f5_tts.utils.fim_dit_blocks_uniform_t --config_name F5TTS_v1_Base_unlearn
"""

import argparse
import os
from contextlib import contextmanager
from importlib.resources import files

import hydra
import torch
from omegaconf import OmegaConf

import f5_tts.model.finetune_strategies.fim_dit_blocks_mlp as fim_dit_blocks_mlp
from f5_tts.model import CFM, TrainerUnlearn
from f5_tts.model.dataset import load_dataset
from f5_tts.model.finetune_strategies import FimDitBlocksMlpStrategy
from f5_tts.model.finetune_strategies._fisher_profiling import select_loss
from f5_tts.model.utils import get_tokenizer, seed_everything

TIMES = [i / 10 for i in range(1, 11)]


@contextmanager
def fixed_time(t: float):
    """Make CFM's `torch.rand((batch,), ...)` flow-time draw return t (no other torch.rand runs in its forwards)."""
    rand, calls = torch.rand, []

    def full_t(size, **kwargs):
        calls.append(size)
        return torch.full(size, t, **kwargs)

    torch.rand = full_t
    try:
        yield
    finally:
        torch.rand = rand
    assert calls, "CFM no longer samples time with torch.rand; fixed_time had no effect"


def compute_fisher_uniform_t(trainer, unwrapped_model, scored_names, *, profile_steps, loss_source, log_prefix):
    """Drop-in for `compute_fisher` that backprops every batch once per t in TIMES instead of once at a random t."""
    method = trainer._pretrain_unlearn_method
    print(
        f"[{log_prefix}] profiling diagonal empirical Fisher for {profile_steps} steps x {len(TIMES)} times "
        f"(method={method}, loss_source={loss_source}, tracked_tensors={len(scored_names)})"
    )
    dataloader = trainer.create_dataloader(
        trainer._pretrain_dataset,
        num_workers=trainer._pretrain_num_workers,
        resumable_with_seed=trainer._pretrain_resumable_with_seed,
        augment=False,
    )
    dataloader = trainer.accelerator.prepare(dataloader)

    scored = set(scored_names)
    params = [(name, p) for name, p in unwrapped_model.named_parameters() if name in scored]
    fisher_sums: dict[str, torch.Tensor] = {}
    effective_terms = 0

    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    for _, batch in zip(range(profile_steps), dataloader):
        for t in TIMES:
            with fixed_time(t):
                retain_loss, forget_loss = trainer._compute_pre_grad_losses(batch, method)
            # loss = select_loss(trainer, method, retain_loss, forget_loss, loss_source)
            # loss = select_loss(trainer, method, retain_loss, forget_loss, "retain")
            # loss = select_loss(trainer, method, retain_loss, forget_loss, "forget")
            loss = select_loss(trainer, "TGU", retain_loss, forget_loss, "loss_source")
            if not loss.requires_grad:
                continue
            trainer.accelerator.backward(loss)

            has_any_grad = False
            for name, p in params:
                if p.grad is None:
                    continue
                grad_sq = (p.grad.detach() ** 2).to(dtype=torch.float64)
                fisher_sums[name] = fisher_sums[name] + grad_sq if name in fisher_sums else grad_sq
                has_any_grad = True
            effective_terms += has_any_grad
            trainer.optimizer.zero_grad(set_to_none=True)
    trainer.release_dataloader(dataloader)

    if effective_terms == 0:
        return None
    return {name: s / effective_terms for name, s in fisher_sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_name", default="F5TTS_v1_Base_unlearn", help="single-shot unlearning config")
    args = parser.parse_args()

    os.chdir(str(files("f5_tts").joinpath("../..")))  # repo root, like the training entrypoints
    cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{args.config_name.removesuffix('.yaml')}.yaml")))
    cfg.pop("hydra", None)  # its ${now:} resolver only exists under Hydra
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    seed_everything(cfg.unlearn.random_seed)

    unlearn_methods = [m for m, p in cfg_dict["unlearn"]["unlearn_methods"].items() if p["use"]]
    assert len(unlearn_methods) == 1, "A single unlearning method can be in use at a time"
    unlearn_method = unlearn_methods[0]

    tokenizer = cfg.model.tokenizer
    tokenizer_path = cfg.model.tokenizer_path if tokenizer == "custom" else cfg.datasets.name
    vocab_char_map, vocab_size = get_tokenizer(tokenizer_path, tokenizer)
    model_cls = hydra.utils.get_class(f"f5_tts.model.{cfg.model.backbone}")

    def build_cfm():
        return CFM(
            transformer=model_cls(
                **cfg_dict["model"]["arch"], text_num_embeds=vocab_size, mel_dim=cfg.model.mel_spec.n_mel_channels
            ),
            mel_spec_kwargs=cfg_dict["model"]["mel_spec"],
            vocab_char_map=vocab_char_map,
        )

    trainer = TrainerUnlearn(
        build_cfm(),
        build_cfm(),
        epochs=cfg.optim.epochs,
        learning_rate=cfg.optim.learning_rate,
        teacher_path=cfg.ckpts.pretrained_path,
        batch_size_per_gpu=cfg.datasets.batch_size_per_gpu,
        batch_size_type=cfg.datasets.batch_size_type,
        max_samples=cfg.datasets.max_samples,
        logger=None,
        mel_spec_type=cfg.model.mel_spec.mel_spec_type,
        model_cfg_dict=cfg_dict,
        unlearn_params=cfg_dict["unlearn"]["unlearn_methods"][unlearn_method],
        forget_speakers=cfg_dict["unlearn"]["forget_speakers"],
    )
    trainer.load_pretrained_checkpoint(trainer.teacher)
    trainer.load_pretrained_checkpoint(trainer.model)

    trainer._pretrain_dataset = load_dataset(
        cfg.datasets.name,
        tokenizer,
        dataset_type="CustomUnlearningDataset",
        mel_spec_kwargs=cfg_dict["model"]["mel_spec"],
        forget_speakers=cfg_dict["unlearn"]["forget_speakers"],
    )
    trainer._pretrain_num_workers = cfg.datasets.num_workers
    trainer._pretrain_resumable_with_seed = cfg.unlearn.random_seed
    trainer._pretrain_unlearn_method = unlearn_method

    # Reuse the strategy's ranking/selection as-is, only swapping in the uniform-t Fisher.
    fim_dit_blocks_mlp.compute_fisher = compute_fisher_uniform_t
    strategy = FimDitBlocksMlpStrategy({**cfg_dict["model"]["finetune"]["fim_dit_blocks_mlp"], "log_wandb": False})
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    strategy.apply(unwrapped, trainer=trainer)

    assert not all(p.requires_grad for p in unwrapped.parameters()), "FIM profiling did not select any blocks"
    blocks = sorted(
        {
            int(m.group(1))
            for name, p in unwrapped.named_parameters()
            if p.requires_grad and (m := strategy._block_index_re.search(name))
        }
    )
    print(f"Selected DiT blocks (uniform t in {TIMES}): {blocks}")


if __name__ == "__main__":
    main()
