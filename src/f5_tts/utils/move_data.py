import os
import shutil

src_path = "/home/catalin.ciocirlan/phd/tts-unlearning/results"
dest_path = "/alpha/catalin.ciocirlan/tts_unlearning/results"

dirs_to_move = [
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_continual_SGU_oversampling_full_finetune_no_ewc_load_from_ema_different_order_4_epochs_v2",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_continual_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_ewc_fim_1_load_from_ema_different_speaker_order_4_epochs",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_continual_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_no_ewc_load_from_ema_different_speaker_order_4_epochs",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_always_retain_and_forget_loss_type_1_forget_ratio_0.2_4_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_always_retain_and_forget_loss_type_2_forget_ratio_0.2_4_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_always_retain_and_forget_loss_type_2_forget_ratio_1.0_4_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_always_retain_and_forget_torchjd_4_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_no_oversampling_4_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_retain_undersample_620_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_retain_undersample_forget_0.5_620_epochs_last",
    "F5TTS_v1_Base_vocos_pinyin_LibriTTS_100_train_intra_speaker_split_0.2_SGU_oversampling_svdiff_u_top64_plus_fim_dit_blocks_mlp_v1_top_11_blocks_retain_undersample_forget_0.5_620_epochs_v2_last",
]

dirs_to_move = list(dict.fromkeys(dirs_to_move))  # Remove duplicates, keep order


def merge_move(src_dir, dest_dir):
    """Move files from src_dir into an existing dest_dir, skipping files that already exist there."""
    skipped = 0
    for root, _, files in os.walk(src_dir):
        rel_root = os.path.relpath(root, src_dir)
        dest_root = os.path.normpath(os.path.join(dest_dir, rel_root))
        os.makedirs(dest_root, exist_ok=True)
        for file in files:
            src_file = os.path.join(root, file)
            dest_file = os.path.join(dest_root, file)
            if os.path.exists(dest_file):
                skipped += 1
                continue
            shutil.move(src_file, dest_file)

    # Remove now-empty source directories (bottom-up); non-empty ones (skipped files) are kept
    for root, _, _ in os.walk(src_dir, topdown=False):
        try:
            os.rmdir(root)
        except OSError:
            pass
    return skipped


os.makedirs(dest_path, exist_ok=True)

for i, dir_name in enumerate(dirs_to_move):
    print(f"[{i + 1} / {len(dirs_to_move)}] {dir_name}")
    src_dir = os.path.join(src_path, dir_name)
    dest_dir = os.path.join(dest_path, dir_name)

    if not os.path.isdir(src_dir):
        print(f"  Source '{src_dir}' does not exist. Skipping.")
        continue

    if not os.path.exists(dest_dir):
        # Whole-directory move (copy + delete across filesystems)
        shutil.move(src_dir, dest_dir)
        print(f"  Moved to '{dest_dir}'.")
    else:
        skipped = merge_move(src_dir, dest_dir)
        msg = f"  Merged into existing '{dest_dir}'."
        if skipped:
            msg += f" {skipped} file(s) already existed at destination and were left in '{src_dir}'."
        print(msg)
