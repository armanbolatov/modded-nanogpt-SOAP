#!/bin/bash
# shampoo_single_sania right: G R^{-1}

torchrun --standalone --nproc_per_node=1 train_gpt2.py \
    --input_bin "data/fineweb10B/fineweb_train_*.bin" \
    --input_val_bin "data/fineweb10B/fineweb_val_*.bin" \
    --model d12 \
    --batch_size 16 \
    --sequence_length 256 \
    --val_loss_every 128 \
    --num_iterations 1000 \
    --weight_decay 0.1 \
    --warmup_iters 250 \
    --warmdown_iters 800 \
    --learning_rate .003 \
    --accumulation 16 \
    --optimizer shampoo_single_sania \
    --shampoo_side right \
    --wandb \
    --wandb_project nanogpt
