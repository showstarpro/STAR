torchrun --standalone --nproc_per_node 4 main_finetune.py --batch_size 256 \
    --model arm_base_pz16 --finetune $LPAI_OUTPUT_DATA_0/out_b/checkpoint-199.pth \
    --epochs 100 --global_pool True \
    --blr 5e-4 --layer_decay 0.65 --ema_decay 0.99992 \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
    --dist_eval --data_path $LPAI_INPUT_DATASET_0 --output_dir $LPAI_OUTPUT_DATA_0/out_finetune_b/