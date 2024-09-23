unset LD_LIBRARY_PATH

conda activate mam

torchrun --standalone --nproc_per_node=4 --master_port 1221 main_pretrain.py \
    --batch_size 512 \
    --model arm_base_pz16 \
    --norm_pix_loss \
    --epochs 200 \
    --warmup_epochs 40 \
    --blr 1.5e-4 --weight_decay 0.05 \
    --data_path $LPAI_INPUT_DATASET_0 --output_dir ./mix_4/

cd ./Finetuning

torchrun --standalone --nproc_per_node 8 main_finetune.py --batch_size 256 \
    --model arm_base_pz16 --finetune ../mix_4/checkpoint-199.pth \
    --epochs 100 --global_pool True \
    --blr 5e-4 --layer_decay 0.65 --ema_decay 0.99992 \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
    --dist_eval --data_path $LPAI_INPUT_DATASET_0 --output_dir ./mix_4_finetune/