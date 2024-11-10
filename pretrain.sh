# unset LD_LIBRARY_PATH

# # >>> conda initialize >>>
# # !! Contents within this block are managed by 'conda init' !!
# __conda_setup="$('/root/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
# if [ $? -eq 0 ]; then
#     eval "$__conda_setup"
# else
#     if [ -f "/root/anaconda3/etc/profile.d/conda.sh" ]; then
#         . "/root/anaconda3/etc/profile.d/conda.sh"
#     else
#         export PATH="/root/anaconda3/bin:$PATH"
#     fi
# fi
# unset __conda_setup
# # <<< conda initialize <<<

# conda activate mam

torchrun --standalone --nproc_per_node=8 --master_port 1221 main_pretrain.py \
    --batch_size 64 \
    --accum_iter 4 \
    --model arm_base_pz16_size \
    --input_size 384 \
    --norm_pix_loss \
    --epochs 100 \
    --warmup_epochs  5 \
    --blr 1.5e-4 --weight_decay 0.05 \
    --cont $LPAI_INPUT_DATA_0/lhp/mam/mix_4num_16zeros/checkpoint-199.pth\
    --data_path $LPAI_INPUT_DATASET_0 --output_dir $LPAI_INPUT_DATA_0/lhp/mam/mix_4num_16zeros_size/

cd ./Finetuning

torchrun --standalone --nproc_per_node 8 main_finetune.py --batch_size 128 \
    --accum_iter 1 \
    --model arm_base_pz16 --finetune $LPAI_INPUT_DATA_0/lhp/mam/mix_4num_16zeros_size/checkpoint-99.pth \
    --epochs 100 --global_pool True \
    --blr 5e-4 --layer_decay 0.65 --ema_decay 0.99992 \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 --mixup 0.8 --cutmix 1.0 \
    --dist_eval --data_path $LPAI_INPUT_DATASET_0 --output_dir $LPAI_INPUT_DATA_0/lhp/mam/mix_4num_16zeros_size_ft/