export CUDA_VISIBLE_DEVICES=4,5,6,7

# ------------------------------------finetune----------------------------
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name finetune_4class_MR0.5_alltoken_1s_tiny --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 1 --encoder_decay 0.05 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--model_path meg_lm/results/meg_pretrain_MR0.5/new_meg306_3coord32_splitbysubj_768 --checkpoints 45_0.7373413544434767_checkpoint.pth \
--depth 4 --embed_dim 768 --num_heads 4

python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name finetune_4class_MR0.5_alltoken_1s --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 1 --encoder_decay 0.05 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--model_path meg_lm/results/meg_pretrain_MR0.5/new_meg306_3coord32_splitbysubj --checkpoints 245_0.30122001873368914_checkpoint.pth \
--depth 12 --only_cls 0 --drop 0.1 --attn_drop 0.1 --drop_path 0.1


python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name finetune_4class_MR0.2_alltoken_1s --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 1 --encoder_decay 0.05 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--model_path meg_lm/results/meg_pretrain_MR0.2/new_meg306_3coord32_splitbysubj --checkpoints 495_0.2985658060680044_checkpoint.pth \
--depth 12

python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name finetune_4class_MR0.8_alltoken_1s --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 1 --encoder_decay 0.05 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--model_path meg_lm/results/meg_pretrain_MR0.8/new_meg306_3coord32_splitbysubj --checkpoints 230_0.6922157051471564_checkpoint.pth \
--depth 12

# ------------------------------------mae----------------------------
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name mae_4class_alltoken_1s_tiny  --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 0 --encoder_decay 1 --weight_decay 5e-5 --num_epoch 10 --drop_path 0 \
--depth 4 --embed_dim 768 --num_heads 4 --only_cls 0

python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name mae_4class_alltoken_1s  --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 0 --encoder_decay 1 --weight_decay 5e-5 --num_epoch 10 --drop_path 0 \
--depth 12 --only_cls 0

# ------------------------------------vit----------------------------
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name vit_4class_alltoken_1s  --log_opt 1 --num_parcs 306 --batch_size 8 --test_batch_size 8 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 0 --encoder_decay 1 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--depth 12 --only_cls 0 --model_name vit

# ------------------------------------lstm----------------------------
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name lstm_4class_alltoken_1s  --log_opt 1 --num_parcs 306 --batch_size 8 --test_batch_size 8 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 0 --encoder_decay 1 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--depth 12 --only_cls 0 --model_name lstm

# ------------------------------------mlp----------------------------
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name mlp_4class_alltoken_1s  --log_opt 1 --num_parcs 306 --batch_size 8 --test_batch_size 8 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 0 --encoder_decay 1 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--depth 12 --only_cls 0 --model_name mlp