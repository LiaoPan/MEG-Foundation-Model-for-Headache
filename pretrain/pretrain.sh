cd your path 
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 \
--master_port=2425 --use_env train_mae.py --log_opt 1 --run_name new_meg306_3coord32_splitbysubj \
--num_parcs 306 --batch_size 4 --test_batch_size 4 --update_bs 32 --use_coord 1 \
--save_freq 5 --lr 5e-5 --min_lr 1e-6 --de_embed_option 1 --depth 12 \
--load_name meg306_3coord32_splitbysubj
