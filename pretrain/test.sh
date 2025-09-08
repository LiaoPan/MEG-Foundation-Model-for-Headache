cd your path 

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 --master_port=2410 \
--use_env test_model.py --log_opt 0 \
--test_model_folder new_meg306_3coord32_splitbysubj --test_checkpoint 495_0.2985658060680044_checkpoint.pth \
--num_parcs 306 --test_batch_size 16 --de_embed_option 1 --depth 12 --mask_ratio 0.2 --test 0 --attn_map 1