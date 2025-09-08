import os
import datetime
import wandb
import numpy as np
import time
import torch
import pickle
import random
from sklearn.metrics.pairwise import cosine_similarity

from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
import timm.optim.optim_factory as optim_factory

import sys
sys.path.append('../')
import mae_utils as ut
from config import Config_MAE_MEG
from trainer import NativeScalerWithGradNormCount as NativeScaler
from trainer import bands_test_model
from dataset.meg_dataset import MEGDataset, MEGrecon_Dataset

def max_pooling(input_array, pool_size):
    h, w = input_array.shape
    assert h % pool_size == 0 and w % pool_size == 0, "输入数组尺寸必须是池化尺寸的整数倍"
    output_h = h // pool_size
    output_w = w // pool_size
    output_array = np.zeros((output_h, output_w))
    for i in range(output_h):
        for j in range(output_w):
            output_array[i, j] = np.max(input_array[i*pool_size:(i+1)*pool_size, j*pool_size:(j+1)*pool_size])
    return output_array

def sum_pooling(input_array, pool_size):
    h, w = input_array.shape
    assert h % pool_size == 0 and w % pool_size == 0, "输入数组尺寸必须是池化尺寸的整数倍"
    output_h = h // pool_size
    output_w = w // pool_size
    output_array = np.zeros((output_h, output_w))
    for i in range(output_h):
        for j in range(output_w):
            output_array[i, j] = np.sum(input_array[i*pool_size:(i+1)*pool_size, j*pool_size:(j+1)*pool_size])
    return output_array

def softmax_rowwise(arr):
    arr_exp = np.exp(arr - np.max(arr, axis=1, keepdims=True))
    softmax_result = arr_exp / np.sum(arr_exp, axis=1, keepdims=True)
    normalized_array = np.copy(softmax_result)
    # for i in range(softmax_result.shape[0]):
    #     row_min = np.min(softmax_result[i])
    #     row_max = np.max(softmax_result[i])
    #     if row_max != row_min:  # 避免除以零的情况
    #         normalized_array[i] = (softmax_result[i] - row_min) / (row_max - row_min)
    #     else:
    #         print("row_max = row_min.")
    #         normalized_array[i] = 0  # 如果行中的所有元素相等，设置归一化后的值为0
    return normalized_array

def downsample_attnmap(heads_attnmap):
    num_head, m, _ = heads_attnmap.shape
    ds_heads_attnmap = np.zeros((num_head, m//10+1, m//10+1))
    for head_n in range(num_head):
        ds_heads_attnmap[head_n, 0, 0] = heads_attnmap[head_n, 0, 0]
        ds_heads_attnmap[head_n, 0, 1:] = np.mean(heads_attnmap[head_n, 0, 1:].reshape(m//10, 10), axis=-1)
        ds_heads_attnmap[head_n, 1:, 0] = np.mean(heads_attnmap[head_n, 1:, 0].reshape(m//10, 10), axis=-1)
        ds_heads_attnmap[head_n, 1:, 1:] = np.mean(heads_attnmap[head_n, 1:, 1:].reshape(m//10, 10, m//10, 10), axis=(1,3))
    for head_n in range(num_head):
        # print(ds_heads_attnmap[head_n].shape)
        ds_heads_attnmap[head_n]=softmax_rowwise(ds_heads_attnmap[head_n])
    return ds_heads_attnmap


def main(config):
    '''
    torch.distributed.xxx
    run_example:
    python -m torch.distributed.launch --nproc_per_node=2 --master_port=2424 --use_env train_mae.py
    --nproc_per_node=4:num of GPU used.
    '''
    # # you should select a model to test
    assert config.test_model_folder != None and config.test_checkpoint != None, "Test model has not selected!"
    epoch_name = int(config.test_checkpoint.split("_")[0])
    # #----------------------------initialize distributed env variable--------------------------------
    if True:
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            config.rank = int(os.environ["RANK"]) # process rank
            config.world_size = int(os.environ['WORLD_SIZE']) # world size
            config.local_rank = int(os.environ['LOCAL_RANK']) # local process rank
            print('using distributed mode')
        else:
            print('Not using distributed mode')
        torch.cuda.set_device(config.local_rank)
        config.dist_url = 'env://'  # set url
        config.dist_backend = 'nccl'
        print('| distributed init (rank {}): {},local_rank={}'.format(config.rank, config.dist_url,config.local_rank), flush=True)
        torch.distributed.init_process_group(backend=config.dist_backend, init_method=config.dist_url, world_size=config.world_size,
                                rank=config.rank)
        torch.distributed.barrier()

    # #---------------------------------------set path--------------------------------------------------------
    model_folder = os.path.join(config.root_path, 'results', f'meg_pretrain_MR{config.mask_ratio}', config.test_model_folder)

    # # --------------------------------------------set device----------------------------------
    device = torch.device(f'cuda:{config.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    # random seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # #--------------------------------------create dataset and dataloader--------------------------------------------
    # dataset --> DistributedSampler --> BatchSampler --> DataLoader
    # create dataset

    if config.dataset_path=='meg_lm/0_meg_recon':
        subj_names = pickle.load(open(f"{config.dataset_path}/subj_names.pkl", 'rb'))
        train_size = int(len(subj_names) * 0.8)
        train_names = random.sample(subj_names, train_size)
        test_names = [n for n in subj_names if n not in train_names]

        # train_dataset = MEGrecon_Dataset(config.dataset_path, config.seq_len, config.num_parcs, train_names)
        test_dataset = MEGrecon_Dataset(config.dataset_path, config.seq_len, config.num_parcs, test_names)

        # print(f"train-test:{len(train_dataset)}-{len(test_dataset)}")
        test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
        # sampler = torch.utils.data.DistributedSampler(train_dataset,
        #                                             rank=config.local_rank) if torch.cuda.device_count() > 1 else None
        # dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
        #                             shuffle=(sampler is None), pin_memory=True)
    else:
        dataset_pretrain = MEGDataset(config.dataset_path, config.seq_len, config.num_parcs, config.chan_type)
        print(len(dataset_pretrain))
        # if config.test == 1:
            # train_dataset, test_dataset = torch.utils.data.random_split(dataset_pretrain, [config.train_ratio, 1-config.train_ratio])
            # split by subjs
        from torch.utils.data import Subset
        subj_names = np.load(f"{config.root_path}/subj_names.npy")
        train_size = int(config.train_ratio * len(subj_names))
        train_names = subj_names[:train_size]
        train_indices = [i for i, data in enumerate(dataset_pretrain) 
                        if any(train_name in data['subj_no'] for train_name in train_names)]
        test_indices = [i for i, data in enumerate(dataset_pretrain) 
                        if not any(train_name in data['subj_no'] for train_name in train_names)]
        train_dataset = Subset(dataset_pretrain, train_indices)
        test_dataset = Subset(dataset_pretrain, test_indices)
        print(f"train-test:{len(train_dataset)}-{len(test_dataset)}")
        # create dataloader
        sampler = torch.utils.data.DistributedSampler(test_dataset,
                                                rank=config.local_rank) if torch.cuda.device_count() > 1 else None
        test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, sampler=sampler,
                                shuffle=(sampler is None), pin_memory=True)

    # #--------------------------------------create model--------------------------------------------
    # if config.attn_map==1: # 获取注意力图时才引用钩子
    #     from visualizer import get_local
    #     get_local.activate()
    from models_mae import MAEmeg

    if config.use_coord == 1 and config.chan_type!="parc":
        if config.dataset_path=='meg_lm/0_meg_recon':
            coord = np.load(f"meg_lm/0_meg_recon/hcp_meg_coords.npy")
        else:
            coord = np.load(f"{config.root_path}/meg_coordinate.npy")
        coord = torch.tensor(coord).float()
    else:
        coord = None
    
    model = MAEmeg(num_parcs=config.num_parcs, patch_size=config.patch_size, embed_dim=config.embed_dim,depth=config.depth,
                    num_heads=config.num_heads,mlp_ratio=config.mlp_ratio,loss_fc = config.loss_fc,
                    drop=config.drop, attn_drop=config.attn_drop, drop_path=config.drop_path, coord=coord, 
                    de_embed_option=config.de_embed_option, future_mask=config.future_mask,
                    meg_recon = config.meg_recon)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_mb = total_params / (1024 * 1024)
    print("total_params_mb:", total_params_mb, "MB")
    # #--------------------------------------load model params--------------------------------------------
    print("Model Path:", f'{model_folder}/checkpoints/{config.test_checkpoint}')
    pretrained_model = torch.load(f'{model_folder}/checkpoints/{config.test_checkpoint}', map_location='cpu')
    model.load_state_dict(pretrained_model['model'], strict=False)
    model.to(device)

    # model without distributed data parallel
    model_without_ddp = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[config.local_rank], output_device=config.local_rank,
                                                                                    find_unused_parameters=False)

    # # #--------------------------------------test model--------------------------------------------
    if config.test == 1:
        if config.future_mask == 1:
            tag = "_next_step"
        else:
            tag = ""
        total_band_cor, total_band_r2 = bands_test_model(model_without_ddp, epoch_name, device, config, test_dataloader_meg, model_folder, tag)

        # rename band folder
        if config.local_rank == 0:
            freq_tags = ["0_wb", "1_delta", "2_theta", "3_alpha", "4_beta", "5_gamma"]# 
            for tag_n in range(len(freq_tags)):
                fig_path = f"{model_folder}/epoch_{epoch_name:03d}{tag}/{freq_tags[tag_n]}"
                os.rename(fig_path, f"{model_folder}/epoch_{epoch_name:03d}{tag}/{freq_tags[tag_n]}_r_{total_band_cor[tag_n]:.2f}_R2_{total_band_r2[tag_n]:.2f}")

    if config.attn_map==1:
        # all_sampler = torch.utils.data.DistributedSampler(dataset_pretrain,
        #                                         rank=config.local_rank) if torch.cuda.device_count() > 1 else None
        # dataloader = DataLoader(dataset_pretrain, batch_size=config.test_batch_size,sampler=all_sampler,
        #                         shuffle=(all_sampler is None), pin_memory=True)
        model = model_without_ddp
        model.eval()
        with torch.no_grad():
            for data_iter_step, batchs in enumerate(test_dataloader_meg):
                samples = batchs['data'].float()
                data_type = batchs['data_type']
                subj_no = batchs['subj_no']
                samples = samples.to(device)
                # test model
                # get_local.clear()
                with torch.cuda.amp.autocast(enabled=True):
                    # x_proj, loss, pred, mask, cls_tokens, tokens, de_tokens, x_embeddings = model.forward(samples, 0)
                    x_proj, loss, pred, mask, cls_tokens, tokens, de_tokens, attn_maps, x_embeddings = model.forward(samples, 0)
                
                # # input
                

            #     # x_embedding
            #     embed_path = f"{model_folder}/epoch_{epoch_name:03d}/embedding/all_data"
            #     for b in range(len(subj_no)):
            #         x_embed = x_proj[b].to('cpu').detach().numpy() # [3060,1024]
            #         x_embedding = np.mean(x_embed.reshape(306, 10, 1024), axis=1)
            #         print(f"{subj_no[b]}_{data_type[b]}")
            #         print(x_embedding.shape)
            #         os.makedirs(f"{embed_path}/{data_type[b]}", exist_ok=True)
            #         np.save(f"{embed_path}/{data_type[b]}/{subj_no[b]}.npy", x_embedding)
            #     del x_proj

            #     # save cls_token
            #     cls_path = f"{model_folder}/epoch_{epoch_name:03d}/cls_tokens/all_data"
            #     for b in range(len(subj_no)):
            #         cls = cls_tokens[b].to('cpu').detach().numpy()
            #         print(f"{subj_no[b]}_{data_type[b]}")
            #         print(cls.shape)
            #         os.makedirs(f"{cls_path}/{data_type[b]}", exist_ok=True)
            #         np.save(f"{cls_path}/{data_type[b]}/{subj_no[b]}.npy", cls)
            #     del cls_tokens

            #    # encoder_embedding
            #     lay_cls_path = f"{model_folder}/epoch_{epoch_name:03d}/lay_cls"
            #     lay_embedding_path = f"{model_folder}/epoch_{epoch_name:03d}/lay_embedding"
            #     os.makedirs(lay_cls_path, exist_ok=True)
            #     os.makedirs(lay_embedding_path, exist_ok=True)
            #     for lay_n in range(12):
            #         lay_clses = x_embeddings[lay_n][:, 0] # (b, 3060, 1024)
            #         lay_embeddings = x_embeddings[lay_n][:, 1:] # (b, 3060, 1024)
            #         for b in range(len(subj_no)):
            #             lay_cls = lay_clses[b] # (1024)
            #             lay_embedding = lay_embeddings[b] # (3060, 1024)
            #             avg_lay_embedding = np.mean(lay_embedding.reshape(306, 10, lay_embedding.shape[-1]), axis=1)
            #             os.makedirs(f"{lay_cls_path}/lay{lay_n:02d}/all_data/{data_type[b]}", exist_ok=True)
            #             os.makedirs(f"{lay_embedding_path}/lay{lay_n:02d}/all_data/{data_type[b]}", exist_ok=True)
            #             np.save(f"{lay_cls_path}/lay{lay_n:02d}/all_data/{data_type[b]}/{subj_no[b]}.npy", lay_cls)
            #             np.save(f"{lay_embedding_path}/lay{lay_n:02d}/all_data/{data_type[b]}/{subj_no[b]}.npy", avg_lay_embedding)
            #             print(f"{subj_no[b]}_{data_type[b]}")
            #             print(lay_cls.shape) # 1024
            #             print(avg_lay_embedding.shape) # (306, 1024)
            #     del x_embeddings


                # attn
                # cache = get_local.cache
                # attention_maps = cache['Attention.forward']
                # print(len(attention_maps)) # attn layers
                # print(attention_maps[0].shape) # [bs, heads, tokens, tokens]
                attn_path = f"{model_folder}/epoch_{epoch_name:03d}/attn_maps"
                os.makedirs(attn_path, exist_ok=True)
                for lay_n in range(12):
                    lay_attn = attn_maps[lay_n] # (b, head, n, n)
                    for b in range(len(subj_no)):
                        # # avgmap
                        # lay_avgattn = np.mean(lay_attn[b], axis=0)
                        # ds_lay_avgattn = sum_pooling(lay_avgattn[1:, 1:], 10)
                        # os.makedirs(f"{attn_path}/lay{lay_n:02d}/{data_type[b]}", exist_ok=True)
                        # np.save(f"{attn_path}/lay{lay_n:02d}/{data_type[b]}/{subj_no[b]}.npy", ds_lay_avgattn)
                        # print(f"{subj_no[b]}_{data_type[b]}")
                        # print(ds_lay_avgattn.shape) # (306,306)

                        # heads_maps
                        lays_attn = lay_attn[b] # (16,3061,3061)
                        avg_lays_attn = np.mean(lays_attn, axis=0)
                        ds_lays_attn = downsample_attnmap(avg_lays_attn[np.newaxis, :, :])[0]
                        os.makedirs(f"{attn_path}/lay{lay_n:02d}/all_data/{data_type[b]}", exist_ok=True)
                        np.save(f"{attn_path}/lay{lay_n:02d}/all_data/{data_type[b]}/{subj_no[b]}.npy", ds_lays_attn)
                        print(f"{subj_no[b]}_{data_type[b]}")
                        print(ds_lays_attn.shape) # (307,307)

                del attn_maps

                

def update_config(args, config):
    for attr in config.__dict__:
        if hasattr(args, attr):
            if getattr(args, attr) != None:
                setattr(config, attr, getattr(args, attr))
    return config

if __name__ == '__main__':

    args = ut.get_args_parser()
    args = args.parse_args()
    config = Config_MAE_MEG()
    config = update_config(args, config) # update config if get new paras
    main(config)