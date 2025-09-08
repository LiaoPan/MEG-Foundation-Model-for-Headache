import os
import datetime
import argparse
import wandb
import numpy as np
import time
import torch
import gc
import pickle
import random
import warnings
warnings.simplefilter("error", RuntimeWarning)

from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
import timm.optim.optim_factory as optim_factory

import sys
sys.path.append('../')
import mae_utils as ut
from config import Config_MAE_MEG
from trainer import NativeScalerWithGradNormCount as NativeScaler
from trainer import train_one_epoch, test_model, val_model
from dataset.meg_dataset import MEGDataset

class wandb_logger:
    def __init__(self, config):

        #log in wandb
        wandb.login(key ='faeebc1dacc04f9550d13855f32eb610c25f7de8')

        #initialize my project
        wandb.init(
            project=config.project_name,
            anonymous="allow",
            config=config,
            reinit=True)

        # to save training setting
        self.config = config
        self.step = None

    #用于记录参数值的接口
    def log(self, name, data, step=None):
        if step is None:
            wandb.log({name: data})
        else:
            wandb.log({name: data}, step=step)
            self.step = step

    #用于保存模型的接口
    def watch_model(self, *args, **kwargs):
        wandb.watch(*args, **kwargs)


    #用于显示图像的接口
    def log_image(self, name, fig):
        if self.step is None:
            wandb.log({name: wandb.Image(fig)})
        else:
            wandb.log({name: wandb.Image(fig)}, step=self.step)

    def finish(self):
        wandb.finish(quiet=True)

def main(config):
    '''
    torch.distributed.xxx
    run_example:
    python -m torch.distributed.launch --nproc_per_node=2 --master_port=2424 --use_env train_mae.py
    --nproc_per_node=4:num of GPU used.
    '''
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
    # #---------------------------------------------------------------------------------------------
    print('lr value:')
    print(config.lr)
    # #---------------------------------------set path--------------------------------------------------------
    if config.run_name != None:
        output_path = os.path.join(config.root_path, 'results', f'meg_pretrain_MR{config.mask_ratio}',
                               config.run_name)
    else:
        output_path = os.path.join(config.root_path, 'results', f'meg_pretrain_MR{config.mask_ratio}',
                               '%s' % (datetime.datetime.now().strftime("%d-%m-%Y-%H-%M-%S")))

    #log in wandb
    if config.log_opt == 1:
        logger = wandb_logger(config) if config.local_rank == 0 else None
    else:
        logger = None
    if config.local_rank == 0:
        os.makedirs(output_path, exist_ok=True)

    # # --------------------------------------------set device----------------------------------
    device = torch.device(f'cuda:{config.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    # random seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    random.seed(config.seed)

    # #--------------------------------------create dataset and dataloader--------------------------------------------
    # dataset --> DistributedSampler --> BatchSampler --> DataLoader
    # create dataset

    if config.dataset_path=='meg_lm/0_meg_recon':
        subj_names = pickle.load(open(f"{config.dataset_path}/subj_names.pkl", 'rb'))

        test_ratio = 1 - config.train_ratio
        train_names, val_names, test_names = ut.get_fixed_splits(
            subj_names,
            root=config.dataset_path,
            seed=config.seed,
            test_ratio=test_ratio,
            val_ratio_in_train=config.val_ratio_in_train
        )
        print("train_names:",len(train_names),"val_names:",len(val_names),"test_names:",len(test_names))

        train_dataset = MEGrecon_Dataset(config.dataset_path, config.seq_len, config.num_parcs, train_names)
        val_dataset   = MEGrecon_Dataset(config.dataset_path, config.seq_len, config.num_parcs, val_names)
        test_dataset = MEGrecon_Dataset(config.dataset_path, config.seq_len, config.num_parcs, test_names)

        print(f"train-val-test:{len(train_dataset)}-{len(val_dataset)}-{len(test_dataset)}")
        sampler = torch.utils.data.DistributedSampler(train_dataset,
                                                    rank=config.local_rank) if torch.cuda.device_count() > 1 else None
        dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
                                    shuffle=(sampler is None), pin_memory=True)
        val_dataloader_meg  = DataLoader(val_dataset, batch_size=config.val_batch_size, shuffle=False)
        test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
    else:
        dataset_pretrain = MEGDataset(config.dataset_path, config.seq_len, config.num_parcs, config.chan_type)
        if config.test == True:
            subj_names = np.load(f"{config.root_path}/subj_names.npy")
            train_size = int(config.train_ratio * len(subj_names))
            train_names = subj_names[:train_size]

            # split by subjs
            from torch.utils.data import Subset
            train_indices = [i for i, data in enumerate(dataset_pretrain) 
                            if any(train_name in data['subj_no'] for train_name in train_names)]
            test_indices = [i for i, data in enumerate(dataset_pretrain) 
                            if not any(train_name in data['subj_no'] for train_name in train_names)]
            train_dataset = Subset(dataset_pretrain, train_indices)
            test_dataset = Subset(dataset_pretrain, test_indices)

            print(f"train-test:{len(train_dataset)}-{len(test_dataset)}")
            test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
        else:
            train_dataset = dataset_pretrain
        # create distributed samples
        sampler = torch.utils.data.DistributedSampler(train_dataset,
                                                    rank=config.local_rank) if torch.cuda.device_count() > 1 else None
        # create dataloader
        dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
                                    shuffle=(sampler is None), pin_memory=True)

    # #--------------------------------------create model--------------------------------------------
    from models_mae import MAEmeg
    print(f"Select Channels: {config.chan_type}:{config.num_parcs}")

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
                    drop=config.drop, attn_drop=config.attn_drop, drop_path=config.drop_path,
                    coord=coord, de_embed_option=config.de_embed_option, future_mask=config.future_mask, 
                    meg_recon = config.meg_recon)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_mb = total_params / (1024 * 1024)
    print("total_params_mb:", total_params_mb, "MB")
    print("output path:", output_path)


    # if extrapolate future brain states
    if config.future_mask == 1:
        print("extrapolating future brain states.")
        trained_model = torch.load(config.extrapolate_model, map_location='cpu')
        state_dict = trained_model['model']
        decoder_names = ["mask_token", "de_embed", "de_parc_embed", "de_pos_embed", "de_blocks", "de_norm", "decoder"]
        state_dict = {k: v for k, v in state_dict.items() if not any(d in k for d in decoder_names)}
        model.load_state_dict(state_dict, strict=False)
        del trained_model
        gc.collect()

    # if load checkpoint to continue to train
    if config.start_epoch != 0:
        checkpoints_name = f"{config.root_path}/results/meg_pretrain_MR{config.mask_ratio}/{config.load_name}/checkpoints/30_0.980073221371724_checkpoint.pth"
        print(f"load {checkpoints_name}")
        trained_model = torch.load(f'{checkpoints_name}', map_location='cpu')
        model.load_state_dict(trained_model['model'], strict=False)
        print("load model-epoch:", trained_model['epoch'])
        del trained_model
        gc.collect()

    model.to(device)

    # model without distributed data parallel
    model_without_ddp = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[config.local_rank], output_device=config.local_rank,
                                                                                  find_unused_parameters=True)
    # predict future
    if config.future_mask == 1:
        param_groups = ut.get_group_parameters(config, model)
    else:
        param_groups = optim_factory.add_weight_decay(model, config.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=config.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler()

    # #--------------------------------------train model--------------------------------------------
    cor_list = []
    r2_list = []
    loss_list = []
    print('Pretraining the MEG ... ...')
    start_time = time.time()
    min_loss = float("inf")

    for ep in range(config.num_epoch):
        if ep < config.start_epoch:# config.start_epoch
            if config.local_rank == 0:
                print(f"pass epoch: [{ep}].")
            if torch.cuda.device_count() > 1:
                sampler.set_epoch(ep) # shuffle
            for data_iter_step, batchs in enumerate(dataloader_meg):
                continue
        else:
            cor,r2, loss, record_step = train_one_epoch(model, dataloader_meg, sampler, output_path, optimizer, device, ep, loss_scaler, logger, config, start_time,model_without_ddp)
            cor_list.append(cor)
            r2_list.append(r2)
            loss_list.append(loss)
            if (ep % config.save_freq == 0 or ep + 1 == config.num_epoch) and ep != 0 and config.local_rank == 0:
                # val&test model
                if config.test == True: 
                    print("Test & val Evaluation...")
                    val_cor, val_r2, val_loss = val_model(model_without_ddp, device, ep, config, val_dataloader_meg, output_path)
                    if logger is not None:
                        logger.log('val loss', val_loss, step=record_step)
                        logger.log('val cor', val_cor, step=record_step)
                        logger.log('val R2', val_r2, step=record_step)

                    cor, r2, loss = test_model(model_without_ddp, device, ep, config, test_dataloader_meg, output_path)
                    if logger is not None:
                        logger.log('test loss', loss, step=record_step)
                        logger.log('test cor', cor, step=record_step)
                        logger.log('test R2', r2, step=record_step)
                # save models if better
                if val_loss < min_loss:
                    min_loss = val_loss
                    ut.save_model(config, ep, model_without_ddp, optimizer, loss_scaler, os.path.join(output_path, 'checkpoints'),val_loss)
                # # save latest checkpoint
                # ut.save_model(config, ep, model_without_ddp, optimizer, loss_scaler, os.path.join(output_path, 'checkpoints'),None)
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    print('max cor = {}, max R2 = {}, loss = {}, step={}'.format(np.max(cor_list),np.max(r2_list), np.min(loss_list),config.num_epoch-1))
    if logger is not None:
        logger.log('max cor', np.max(cor_list), step=record_step)
        logger.log('max R2', np.max(r2_list), step=record_step)

    if logger is not None:
        logger.finish()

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