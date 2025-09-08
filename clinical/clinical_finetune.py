import torch 
import os 
import datetime
import argparse
import wandb
import numpy as np
import time
import random
import gc
import pickle
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel

import sys
sys.path.append('../')
import mae_utils as ut
from config import Config_MAE_Clinical_predict
from clinical.model_finetune import Clinical_predict_meg
from trainer import NativeScalerWithGradNormCount as NativeScaler
from trainer import finetune_one_epoch, valid_finetune_model, test_finetune_model
from dataset.meg_dataset import ClinicalDataset, SubjDataset

class wandb_logger:
    def __init__(self, config):

        #log in wandb
        wandb.login(key ='faeebc1dacc04f9550d13855f32eb610c25f7de8')

        if config.project_name==None:
            #initialize my project
            wandb.init(
                project=f"BrainLM_finetune_{config.clinical_target}",
                anonymous="allow",
                config=config,
                reinit=True,
                # mode="offline",
                )
        else:
            wandb.init(
                project=config.project_name,
                anonymous="allow",
                config=config,
                reinit=True,
                # mode="offline",
                )

        # to save training setting
        self.config = config
        self.step = None

    def log(self, name, data, step=None):
        if step is None:
            wandb.log({name: data})
        else:
            wandb.log({name: data}, step=step)
            self.step = step

    def watch_model(self, *args, **kwargs):
        wandb.watch(*args, **kwargs)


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
    python -m torch.distributed.launch --nproc_per_node=2 --master_port=2424 --use_env clinical_finetune.py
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
    # model
    if config.load_model == 1:
        model_path = config.model_path
        checkpoints = config.checkpoints
        pretrained_model = torch.load(f'{model_path}/checkpoints/{checkpoints}', map_location='cpu')

    # project
    clinical_target = config.clinical_target
    if config.run_name != None:
        output_path = os.path.join(config.root_path, 'results', f'meg_finetune_{clinical_target}',
                               config.run_name)
    else:
        output_path = os.path.join(config.root_path, 'results', f'meg_finetune_{clinical_target}',
                               '%s' % (datetime.datetime.now().strftime("%d-%m-%Y-%H-%M-%S")))

    #log in wandb
    if config.log_opt == 1:
        logger = wandb_logger(config) if config.local_rank == 0 else None
    else:
        logger = None
    if config.local_rank == 0:
        os.makedirs(output_path, exist_ok=True)

    # dataset
    dataset_path = config.dataset_path

    # # --------------------------------------------set device----------------------------------
    device = torch.device(f'cuda:{config.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    # random seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # #--------------------------------------create dataset and dataloader--------------------------------------------
    # dataset --> DistributedSampler --> BatchSampler --> DataLoader
    # create dataset
    
    if config.test == 1:
        if config.clinical_target=="subj_type":
            train_dataset = SubjDataset(f"{dataset_path}", config)
            valid_dataset = SubjDataset(f'{dataset_path.replace("trainset", "validset")}', config)
            test_dataset = SubjDataset(f'{dataset_path.replace("trainset", "testset")}', config)
            print(f"train-test:{len(train_dataset)}-{len(valid_dataset)}-{len(test_dataset)}")
            valid_dataloader_meg = DataLoader(valid_dataset, batch_size=config.val_batch_size, shuffle=False)
            test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
        else:
            dataset_finetune = ClinicalDataset(dataset_path, config)
            subj_names = np.load(f"{config.root_path}/subj_names.npy")
            train_size = int(config.train_ratio * len(subj_names))
            train_test_names = subj_names[train_size:] # 84
            print(len(train_test_names))
            train_names = train_test_names[:int(config.train_ratio*len(train_test_names))]
            test_names = train_test_names[int(config.train_ratio*len(train_test_names)):]
            # split by subjs
            from torch.utils.data import Subset
            train_indices = [i for i, data in enumerate(dataset_finetune) 
                            if any(train_name in data['subj_no'] for train_name in train_names)]
            test_indices = [i for i, data in enumerate(dataset_finetune) 
                            if any(test_name in data['subj_no'] for test_name in test_names)]
            # train_dataset = dataset_finetune
            train_dataset = Subset(dataset_finetune, train_indices)
            test_dataset = Subset(dataset_finetune, test_indices)
            print(f"train-test:{len(train_dataset)}-{len(test_dataset)}")
            # create dataloader
            test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
    else:
        train_dataset = dataset_finetune
        print(f"Training Mode:{len(train_dataset)}")
    # create distributed samples
    sampler = torch.utils.data.DistributedSampler(train_dataset,
                                                rank=config.local_rank) if torch.cuda.device_count() > 1 else None
    # create dataloader
    dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
                                shuffle=(sampler is None), pin_memory=True)

    # #--------------------------------------create model--------------------------------------------
    if config.use_coord == 1:
        coord = np.load(f"{config.root_path}/meg_coordinate.npy")
        coord = torch.tensor(coord).float()
        if config.chan_type == "mag":   
            start_c = 0  
        elif config.chan_type == "grad1":
            start_c = 1
        else:
            start_c = 2

        if config.num_parcs == 25:
            coord = coord[list(range(start_c, 300, 12))]
        elif config.num_parcs == 51:
            coord = coord[list(range(start_c, 306, 6))]
        elif config.num_parcs == 102:
            coord = coord[list(range(start_c, 306, 3))]
        elif config.num_parcs == 75:
            initial_indices = list(range(0, 300, 12))
            final_indices = []
            for index in initial_indices:
                final_indices.extend([index, index + 1, index + 2])
            coord = coord[final_indices]     
        elif config.num_parcs == 306:
            coord = coord
    else:
        coord = None
    
    if config.model_name == "mae":
        model = Clinical_predict_meg(num_parcs=config.num_parcs, patch_size=config.patch_size, embed_dim=config.embed_dim,depth=config.depth,
                        num_heads=config.num_heads,out_dim = config.outdim, mlp_ratio=config.mlp_ratio,loss_fc = config.loss_fc,
                        drop=config.drop, attn_drop=config.attn_drop, drop_path=config.drop_path, 
                        clinical_target = config.clinical_target, coord=coord, load_decoder = config.load_decoder,
                        only_cls = config.only_cls, shuffle_time=config.shuffle_time)
    elif config.model_name == "vit":
        from models.models import VisionTransformer
        if config.use_data=="seq":
            model = VisionTransformer(in_chan=config.num_parcs, patch_size=config.patch_size, num_classes=config.outdim)
        elif config.use_data=="psd":
            model.patch_embed=torch.nn.Linear(88,model.pos_embed.shape[2])
        elif config.use_data=="fc":
            model.patch_embed=torch.nn.Linear(config.num_parcs,model.pos_embed.shape[2])
        elif config.use_data=="energy":
            # model.patch_embed=torch.nn.Linear(config.num_parcs//3,model.pos_embed.shape[2])
            model.patch_embed=torch.nn.Linear(config.num_parcs,model.pos_embed.shape[2])
        else:
            raise ValueError("check slected use data.")
    elif config.model_name == "mlp":
        from models.models import MLP_512
        if config.use_data=="seq":
            model = MLP_512(input_size=config.num_parcs*config.seq_len, hidden_size=512, output_size=config.outdim)
        elif config.use_data=="psd":
            model = MLP_512(input_size=config.num_parcs*116, hidden_size=512, output_size=config.outdim)
        else:
            raise ValueError("check used data.")
    elif config.model_name == "lstm":
        from models.models import LSTMModel
        if config.use_data=="seq":
            model = LSTMModel(input_size=306, hidden_size=512, output_size=config.outdim)
    else:
        raise ValueError("check slected model name.")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_mb = total_params / (1024 * 1024)
    print("total_params_mb:", total_params_mb, "MB")

    if config.start_epoch != 0:
        trained_model = torch.load(f'meg_lm/results/meg_finetune_{clinical_target}/{config.load_name}/checkpoints/latest_None_checkpoint.pth', map_location='cpu')
        state_dict = trained_model['model']
        model.load_state_dict(state_dict, strict=False)
        print("load model-epoch:", trained_model['epoch'])
        del trained_model
        gc.collect()
    else:
        if config.load_model == 1:
            print(f"load pretrain model: {model_path}/checkpoints/{checkpoints}")
            state_dict = pretrained_model['model']
            state_dict = {k: v for k, v in state_dict.items() if 'de_mlp' not in k}
            model.load_state_dict(state_dict, strict=False)
        else:
            print("no model loaded.")
    model.to(device)

    # model without distributed data parallel
    model_without_ddp = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[config.local_rank], output_device=config.local_rank,
                                                                                    find_unused_parameters=True)

    param_groups = ut.get_group_parameters(config, model)
    optimizer = torch.optim.AdamW(param_groups, lr=config.lr, betas=(0.9, 0.999))
    loss_scaler = NativeScaler()

    if logger is not None:
        logger.watch_model(model, log='all', log_freq=100)

    # #--------------------------------------train model--------------------------------------------
    loss_list = []
    print('Finetuning the MEG ... ...')
    start_time = time.time()
    min_loss = float("inf")
    max_kappa = 0

    for ep in range(config.num_epoch):
        if ep < config.start_epoch:# config.start_epoch
            if config.local_rank == 0:
                print(f"pass epoch: [{ep}].")
            if torch.cuda.device_count() > 1:
                sampler.set_epoch(ep) # shuffle
            for data_iter_step, batchs in enumerate(dataloader_meg):
                continue
        else:
            loss, record_step = finetune_one_epoch(config, model, dataloader_meg, sampler, output_path, optimizer, device, ep, loss_scaler, logger, start_time,model_without_ddp)
            loss_list.append(loss)
            trainloss= loss
            if (ep % config.save_freq == 0 or ep + 1 == config.num_epoch):
                if config.clinical_target=="subj_type" and config.local_rank == 0:
                    # valid model
                    loss, acc, valid_kappa, f1, recall = valid_finetune_model(config, ep, model_without_ddp, valid_dataloader_meg, output_path, device)
                    if logger is not None and config.local_rank == 0:
                        print(f"valid epoch: {ep}")
                        logger.log('valid loss', loss, step=record_step)
                        logger.log('valid acc', acc, step=record_step)
                        logger.log('valid kappa', valid_kappa, step=record_step)
                        logger.log('valid weighted_f1', f1, step=record_step)
                        logger.log('valid recall', recall, step=record_step)
                    else:
                        print("logger is None.")
                    now_time = time.time() - start_time
                    now_time_str = str(datetime.timedelta(seconds=int(now_time)))
                    print('Now time {}'.format(now_time_str))

                # test model
                if config.test == 1 and config.local_rank == 0:
                    test_loss, acc, kappa, f1, recall = test_finetune_model(config, ep, model_without_ddp, test_dataloader_meg, output_path, device)
                    if logger is not None and config.local_rank == 0:
                        print(f"test epoch: {ep}")
                        logger.log('test loss', test_loss, step=record_step)
                        logger.log('test acc', acc, step=record_step)
                        logger.log('test kappa', kappa, step=record_step)
                        logger.log('test weighted_f1', f1, step=record_step)
                        logger.log('test recall', recall, step=record_step)
                    else:
                        print("logger is None.")

                if config.clinical_target=="subj_type" and config.local_rank == 0:
                    # update targets if kappa is better
                    if valid_kappa>max_kappa:
                        max_kappa=valid_kappa
                        save_test_targets = [round(acc, 3), round(kappa, 3), round(f1, 3), round(recall, 3)]
                        # ut.save_model(config, ep, model_without_ddp, optimizer, loss_scaler, os.path.join(output_path, 'checkpoints'),"best")

                # save models if better
                if config.clinical_target=="datatype":
                    if loss < min_loss and config.local_rank == 0 and loss<0.7:
                        min_loss = loss
                        ut.save_model(config, ep, model_without_ddp, optimizer, loss_scaler, os.path.join(output_path, 'checkpoints'),loss)

            # save latest checkpoint
            # ut.save_model(config, ep, model_without_ddp, optimizer, loss_scaler, os.path.join(output_path, 'checkpoints'),None)
            # if trainloss<0.01:
            #     if logger is not None:
            #         logger.finish()
            #     if torch.distributed.is_initialized():
            #         torch.distributed.destroy_process_group()
            #     print("训练提前中止。")
            #     sys.exit()
    
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    print('loss = {}, step={}'.format(np.min(loss_list),config.num_epoch-1))


    if config.clinical_target=="subj_type" and config.local_rank == 0:
        if os.path.exists(f'{config.root_path}/best_test_res/{config.project_name}_{config.selected_data}_HC_{config.select_grp}.pkl'):
            hashmap = pickle.load(open(f'{config.root_path}/best_test_res/{config.project_name}_{config.selected_data}_HC_{config.select_grp}.pkl', 'rb'))
        else:
            hashmap = {}
        if max_kappa>0:
            hashmap[f'{config.dataset_seed:02d}'] = save_test_targets
        else:
            hashmap[f'{config.dataset_seed:02d}'] = [None, None, None, None]
        pickle.dump(hashmap, open(f'{config.root_path}/best_test_res/{config.project_name}_{config.selected_data}_HC_{config.select_grp}.pkl', 'wb'))
    
    if logger is not None:
        logger.finish()

def update_config(args, config):
    for attr in config.__dict__:
        if hasattr(args, attr):
            if getattr(args, attr) != None:
                setattr(config, attr, getattr(args, attr))
    return config

if __name__ == '__main__':

    args = ut.get_clinic_args_parser()
    args = args.parse_args()
    config = Config_MAE_Clinical_predict()
    config = update_config(args, config) # update config if get new paras
    main(config)

    
    

    