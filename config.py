import os
import numpy as np

class Config_MAE_MEG:
    # configs for meg_pretrain
    def __init__(self):

        # Logger
        self.log_opt = 0
        self.project_name = "BrainLM_pretrain"
        self.run_name = None
        self.load_name = None
        self.use_coord = 1
        self.chan_type = "mag"
        self.meg_recon = 0

        # Training Parameters
        self.lr = 5e-4
        self.min_lr = 5e-5
        self.encoder_decay = 0.05
        self.weight_decay = 5e-5
        self.start_epoch = 0
        self.num_epoch = 500 # 
        self.warmup_epochs =25 # 5%
        self.batch_size = 16
        self.update_bs = 128
        self.clip_grad = 1
        self.save_freq = 50
        self.loss_fc = 'l2'
        self.dataset_path = 'meg_lm/0_1_training_meg/s100f45/Data_RAW'

        # val 
        self.val_batch_size = 16
        self.val_ratio_in_train = 0.2
        self.val_model_folder = None
        self.val_checkpoint = None

        # test model
        self.test = 1
        self.attn_map = 0
        self.train_ratio = 0.8
        self.test_batch_size = 16
        self.test_model_folder = None
        self.test_checkpoint = None
        self.future_mask = 0
        self.extrapolate_model = "meg_lm/results/meg_pretrain_MR0.2/meg75_3coord/checkpoints/500_0.17204300735307776_checkpoint.pth"

        # Model Parameters
        self.num_parcs = 102
        self.mask_ratio = 0.2 # we train on diff MR:0.2, 0.5, 0.8
        self.patch_size = 100
        self.seq_len = 1000
        self.embed_dim = 1024  # has to be a multiple of num_heads
        self.depth = 10
        self.num_heads = 16
        self.mlp_ratio = 4.0
        # # avoid over-fitting
        self.drop = 0
        self.attn_drop = 0
        self.drop_path = 0
        self.de_embed_option = 0

        # Project setting
        self.root_path = 'meg_lm/'
        self.seed = 2024
        self.accum_iter = 1

        # distributed training
        self.local_rank = 0

class Config_MAE_Clinical_predict:
        # configs for clinical target predict
    def __init__(self):

        # Logger
        self.log_opt = 0
        self.project_name = None
        self.run_name = None
        self.load_name = None
        self.use_coord = 1
        self.chan_type = "mag"
        self.load_model = 1
        self.model_name = "mae"
        self.select_grp = "CM"
        self.use_data = "seq"

        # load model path
        self.clinical_target = 'sex'
        self.selected_data = None
        self.model_path = 'meg_lm/results/meg_pretrain_MR0.2/mag51_e350_450'
        self.checkpoints = '400_0.2346773186455602_checkpoint.pth'

        # Training Parameters
        self.shuffle_time = 0
        self.encoder_decay = 0.05
        self.lr = 5e-4
        self.min_lr = 0
        self.weight_decay = 5e-5
        self.start_epoch = 0
        self.num_epoch = 300
        self.warmup_epochs = 15
        self.batch_size = 16
        self.update_bs = 128
        self.clip_grad = None
        self.save_freq = 25
        self.loss_fc = 'bce'
        self.dataset_path = 'meg_lm/0_1_training_meg/s100f45/Data_RAW'
        self.dataset_seed = 0
        self.target_path = "meg_lm/clinicals_target"
        self.target_arr_path = "meg_lm/targets"

        # val 
        self.val_batch_size = 16
        self.val_ratio_in_train = 0.2
        self.val_model_folder = None
        self.val_checkpoint = None

        # test mode
        self.test = 1
        self.train_ratio = 0.8
        self.test_batch_size = 16
        self.test_model_folder = None
        self.test_checkpoint = None

        # Model Parameters
        self.load_decoder = 0
        self.only_cls = 1
        self.num_parcs = 102
        self.patch_size = 100
        self.seq_len = 1000
        self.embed_dim = 1024  # has to be a multiple of num_heads
        self.depth = 10
        self.num_heads = 16
        self.mlp_ratio = 4.0
        # # avoid over-fitting
        self.drop = 0
        self.attn_drop = 0
        self.drop_path = 0

        # output dim
        self.outdim = 1

        # Project setting
        self.root_path = 'meg_lm'
        self.seed = 2024
        self.accum_iter = 1

        # distributed training
        self.local_rank = 0
