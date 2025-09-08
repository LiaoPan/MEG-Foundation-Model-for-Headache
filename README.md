# MEG-LM: A Pretrained Foundation Model for Headache Disorders Based on Magnetoencephalography

This project implements a Masked Autoencoder (MAE) pretraining framework for MEG (Magnetoencephalography) signals, along with downstream fine-tuning and evaluation scripts for clinical tasks.


## Project Structure

- `pretrain/`
  - `train_mae.py`: MEG pretraining entry point
  - `test_model.py`: evaluation for pretrained models
  - `models_mae.py`: MAE core (encoder/decoder, masking, loss)
  - `mask_transformer.py`: Transformer building blocks (Attention, Block, MLP)
  - `pretrain.sh` / `test.sh`: example training/testing scripts
- `clinical/`
  - `clinical_finetune.py`: fine-tuning entry point for clinical tasks
  - `model_finetune.py`: downstream heads
- `dataset/`
  - `meg_dataset.py`: datasets (`MEGDataset` for pretraining; `ClinicalDataset` for fine-tuning)
- `trainer.py`: train/validate/test loops with gradient accumulation and metrics
- `config.py`: config classes for pretraining and fine-tuning
- `mae_utils.py`: utilities (coord/pos encodings, LR schedulers, saving, visualization, metrics)
- `models/models.py`: additional backbones (MLP/LSTM/ViT)


## Environment

- Python 3.10+
- PyTorch with CUDA
- Key dependencies:
  - numpy, scipy, scikit-learn, matplotlib, seaborn
  - einops, timm
  - wandb

### Create env with conda

Run in project root:
```bash
cd /your_path/meg_lm
conda env create -f environment.yml -n new_env
conda activate new_env
```

## Data Preparation

- Pretraining data: `config.dataset_path` (default `meg_lm/0_1_training_meg/s100f45/Data_RAW`)
  - Example layout:
    - `rest_5m/*.npy`
    - `AEF/*.npy` or `AEF_trials/*.npy`
    - `SEF/*.npy` or `SEF_L_trials/*.npy`, `SEF_R_trials/*.npy`
  - `.npy` typically `(T, 306)`. The code selects channel subsets by `num_parcs` and segments sequences with length `seq_len`.
- Sensor coordinates: `meg_coordinate.npy` under `root_path`
- Subject split file: `subj_names.npy` under `root_path` for subject-wise train/val/test splits
- Clinical targets: `clinicals_target/*.pkl` and/or `targets/` under `root_path`


## Pretraining

Single machine, multi-GPU:
```bash
python -m torch.distributed.launch --nproc_per_node=8 --master_port=2425 --use_env train_mae.py \
  --log_opt 1 --project_name BrainLM_pretrain --run_name meg306_3coord32_splitbysubj \
  --num_parcs 306 --seq_len 1000 --patch_size 100 --embed_dim 1024 --depth 12 --num_heads 16 \
  --batch_size 4 --test_batch_size 4 --update_bs 32 --mask_ratio 0.2 \
  --use_coord 1 --de_embed_option 1 --save_freq 5 --lr 5e-5 --min_lr 1e-6 \
  --dataset_path meg_lm/0_1_training_meg/s100f45/Data_RAW --root_path meg_lm
```

Most parameters can be set via `config.py`.
Outputs are saved to `{root_path}/results/meg_pretrain_MR{mask_ratio}/{run_name}`.


### Training script
```bash
bash pretrain.sh
```


### Example: evaluate pretrained model

```bash
python -m torch.distributed.launch --nproc_per_node=8 --master_port=2410 --use_env test_model.py \
  --log_opt 0 --mask_ratio 0.2 \
  --test_model_folder meg306_3coord32_splitbysubj \
  --test_checkpoint 495_0.2985658060680044_checkpoint.pth \
  --num_parcs 306 --test_batch_size 16 --de_embed_option 1 --depth 12 --attn_map 1 \
  --dataset_path meg_lm/0_1_training_meg/s100f45/Data_RAW --root_path meg_lm
```

### Testing script
```bash
bash test.sh
```


### Fine-tuning example (clinical tasks)

```bash
python -m torch.distributed.launch --nproc_per_node=4 --master_port=2421 --use_env clinical_finetune.py \
--run_name finetune_4class_MR0.5_alltoken_1s_tiny --log_opt 1 --num_parcs 306 --batch_size 1 --test_batch_size 1 --update_bs 8 \
--save_freq 1 --use_coord 1 --load_decoder 0 --clinical_target datatype --outdim 4 --warmup_epochs 0 \
--load_model 1 --encoder_decay 0.05 --weight_decay 5e-5 --num_epoch 20 --drop_path 0 \
--model_path meg_lm/results/meg_pretrain_MR0.5/meg306_3coord32_splitbysubj_768 --checkpoints 45_0.7373413544434767_checkpoint.pth \
--depth 4 --embed_dim 768 --num_heads 4
```

### Example: pretraining for datatype classification
```bash
bash datatype_classification.sh
```

## Detailed Guide

### Pretraining model

- Build dataset
```python
dataset_pretrain = MEGDataset(config.dataset_path, config.seq_len, config.num_parcs, config.chan_type)
dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
                                shuffle=(sampler is None), pin_memory=True)
```

- Initialize model
```python
embed_dim=config.embed_dim,depth=config.depth,
                    num_heads=config.num_heads,mlp_ratio=config.mlp_ratio,loss_fc = config.loss_fc,
                    drop=config.drop, attn_drop=config.attn_drop, drop_path=config.drop_path,
                    coord=coord, de_embed_option=config.de_embed_option)
```

- Optimizer
```python
model_without_ddp = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[config.local_rank], output_device=config.local_rank,
                                                                                  find_unused_parameters=True)
param_groups = optim_factory.add_weight_decay(model, config.weight_decay)
optimizer = torch.optim.AdamW(param_groups, lr=config.lr, betas=(0.9, 0.95))
loss_scaler = NativeScaler()
```

- Train
```python
cor, r2, loss, test_step = train_one_epoch(
    model, dataloader_meg, sampler, output_path, optimizer, device, ep,
    loss_scaler, logger, config, start_time, model_without_ddp
)
```

- Test
```python
cor, r2, loss = test_model(
    model_without_ddp, device, ep, config, test_dataloader_meg, output_path
)
```

### Fine-tuning

- Build dataset and dataloaders
```python
dataset_finetune = ClinicalDataset(dataset_path, config)
dataloader_meg = DataLoader(train_dataset, batch_size=config.batch_size,sampler=sampler,
                                shuffle=(sampler is None), pin_memory=True)
test_dataloader_meg = DataLoader(test_dataset, batch_size=config.test_batch_size, shuffle=False)
```
- Initialize model and load weights
```python
model = Clinical_predict_meg(num_parcs=config.num_parcs, patch_size=config.patch_size, embed_dim=config.embed_dim,depth=config.depth,
                        num_heads=config.num_heads,out_dim = config.outdim, mlp_ratio=config.mlp_ratio,loss_fc = config.loss_fc,
                        drop=config.drop, attn_drop=config.attn_drop, drop_path=config.drop_path, 
                        clinical_target = config.clinical_target, coord=coord,
                        only_cls = config.only_cls)
pretrained_model = torch.load(f'{model_path}/checkpoints/{checkpoints}', map_location='cpu')
state_dict = pretrained_model['model']
state_dict = {k: v for k, v in state_dict.items() if 'de_mlp' not in k}
model.load_state_dict(state_dict, strict=False)
```

- Optimizer
```python
model_without_ddp = model
if torch.cuda.device_count() > 1:
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DistributedDataParallel(
        model, device_ids=[config.local_rank], output_device=config.local_rank,
        find_unused_parameters=True
    )
param_groups = ut.get_group_parameters(config, model)
optimizer = torch.optim.AdamW(param_groups, lr=config.lr, betas=(0.9, 0.999))
loss_scaler = NativeScaler()
```

- Fine-tune and evaluate
```python
loss, _ = finetune_one_epoch(...)
loss, acc, kappa, f1, recall = test_finetune_model(...)
```


