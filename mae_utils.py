import os
import sys
import pickle
import math
import random
import argparse
import numpy as np
from einops import rearrange
import torch
import torch.nn as nn
from torch import Tensor
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from scipy.signal import butter, filtfilt
sys.path.append('../')
from config import Config_MAE_MEG, Config_MAE_Clinical_predict

def get_args_parser():

    parser = argparse.ArgumentParser('pre-training for MEG', add_help=False)

    # log Parameters
    parser.add_argument('--log_opt', type=int)
    parser.add_argument('--project_name', type=str)
    parser.add_argument('--run_name', type=str)
    parser.add_argument('--load_name', type=str)
    parser.add_argument('--use_coord', type=int)
    parser.add_argument('--chan_type', type=str)
    parser.add_argument('--meg_recon', type=int)

    # Training Parameters
    parser.add_argument('--lr', type=float)
    parser.add_argument('--min_lr', type=float)
    parser.add_argument('--mask_ratio', type=float)
    parser.add_argument('--weight_decay', type=float)
    parser.add_argument('--start_epoch', type=int)
    parser.add_argument('--num_epoch', type=int)
    parser.add_argument('--warmup_epochs', type=int)
    parser.add_argument('--save_freq', type=int)
    parser.add_argument('--loss_fc', type=str)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--update_bs', type=int)
    parser.add_argument('--clip_grad', type=float)
    parser.add_argument('--test', type=int)
    parser.add_argument('--attn_map', type=int)
    parser.add_argument('--test_batch_size', type=int)
    parser.add_argument('--dataset_path', type=str)

    parser.add_argument('--test_model_folder', type=str)
    parser.add_argument('--test_checkpoint', type=str)
    parser.add_argument('--future_mask', type=int)
    parser.add_argument('--extrapolate_model', type=str)
    
    
    # Model Parameters
    parser.add_argument('--num_parcs', type=int)
    parser.add_argument('--patch_size', type=int)
    parser.add_argument('--seq_len', type=int)
    parser.add_argument('--embed_dim', type=int)
    parser.add_argument('--depth', type=int)
    parser.add_argument('--num_heads', type=int)
    parser.add_argument('--mlp_ratio', type=float)
    parser.add_argument('--drop', type=float)
    parser.add_argument('--attn_drop', type=float)
    parser.add_argument('--drop_path', type=float)
    parser.add_argument('--de_embed_option', type=int)


    # Project setting
    parser.add_argument('--root_path', type=str)
    parser.add_argument('--seed', type=int)

    # distributed training parameters
    # 单机多卡中local_rank 与 rank的值相同
    parser.add_argument('--local_rank', default = 0,type=int)
    parser.add_argument('--world_size',default=8,type=int)
    parser.add_argument('--rank',type=int)

    return parser

def get_clinic_args_parser():
    parser = argparse.ArgumentParser('fine-tune for MEG', add_help=False)

    # log Parameters
    parser.add_argument('--log_opt', type=int)
    parser.add_argument('--project_name', type=str)
    parser.add_argument('--run_name', type=str)
    parser.add_argument('--load_name', type=str)
    parser.add_argument('--use_coord', type=int)
    parser.add_argument('--chan_type', type=str)
    parser.add_argument('--load_model', type=int)
    parser.add_argument('--model_name', type=str)

    parser.add_argument('--clinical_target', type=str)
    parser.add_argument('--normal_method', type=str)
    parser.add_argument('--selected_data', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--checkpoints', type=str)
    parser.add_argument('--use_data', type=str)
    parser.add_argument('--select_grp', type=str)

    # Training Parameters
    parser.add_argument('--shuffle_time', type=int)
    parser.add_argument('--encoder_decay', type=float)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--min_lr', type=float)
    parser.add_argument('--weight_decay', type=float)
    parser.add_argument('--start_epoch', type=int)
    parser.add_argument('--num_epoch', type=int)
    parser.add_argument('--warmup_epochs', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--update_bs', type=int)
    parser.add_argument('--clip_grad', type=float)
    parser.add_argument('--save_freq', type=int)
    parser.add_argument('--loss_fc', type=str)
    parser.add_argument('--dataset_path', type=str)
    parser.add_argument('--dataset_seed', type=int)

    parser.add_argument('--test', type=int)
    parser.add_argument('--train_ratio', type=float)
    parser.add_argument('--test_model_folder', type=str)
    parser.add_argument('--test_checkpoint', type=str)
    parser.add_argument('--test_batch_size', type=int)

    # Model Parameters
    parser.add_argument('--load_decoder', type=int)
    parser.add_argument('--only_cls', type=int)
    parser.add_argument('--num_parcs', type=int)
    parser.add_argument('--patch_size', type=int)
    parser.add_argument('--seq_len', type=int)
    parser.add_argument('--embed_dim', type=int)
    parser.add_argument('--depth', type=int)
    parser.add_argument('--num_heads', type=int)
    parser.add_argument('--mlp_ratio', type=float)
    parser.add_argument('--drop', type=float)
    parser.add_argument('--attn_drop', type=float)
    parser.add_argument('--drop_path', type=float)
    parser.add_argument('--outdim', type=int)

    # Project setting
    parser.add_argument('--root_path', type=str)
    parser.add_argument('--seed', type=int)

    # distributed training parameters
    parser.add_argument('--local_rank', default = 0,type=int)
    parser.add_argument('--world_size',default=8,type=int)
    parser.add_argument('--rank',type=int)

    return parser

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a
def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y
def signal_bandpass_filter(pred, samples, band, tag, fs):
    b, l, p  = pred.shape
    pred = pred.to('cpu').detach().numpy()
    samples = samples.to('cpu').detach().numpy()
    # reshape
    pred = np.reshape(pred, samples.shape) # [bs, c, t]
    if tag == "0_wb":
        pred_f, samples_f = pred, samples
    else:
        pred_f, samples_f = np.zeros(pred.shape), np.zeros(samples.shape)
        for bs in range(pred.shape[0]):
            for c in range(pred.shape[1]):
                pred_f[bs, c, :] = butter_bandpass_filter(pred[bs, c, :], band[0], band[1], fs)
                samples_f[bs, c, :] = butter_bandpass_filter(samples[bs, c, :], band[0], band[1], fs)
    pred_f = np.reshape(pred_f, (b, l, p))  
    return pred_f, samples_f


class CoordEncoding(nn.Module):
    def __init__(self, num_parcs: int, d_model: int, dropout: float = 0.0, coord = None, max_len: int = 5000):
        super().__init__()
        self.num_parcs = num_parcs
        self.coord = coord
        if self.num_parcs in [25, 51, 102, 248]:
            self.coordembed = nn.Conv1d(3, d_model, kernel_size=1, stride=1)
        elif self.num_parcs in [75, 153, 306]:
            self.coordembed_mag = nn.Conv1d(3, d_model, kernel_size=1, stride=1)
            self.coordembed_grad1 = nn.Conv1d(3, d_model, kernel_size=1, stride=1)
            self.coordembed_grad2 = nn.Conv1d(3, d_model, kernel_size=1, stride=1)
        else:
            raise ValueError(f"Number of Channels isn't allowed.")
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [bs, n_parcs, num_patch_tokens, d_model]
            coord: Tensor, shape [n_parcs, 3] or None
        """
        num_parcs = x.shape[1]
        coord = rearrange(self.coord, 'C D-> D C', C=x.shape[1]) # [3, n_parcs]
        coord = coord.unsqueeze(0).repeat(x.shape[0], 1, 1).to(x.device) # [bs, 3, n_parcs]
        if num_parcs in [25, 51, 102, 248]:
            coord_emb = self.coordembed(coord) # [bs, d_model, n_parcs]
            coord_encoding = (
                coord_emb.unsqueeze(2).repeat(1, 1, x.shape[2], 1)
            )
            coord_encoding = rearrange(coord_encoding, 'B D N C-> B C N D', B=x.shape[0], C=x.shape[1], N=x.shape[2], D=x.shape[3])
            x = x + coord_encoding
        if num_parcs in [75, 153, 306]:
            coord_mag = coord[:, :, list(range(0, num_parcs, 3))]
            coord_mag_emb = self.coordembed_mag(coord_mag) # [bs, d_model, n_parcs//3]
            coord_grad1_emb = self.coordembed_grad1(coord_mag)
            coord_grad2_emb = self.coordembed_grad2(coord_mag)
            coord_emb = torch.cat((coord_mag_emb, coord_grad1_emb, coord_grad2_emb), dim=2) # n_parcs = mag25+grad25+grad25
            coord_encoding = (
                coord_emb.unsqueeze(2).repeat(1, 1, x.shape[2], 1)
            ) # [bs, d_model, num_patch_tokens, n_parcs]
            coord_encoding = rearrange(coord_encoding, 'B D N C-> B C N D', B=x.shape[0], C=x.shape[1], N=x.shape[2], D=x.shape[3])
            x[:, list(range(0, num_parcs, 3))] = x[:, list(range(0, num_parcs, 3))] + coord_encoding[:, :num_parcs//3]
            x[:, list(range(1, num_parcs, 3))] = x[:, list(range(1, num_parcs, 3))] + coord_encoding[:, num_parcs//3:(num_parcs//3)*2]
            x[:, list(range(2, num_parcs, 3))] = x[:, list(range(2, num_parcs, 3))] + coord_encoding[:, (num_parcs//3)*2:]
        return self.dropout(x)

class ParcEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [bs, n_parcs, num_patch_tokens, d_model]
        """
        parc_emb = torch.rand(x.shape[1]).to(x.device)
        parc_encoding, indices = torch.sort(parc_emb)
        parc_encoding = (
            parc_encoding.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        )
        x = x + parc_encoding
        return self.dropout(x)

class PositionalEncoding(nn.Module):
    """
    Positional Encoding module from PyTorch tutorial: [link]

    Positional Encoding Formula:
    - PE(pos, 2i) = sin(pos / ( 10000^{2i/d_model} ))  # Even dimensions = sin frequency
    - PE(pos, 2i+1) = cos(pos / ( 10000^{2i/d_model} ))  # Odd dimensions = cosine frequency

    10000 is a user-defined variable, chosen as 10000 by authors of original Transformer paper
    - Scaling by 1/10000 makes 1 cycle very long => guarantees unique positional encodings
    - If you plot sin(x / 10000), takes > 60k to complete 1 cycle of sin
    """

    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # div_term creates this part of expression: ( 10000^{2i/d_model} )
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        position = torch.arange(max_len).unsqueeze(1)  # 0 through 5000 [max_len, 1]
        pe = torch.zeros(max_len, d_model)  # [max_seq_len, d_model]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [bs, n_parcs, num_patch_tokens, d_model]
        """
        pos_encoding = self.pe[: x.size(2)]  # shape [num_patch_tokens, d_model]
        pos_encoding = (
            pos_encoding.unsqueeze(0).unsqueeze(0).repeat(x.shape[0], x.shape[1], 1, 1)
        )
        x = x + pos_encoding
        return self.dropout(x)

def random_mask(config, samples):
    # mask: [bs, 1, c*p], 0 if masked
    masks = []
    mask_ratio = config.mask_ratio
    for b in range(samples.shape[0]):
        random_mask = torch.rand(config.num_parcs, config.seq_len//config.patch_size)
        num_zeros = int(random_mask.numel() * mask_ratio)
        flattened_random_mask = random_mask.view(-1)
        sorted_indices = torch.argsort(flattened_random_mask)
        mask = torch.ones_like(flattened_random_mask)
        mask[sorted_indices[:num_zeros]] = 0
        masks.append(mask.unsqueeze(0))
    masks = torch.stack(masks, dim=0).to(samples.device)
    return masks

def adjust_learning_rate(optimizer, epoch, config):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < config.warmup_epochs:
        lr = config.lr * epoch / config.warmup_epochs
    else:
        lr = config.min_lr + (config.lr - config.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - config.warmup_epochs) / (config.num_epoch - config.warmup_epochs)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr

def adjust_layer_learning_rate(optimizer, epoch, config):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < config.warmup_epochs:
        lr = config.lr * epoch / config.warmup_epochs
    else:
        lr = config.min_lr + (config.lr - config.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - config.warmup_epochs) / (config.num_epoch - config.warmup_epochs)))
    for n, param_group in enumerate(optimizer.param_groups):
        if n <= 1:
            param_group["lr"] = lr*config.encoder_decay
        else:
            param_group["lr"] = lr
    return lr

def get_group_parameters(config,model):
    decoder_lr = config.lr 
    encoder_lr = config.lr*config.encoder_decay
    weight_decay = config.weight_decay 

    params = list(model.named_parameters())
    no_decay = ['bias','norm']
    other = ['de_']
    no_main = no_decay + other
    print([n for n,p in params if any(nd in n for nd in other) and not any(nd in n for nd in no_decay)])
    param_group = [
        {'params':[p for n,p in params if not any(nd in n for nd in no_main)],'weight_decay':weight_decay,'lr':encoder_lr},
        {'params':[p for n,p in params if not any(nd in n for nd in other) and any(nd in n for nd in no_decay) ],'weight_decay':0,'lr':encoder_lr},
        {'params':[p for n,p in params if any(nd in n for nd in other) and any(nd in n for nd in no_decay) ],'weight_decay':0,'lr':decoder_lr},
        {'params':[p for n,p in params if any(nd in n for nd in other) and not any(nd in n for nd in no_decay) ],'weight_decay':weight_decay,'lr':decoder_lr},
    ]
    return param_group

def save_model(config, epoch, model, optimizer, loss_scaler, checkpoint_paths,loss):
    os.makedirs(checkpoint_paths, exist_ok=True)
    to_save = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'scaler': loss_scaler.state_dict(),
    }
    if loss == None:
        torch.save(to_save, os.path.join(checkpoint_paths, 'latest_None_checkpoint.pth'))
    elif loss == "best":
        torch.save(to_save, os.path.join(checkpoint_paths, 'best_checkpoint.pth'))
    else:
        torch.save(to_save, os.path.join(checkpoint_paths, '{}_{}_checkpoint.pth'.format(epoch,loss)))

def plot_signal(epoch, pred, samples, mask, data_type, fig_path):
    '''
    y_pred:[bs, len, patch_size]
    y_true:[bs, n_parcs, patch_size*num_patch_tokens]
    mask:[bs, len]
    '''
    # convert to numpy
    pred = pred.to('cpu').detach().numpy()[0]
    samples = samples.to('cpu').detach().numpy()[0]
    mask = mask.to('cpu').detach().numpy()[0]

    # reshape
    patch_size = pred.shape[1]
    seq_len = samples.shape[1]
    pred = np.reshape(pred, samples.shape)
    mask = np.reshape(mask, (samples.shape[0], -1))

    # only show 0.6*t
    seq_len = int(1*seq_len)
    pred = pred[:, :seq_len]
    samples = samples[:, :seq_len]
    mask = mask[:, :int(seq_len//patch_size)]

    show_parcs = [0, 1, 2, -1]

    # plot sequences
    t = range(seq_len)
    fig, axs = plt.subplots(len(show_parcs), 1, figsize=(12, 8))
    for n_parc in range(len(show_parcs)):

        axs[n_parc].plot(t, samples[n_parc], label='Raw Signal', color='blue')
        axs[n_parc].plot(t, pred[n_parc], label='Prediction', color='red', linestyle='--')
        max_y = max(abs(np.min(samples[n_parc])), abs(np.max(samples[n_parc])))
        axs[n_parc].set_ylim((-1.1*max_y, 1.1*max_y))
        xmin, xmax, ymin, ymax = axs[n_parc].axis()
        axs[n_parc].legend(loc='upper right').set_alpha(0.5)

        axs[n_parc].grid(which='major', axis='x', color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
        axs[n_parc].set_xticks(np.arange(0, seq_len, patch_size))

        cors = []
        r2s = []
        for i in t:
            if i % patch_size == 0:
                if mask[n_parc, int(i/patch_size)] == 1:
                    axs[n_parc].fill_between([i, i+patch_size], ymin, ymax, color='gray', alpha=0.3)
                    if not np.all(np.abs(samples[n_parc, i:i+patch_size]) == 0):
                        cors.append(np.corrcoef(pred[n_parc, i:i+patch_size], samples[n_parc, i:i+patch_size])[0, 1])
                        r2s.append(r2_score(pred[n_parc, i:i+patch_size], samples[n_parc, i:i+patch_size]))
        if len(cors)!=0:
            cor = np.mean(np.array(cors))
            r2 = np.mean(np.array(r2s))
        else:
            cor, r2 = 0, 0

        # set title
        if n_parc != (len(show_parcs)-1):
            axs[n_parc].set_title(f'Parc{n_parc+1:02d} Cor:{cor:.2f} R2:{r2:.2f}')
        else:
            axs[n_parc].set_title(f'Parc N Cor:{cor:.2f} R2:{r2:.2f}')

    plt.tight_layout()
    os.makedirs(fig_path, exist_ok=True)
    if data_type != None:
        plt.savefig(os.path.join(fig_path, '{}_{}_predict.png'.format(epoch[0], data_type[0])))
    else:
        plt.savefig(os.path.join(fig_path, 'epoch{}_predict.png'.format(epoch)))
    plt.close(fig)

def plot_band_signal(subj_no, pred, samples, mask, data_type, fig_path):

    # convert to numpy
    pred = pred[0]
    samples = samples[0]
    mask = mask.numpy()[0]

    # reshape
    patch_size = pred.shape[1]
    seq_len = samples.shape[1]
    pred = np.reshape(pred, samples.shape)
    mask = np.reshape(mask, (samples.shape[0], -1))

    # only show 0.6*t
    # seq_len = int(0.6*seq_len)
    pred = pred[:, :seq_len]
    samples = samples[:, :seq_len]
    mask = mask[:, :int(seq_len//patch_size)]
    

    show_parcs = [0, 1, 2, -1]

    # plot sequences
    t = range(seq_len)
    fig, axs = plt.subplots(len(show_parcs), 1, figsize=(12, 8))
    for n_parc in range(len(show_parcs)):

        axs[n_parc].plot(t, samples[n_parc], label='Raw Signal', color='blue')
        axs[n_parc].plot(t, pred[n_parc], label='Prediction', color='red', linestyle='--')
        max_y = max(abs(np.min(samples[n_parc])), abs(np.max(samples[n_parc])))
        axs[n_parc].set_ylim((-1.1*max_y, 1.1*max_y))
        xmin, xmax, ymin, ymax = axs[n_parc].axis()
        axs[n_parc].legend(loc='upper right').set_alpha(0.5)

        axs[n_parc].grid(which='major', axis='x', color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
        axs[n_parc].set_xticks(np.arange(0, seq_len, patch_size))

        cors = []
        r2s = []
        for i in t:
            if i % patch_size == 0:
                if mask[n_parc, int(i/patch_size)] == 1:
                    axs[n_parc].fill_between([i, i+patch_size], ymin, ymax, color='gray', alpha=0.3)
                    cors.append(np.corrcoef(pred[n_parc, i:i+patch_size], samples[n_parc, i:i+patch_size])[0, 1])
                    r2s.append(r2_score(pred[n_parc, i:i+patch_size], samples[n_parc, i:i+patch_size]))
        cor = np.mean(np.array(cors))
        r2 = np.mean(np.array(r2s))

        # set title
        if n_parc != (len(show_parcs)-1):
            axs[n_parc].set_title(f'Parc{n_parc+1:02d} Cor:{cor:.2f} R2:{r2:.2f}')
        else:
            axs[n_parc].set_title(f'Parc N Cor:{cor:.2f} R2:{r2:.2f}')

    plt.tight_layout()
    os.makedirs(fig_path, exist_ok=True)
    plt.savefig(os.path.join(fig_path, '{}_{}_predict.png'.format(subj_no[0], data_type[0])))
    plt.close(fig)

def plot_band_r(total_band_cor, total_band_r2, freq_tags, save_path):
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    axs[0].plot(range(len(freq_tags)), total_band_cor, marker='x', color='black')
    axs[0].set_ylim((0, 1))
    axs[0].set_xticks(range(len(freq_tags)))
    axs[0].set_xticklabels(freq_tags)
    axs[0].set_title("r")
    axs[0].grid(True)

    total_band_r2 = [x if x >= 0 else 0 for x in total_band_r2]
    axs[1].plot(range(len(freq_tags)), total_band_r2, marker='x', color='black')
    axs[1].set_ylim((0, 1))
    axs[1].set_xticks(range(len(freq_tags)))
    axs[1].set_xticklabels(freq_tags)
    axs[1].set_title("R^2")
    axs[1].grid(True)
    plt.tight_layout()
    plt.savefig(save_path)

def compute_f1_score(targets, predicted_classes):

    tp = np.sum((predicted_classes == 1) & (targets == 1))
    fp = np.sum((predicted_classes == 1) & (targets == 0))
    fn = np.sum((predicted_classes == 0) & (targets == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return f1

def compute_f1_score_multiclass(targets, predicted_classes, average='weighted'):
    unique_classes = np.unique(targets)
    f1_scores = []
    total_support = 0
    
    for cls in unique_classes:
        tp = np.sum((predicted_classes == cls) & (targets == cls))
        fp = np.sum((predicted_classes == cls) & (targets != cls))
        fn = np.sum((predicted_classes != cls) & (targets == cls))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

        if average == 'weighted':
            total_support += np.sum(targets == cls)
            f1_scores[-1] *= np.sum(targets == cls)  # Weighting F1 by the number of samples in each class
    
    if average == 'macro':
        return np.mean(f1_scores)
    elif average == 'weighted':
        return np.sum(f1_scores) / total_support
    else:
        raise ValueError("average must be 'macro' or 'weighted'")

def plot_confusion(targets, pred, target_name, fig_path):
    from sklearn.metrics import confusion_matrix, f1_score, recall_score, cohen_kappa_score
    import seaborn as sns
    import matplotlib.pyplot as plt
    '''
    pred:[n]
    targets:[n]
    '''
    if target_name in ["subj_type", "datatype"]:
        pred_label = np.argmax(pred, 1)
    else:
        pred_probs = 1 / (1 + np.exp(-pred))
        pred_label = np.where(pred_probs<0.5, 0, 1)
    
    cm = confusion_matrix(targets, pred_label)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(fig_path)
    acc = np.sum(targets == pred_label)/targets.shape[0]
    kappa = cohen_kappa_score(targets, pred_label)
    f1 = f1_score(targets, pred_label, average='weighted')
    if target_name=="subj_type":
        recall = recall_score(targets, pred_label, pos_label=1)
    else:
        recall = 0
    return acc, kappa, f1, recall
    
def plot_target(config, epoch, subj_no, pred, scale, data_type, fig_path):
    '''
    pred:[bs, class_n]
    scale:[bs]
    '''
    # convert to numpy
    pred = pred.to('cpu').detach().numpy()
    scale = scale.to('cpu').detach().numpy()
    plot_sub_n = config.test_batch_size

    if pred.shape[0] >= plot_sub_n:
        plt.figure()
        plt.scatter(range(plot_sub_n), pred[:plot_sub_n], label='Prediction', color='red')
        plt.scatter(range(plot_sub_n), scale[:plot_sub_n], label='Target', color='blue')
        max_y = max(np.max(scale[:plot_sub_n]), np.max(pred[:plot_sub_n]))
        plt.ylim(0, max_y*1.1)
        plt.legend(loc='upper right').set_alpha(0.5)
        x_name = [f'{n}-{d}' for n,d in zip(subj_no[:plot_sub_n], data_type[:plot_sub_n])]
        plt.xticks(range(plot_sub_n), x_name, color='blue', rotation=60)
        plt.title(config.clinical_target)
        plt.tight_layout()
        os.makedirs(fig_path, exist_ok=True)
        plt.savefig(os.path.join(fig_path, f'{config.clinical_target}-{epoch:03d}_predict.png'))
        plt.close()

def get_fixed_splits(names, root, seed=2024, test_ratio=0.2, val_ratio_in_train=0.2):
    """
    Fixed train/validation/test split.
    train ≈ (1 - test_ratio) * (1 - val_ratio_in_train)
            val   ≈ (1 - test_ratio) * val_ratio_in_train
            test  ≈ test_ratio
    """
    split_dir = os.path.join(root, "splits")
    os.makedirs(split_dir, exist_ok=True)
    split_files = {
        "train": os.path.join(split_dir, "train.pkl"),
        "val":   os.path.join(split_dir, "val.pkl"),
        "test":  os.path.join(split_dir, "test.pkl"),
    }

    if all(os.path.exists(p) for p in split_files.values()):
        train = pickle.load(open(split_files["train"], "rb"))
        val   = pickle.load(open(split_files["val"], "rb"))
        test  = pickle.load(open(split_files["test"], "rb"))
        return train, val, test

    names_sorted = sorted(names)  
    rng = random.Random(seed)
    rng.shuffle(names_sorted)

    n = len(names_sorted)
    n_test = int(round(n * test_ratio))
    test = names_sorted[:n_test]
    trainval = names_sorted[n_test:]

    n_val = int(round(len(trainval) * val_ratio_in_train)) 
    val = trainval[:n_val]
    train = trainval[n_val:]

    with open(split_files["train"], "wb") as f: pickle.dump(train, f)
    with open(split_files["val"],   "wb") as f: pickle.dump(val, f)
    with open(split_files["test"],  "wb") as f: pickle.dump(test, f)

    return train, val, test


