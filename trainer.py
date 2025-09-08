import torch
import time
import numpy as np
import math, sys
import os
from sklearn.metrics import r2_score
import pickle
import torch.nn as nn

import sys
sys.path.append('../')
import mae_utils as ut

def cal_r(subj_no, y_pred, y_true, mask):
    '''
    y_pred:[bs, len, patch_size]
    y_true:[bs, n_parcs, num_patch_tokens*patch_size]
    mask:[bs, len]
    '''
    cor_coeffs = []
    R2_score = []
    with torch.no_grad():
        y_true = torch.reshape(y_true, y_pred.shape)
        y_pred = y_pred[mask == 1]
        y_true = y_true[mask == 1]
        for i in range(y_pred.shape[0]):
            if not torch.all(abs(y_true[i]).eq(0)):
                cor_matrix = np.corrcoef(y_pred[i].numpy(), y_true[i].numpy())
                cor_coeffs.append(cor_matrix[0, 1])
                R2_score.append(r2_score(y_pred[i].numpy(), y_true[i].numpy()))
        co = np.nanmean(cor_coeffs)
        r2 = np.nanmean(R2_score)
    return co, r2

def get_grad_norm_(parameters, norm_type: float = 2.0):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == float('inf'):
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    return total_norm

class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, grad_acum_step, remaining_steps, data_iter_step, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True, data_loader=None):
        # if (data_iter_step + 1)>(len(data_loader)-remaining_steps):
        #     loss = loss / remaining_steps
        # else:
        #     loss = loss / grad_acum_step
        loss = loss / grad_acum_step
        self._scaler.scale(loss).backward(create_graph=create_graph) # loss backward
        if (data_iter_step + 1) % grad_acum_step == 0:
        # if (data_iter_step + 1) % grad_acum_step == 0 or (data_iter_step + 1)==len(data_loader):
            if clip_grad is not None:
                assert parameters is not None, "parameters is None"
                self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)

            self._scaler.step(optimizer)
            self._scaler.update()
            optimizer.zero_grad()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)

def train_one_epoch(model,data_loader,sampler, output_path, optimizer,device,epoch,loss_scaler, log_writer=None,config=None,
                    start_time = None,model_without_ddp=None):
    model.train(True)

    total_loss = []
    total_cor = []
    total_r2 = []
    accum_iter = config.accum_iter
    assert config.update_bs%config.batch_size ==0, "batch_size must be devided by 128."
    grad_acum_step = config.update_bs//config.batch_size
    remaining_steps = len(data_loader)%config.update_bs
    steps_per_epoch = len(data_loader)//grad_acum_step
    if config.local_rank == 0:
        print(f"loader lenght: {len(data_loader)}")
        print(f"{steps_per_epoch}step/epoch")
    optimizer.zero_grad()

    if torch.cuda.device_count() > 1:
        sampler.set_epoch(epoch) # shuffle
    for data_iter_step, batchs in enumerate(data_loader):
        samples = batchs['data'].float()
        data_type = batchs['data_type']
        subj_no = batchs['subj_no']
        if data_iter_step % accum_iter == 0:
            ut.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, config)
        samples = samples.to(device)
        if torch.isnan(samples).any() == True:
            print(data_iter_step)
            sys.exit(1)

        with torch.cuda.amp.autocast(enabled=True):
            x_proj, loss, pred, mask, cls_token, tokens, de_token = model.forward(samples, config.mask_ratio)
        
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training at step {data_iter_step} epoch {epoch}")
            sys.exit(1)

        loss_scaler(grad_acum_step, remaining_steps, data_iter_step, loss, optimizer, parameters=model.parameters(), clip_grad=config.clip_grad, data_loader=data_loader)

        if (epoch % config.save_freq == 0 or epoch + 1 == config.num_epoch) and epoch != 0 and config.local_rank == 0:
            if data_iter_step == 0:
                ut.plot_signal(epoch, pred, samples, mask, None, os.path.join(output_path, 'plot'))

        
        pred = pred.to('cpu').detach()
        samples = samples.to('cpu').detach()
        mask = mask.to('cpu').detach()
        cor, r2 = cal_r(subj_no, pred, samples, mask)
        
        total_loss.append(loss_value)
        total_cor.append(cor)
        total_r2.append(r2)

        # record
        record_step = epoch*steps_per_epoch+(data_iter_step + 1)//grad_acum_step
        if log_writer is not None and (data_iter_step + 1) % grad_acum_step == 0:
            lr = optimizer.param_groups[0]["lr"]
            log_writer.log('train_loss_step', loss_value, step=record_step)
            log_writer.log('lr', lr, step=record_step)
            log_writer.log('cor', cor, step=record_step)
            log_writer.log('R2', r2, step=record_step)
            if start_time is not None:
                log_writer.log('time (min)', (time.time() - start_time) / 60.0, step=record_step)

    
    if config.local_rank == 0:
        print(epoch)
        print(f'[Epoch {epoch}] loss: {np.mean(total_loss)}')

    return np.mean(total_cor),np.mean(total_r2), np.mean(total_loss), record_step

def test_model(model, device, epoch, config, test_dataloader, output_path):
    total_loss = []
    total_cor = []
    total_r2 = []
    test_subjs = []
    test_types = []
    model.eval()
    with torch.no_grad():
        for data_iter_step, batchs in enumerate(test_dataloader):
            if data_iter_step<130:
                samples = batchs['data'].float()
                data_type = batchs['data_type']
                subj_no = batchs['subj_no']
                if not os.path.exists(f"{output_path}/test_dataset.pkl"):
                    test_subjs.extend(subj_no)
                    test_types.extend(data_type)
                samples = samples.to(device)
                # test model
                with torch.cuda.amp.autocast(enabled=True):
                    x_proj, loss, pred, mask, cls_token, tokens, de_token = model.forward(samples, config.mask_ratio)
                
                if config.local_rank == 0:
                    if config.test_model_folder == None:
                        ut.plot_signal(subj_no, pred, samples, mask, data_type, os.path.join(output_path, f'test_plot/epoch{epoch:03d}'))

                loss_value = loss.item()
                pred = pred.to('cpu').detach()
                samples = samples.to('cpu').detach()
                mask = mask.to('cpu').detach()
                cor, r2 = cal_r(subj_no, pred, samples, mask)
                total_loss.append(loss_value)
                total_cor.append(cor)
                total_r2.append(r2)

        # save Test Dataset
        if not os.path.exists(f"{output_path}/test_dataset.pkl"):
            test_dataset = [f"{subj}-{data_t}" for subj, data_t in zip(test_subjs, test_types)]
            pickle.dump(test_dataset, open(f"{output_path}/test_dataset.pkl", "wb"))
    return np.mean(total_cor), np.mean(r2), np.mean(total_loss)


def val_model(model, device, epoch, config, val_dataloader, output_path):
    total_loss = []
    total_cor = []
    total_r2 = []
    val_subjs = []
    val_types = []
    model.eval()
    with torch.no_grad():
        for data_iter_step, batchs in enumerate(val_dataloader):
            if data_iter_step<130:
                samples = batchs['data'].float()
                data_type = batchs['data_type']
                subj_no = batchs['subj_no']
                if not os.path.exists(f"{output_path}/val_dataset.pkl"):
                    val_subjs.extend(subj_no)
                    val_types.extend(data_type)
                samples = samples.to(device)
                # test model
                with torch.cuda.amp.autocast(enabled=True):
                    x_proj, loss, pred, mask, cls_token, tokens, de_token = model.forward(samples, config.mask_ratio)
                
                if config.local_rank == 0:
                    if config.val_model_folder == None:
                        ut.plot_signal(subj_no, pred, samples, mask, data_type, os.path.join(output_path, f'val_plot/epoch{epoch:03d}'))

                loss_value = loss.item()
                pred = pred.to('cpu').detach()
                samples = samples.to('cpu').detach()
                mask = mask.to('cpu').detach()
                cor, r2 = cal_r(subj_no, pred, samples, mask)
                total_loss.append(loss_value)
                total_cor.append(cor)
                total_r2.append(r2)

        # save Test Dataset
        if not os.path.exists(f"{output_path}/val_dataset.pkl"):
            val_dataset = [f"{subj}-{data_t}" for subj, data_t in zip(val_subjs, val_types)]
            pickle.dump(val_dataset, open(f"{output_path}/val_dataset.pkl", "wb"))
    return np.mean(total_cor), np.mean(r2), np.mean(total_loss)


def bands_test_model(model, epoch_name, device,config, test_dataloader, model_folder, test_tag):
    fs = 100

    freq_band = [[1,45],[1,4],[4,7],[7,13],[13,30],[30,45]]# 
    freq_tags = ["0_wb", "1_delta", "2_theta", "3_alpha", "4_beta", "5_gamma"] # 

    total_cor = []
    total_r2 = []
    test_subjs = []
    test_types = []
    model.eval()
    with torch.no_grad():
        for data_iter_step, batchs in enumerate(test_dataloader):
            samples = batchs['data'].float()
            data_type = batchs['data_type']
            subj_no = batchs['subj_no']
            test_subjs.extend(subj_no)
            test_types.extend(data_type)
            samples = samples.to(device)
            # test model
            with torch.cuda.amp.autocast(enabled=True):
                x_proj, loss, pred, mask, cls_token, tokens, de_token= model.forward(samples, config.mask_ratio)
            mask = mask.to('cpu').detach()
            cls_token = cls_token.to('cpu').detach()
            de_token = de_token.to('cpu').detach()

            band_cor = []
            band_r2 = []
            for band, tag in zip(freq_band, freq_tags):
                fig_path = f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}"
                pred_f, samples_f = ut.signal_bandpass_filter(pred, samples, band, tag, fs)
       
                if tag == "0_wb":
                    # save result arr
                    os.makedirs(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_arr", exist_ok=True)
                    os.makedirs(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_tokens", exist_ok=True)
                    os.makedirs(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_de_tokens", exist_ok=True)
                    for i in range(len(subj_no)):
                        np.save(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_arr/{subj_no[i]}_{data_type[i]}_sample.npy", samples_f[i])
                        np.save(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_arr/{subj_no[i]}_{data_type[i]}_pred.npy", pred_f[i])
                        np.save(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_arr/{subj_no[i]}_{data_type[i]}_mask.npy", mask.numpy()[i])

                        # save cls_token
                        np.save(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_tokens/{subj_no[i]}_{data_type[i]}.npy", cls_token.numpy()[i])
                        np.save(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/{tag}_de_tokens/{subj_no[i]}_{data_type[i]}.npy", de_token.numpy()[i])
                
                # plot some results
                if config.local_rank == 0:
                    ut.plot_band_signal(subj_no, pred_f, samples_f, mask, data_type, fig_path)
                cor, r2 = cal_r(subj_no, torch.tensor(pred_f), torch.tensor(samples_f), mask)
                band_cor.append(cor)
                band_r2.append(r2)
            total_cor.append(band_cor)
            total_r2.append(band_r2)
        
        total_cor = np.array(total_cor)
        total_r2 = np.array(total_r2)
        total_band_cor = []
        total_band_r2 = []
        for band_n in range(len(freq_tags)):
            total_band_cor.append(np.mean(total_cor[:, band_n]))
            total_band_r2.append(np.mean(total_r2[:, band_n]))
        pickle.dump(total_band_cor, open(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/band_cor.pkl", "wb"))
        pickle.dump(total_band_r2, open(f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/band_r2.pkl", "wb"))
        ut.plot_band_r(total_band_cor, total_band_r2, freq_tags, f"{model_folder}/epoch_{epoch_name:03d}{test_tag}/r_R2.png")
        # save test dataset
        test_dataset = [f"{subj}-{data_t}" for subj, data_t in zip(test_subjs, test_types)]
        pickle.dump(test_dataset, open(f"{model_folder}/test_dataset(model).pkl", "wb"))
    return total_band_cor, total_band_r2
        
def finetune_one_epoch(config, model,data_loader, sampler, output_path, optimizer,device,epoch,loss_scaler, log_writer=None,
                    start_time = None,model_without_ddp=None):

    model.train(True)

    total_loss = []
    all_pred = []
    all_targets = []
    accum_iter = config.accum_iter
    assert config.update_bs%config.batch_size ==0, f"batch_size{config.batch_size} must be devided by {config.update_bs}."
    grad_acum_step = config.update_bs//config.batch_size
    remaining_steps = len(data_loader)%config.update_bs
    steps_per_epoch = len(data_loader)//grad_acum_step
    if config.local_rank == 0:
        print(f"loader lenght: {len(data_loader)}")
        print(f"{steps_per_epoch}step/epoch")
    optimizer.zero_grad()

    if config.clinical_target == "sex":
        pos_weight = 4105/1747
    elif config.clinical_target == "Nausea":
        pos_weight = 1764/3113
    else:
        pos_weight = 1764/3113
    pos_weight = torch.tensor(pos_weight, dtype=torch.float32)

    if torch.cuda.device_count() > 1:
        sampler.set_epoch(epoch) # shuffle
    for data_iter_step, batchs in enumerate(data_loader):
        samples = batchs['data'].float()
        targets = batchs[f"{config.clinical_target}"].float()
        # names = batchs['subj_no']
        # print([names, targets])

        if data_iter_step % accum_iter == 0:
            ut.adjust_layer_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, config)
        samples = samples.to(device)
        targets = targets.to(device)
    
        with torch.cuda.amp.autocast(enabled=True):
            if config.model_name=="mae":
                loss, pred, _, _ = model.forward(samples, targets, pos_weight)
            elif config.model_name in ["vit", "mlp", "lstm"]:
                pred = model(samples)
                if config.clinical_target in ["subj_type", "datatype"]:
                    loss_fn= torch.nn.CrossEntropyLoss()
                    loss=loss_fn(pred,targets.long())
                else:
                    pred = pred.squeeze(-1)
                    loss = ((pred - targets) ** 2).sum()/pred.shape[0]
            else:
                raise ValueError("check slected model name.")
        
        loss_value = loss.item()      
        loss_scaler(grad_acum_step, remaining_steps, data_iter_step, loss, optimizer, parameters=model.parameters(), clip_grad=config.clip_grad, data_loader=data_loader)
        
        if config.clinical_target in ["subj_type", "datatype"] or config.model_name in ["vit", "mlp", "lstm"]:
            pred = pred.to('cpu').detach().numpy()
        else:
            pred = pred[:, 0].to('cpu').detach().numpy()
        targets = targets.to('cpu').detach().numpy()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training at step {data_iter_step} epoch {epoch}")
            sys.exit(1)
        
        all_pred.extend(pred)
        all_targets.extend(targets)
        total_loss.append(loss_value)

         # record
        record_step = epoch*steps_per_epoch+(data_iter_step + 1)//grad_acum_step
        if log_writer is not None and (data_iter_step + 1) % grad_acum_step == 0:
            for lr_n in range(len(optimizer.param_groups)):
                lr = optimizer.param_groups[lr_n]["lr"]
                log_writer.log(f'lr{lr_n}', lr, step=record_step)
            log_writer.log('train_loss_step', loss_value, step=record_step)
            if start_time is not None:
                log_writer.log('time (min)', (time.time() - start_time) / 60.0, step=record_step)

    all_pred = np.array(all_pred)
    all_targets = np.array(all_targets)
    
    # confuse
    if (epoch % config.save_freq == 0 or epoch + 1 == config.num_epoch):
        if config.clinical_target in ["subj_type", "datatype", "sex", "Nausea", "Vomit", "Photophobia", "Phonophobia"]:
            os.makedirs(f"{output_path}/plot", exist_ok=True)
            fig_path = f"{output_path}/plot/epoch{epoch:03d}_confusion.png"
            acc, kappa, f1, recall = ut.plot_confusion(all_targets, all_pred, config.clinical_target, fig_path)
            if log_writer is not None:
                log_writer.log('train loss', loss, step=record_step)
                log_writer.log('train acc', acc, step=record_step)
                log_writer.log('train kappa', kappa, step=record_step)
                log_writer.log('train weighted_f1', f1, step=record_step)
                log_writer.log('train recall', recall, step=record_step)
   
    if config.local_rank == 0:
        print(epoch)
        print(f'[Epoch {epoch}] loss: {np.mean(total_loss)}')

    return np.mean(total_loss), record_step

def test_finetune_model(config, epoch, model, test_dataloader, output_path, device):
    total_loss = []
    model.eval()
    all_pred = []
    all_targets = []

    if config.clinical_target == "sex":
        pos_weight = 4105/1747
    elif config.clinical_target == "Nausea":
        pos_weight = 1764/3113
    else:
        pos_weight = 1764/3113
    pos_weight = torch.tensor(pos_weight, dtype=torch.float32)

    with torch.no_grad():
        print(f"test loader: {len(test_dataloader)}")
        for data_iter_step, batchs in enumerate(test_dataloader):
            subj_no = batchs['subj_no']
            datatypes  = batchs['data_type']
            samples = batchs['data'].float().to(device)
            targets = batchs[f"{config.clinical_target}"].float().to(device)
            # names = batchs['subj_no']
            # print(names)
            # print(targets)

            
            with torch.cuda.amp.autocast(enabled=True):
                if config.model_name=="mae":
                    loss, pred, cls_tokens, last_latents = model.forward(samples, targets, pos_weight)
                elif config.model_name in ["vit", "mlp", "lstm"]:
                    pred = model(samples)
                    if config.clinical_target in ["subj_type", "datatype"]:
                        loss_fn= torch.nn.CrossEntropyLoss()
                        loss=loss_fn(pred,targets.long())
                    else:
                        pred = pred.squeeze(-1)
                        loss = ((pred - targets) ** 2).sum()/pred.shape[0]
                else:
                    raise ValueError("check slected model name.")

            # save last latent 
            if config.model_name=="mae":
                cls_tokens = cls_tokens.to('cpu').detach().numpy()
                last_latents = last_latents.to('cpu').detach().numpy()
                for b in range(len(subj_no)):
                    os.makedirs(f"{output_path}/cls_tokens/{epoch}/{datatypes[b]}", exist_ok=True)
                    np.save(f"{output_path}/cls_tokens/{epoch}/{datatypes[b]}/{subj_no[b]}.npy", cls_tokens[b])
                    os.makedirs(f"{output_path}/last_latents/{epoch}/{datatypes[b]}", exist_ok=True)
                    np.save(f"{output_path}/last_latents/{epoch}/{datatypes[b]}/{subj_no[b]}.npy", last_latents[b])

            loss_value = loss.item() 
            if config.clinical_target in ["subj_type", "datatype"] or config.model_name in ["vit", "mlp", "lstm"]:
                pred = pred.to('cpu').detach().numpy()
            else:
                pred = pred[:, 0].to('cpu').detach().numpy()
            targets = targets.to('cpu').detach().numpy()
            
            all_pred.extend(pred)
            all_targets.extend(targets)
            total_loss.append(loss_value)
    all_pred = np.array(all_pred)
    all_targets = np.array(all_targets)
    
    acc = 0
    kappa = 0
    f1 = 0
    recall = 0
    if config.clinical_target in ["subj_type", "datatype", "sex", "Nausea", "Vomit", "Photophobia", "Phonophobia"]:
        # confuse
        os.makedirs(f"{output_path}/test_plot", exist_ok=True)
        fig_path = f"{output_path}/test_plot/epoch{epoch:03d}_confusion.png"
        acc, kappa, f1, recall = ut.plot_confusion(all_targets, all_pred, config.clinical_target, fig_path)

    save_path = f"{output_path}/pred"
    os.makedirs(save_path, exist_ok=True)
    if config.local_rank == 0:
        np.save(f"{save_path}/epoch{epoch:03d}preds.npy", all_pred)
        np.save(f"{save_path}/epoch{epoch:03d}targets.npy", all_targets)
    return np.mean(total_loss), acc, kappa, f1, recall


def valid_finetune_model(config, epoch, model, valid_dataloader, output_path, device):
    total_loss = []
    model.eval()
    all_pred = []
    all_targets = []

    if config.clinical_target == "sex":
        pos_weight = 4105/1747
    elif config.clinical_target == "Nausea":
        pos_weight = 1764/3113
    else:
        pos_weight = 1764/3113
    pos_weight = torch.tensor(pos_weight, dtype=torch.float32)

    with torch.no_grad():
        print(f"valid loader: {len(valid_dataloader)}")
        for data_iter_step, batchs in enumerate(valid_dataloader):
            subj_no = batchs['subj_no']
            datatypes  = batchs['data_type']
            samples = batchs['data'].float().to(device)
            targets = batchs[f"{config.clinical_target}"].float().to(device)
            # names = batchs['subj_no']
            # print(names)
            # print(targets)
            with torch.cuda.amp.autocast(enabled=True):
                if config.model_name=="mae":
                    loss, pred, cls_tokens, last_latents = model.forward(samples, targets, pos_weight)
                elif config.model_name in ["vit", "mlp", "lstm"]:
                    pred = model(samples)
                    if config.clinical_target in ["subj_type", "datatype"]:
                        loss_fn= torch.nn.CrossEntropyLoss()
                        loss=loss_fn(pred,targets.long())
                    else:
                        pred = pred.squeeze(-1)
                        loss = ((pred - targets) ** 2).sum()/pred.shape[0]
                else:
                    raise ValueError("check slected model name.")

            loss_value = loss.item() 
            if config.clinical_target in ["subj_type", "datatype"] or config.model_name in ["vit", "mlp", "lstm"]:
                pred = pred.to('cpu').detach().numpy()
            else:
                pred = pred[:, 0].to('cpu').detach().numpy()
            targets = targets.to('cpu').detach().numpy()
            
            all_pred.extend(pred)
            all_targets.extend(targets)
            total_loss.append(loss_value)
    all_pred = np.array(all_pred)
    all_targets = np.array(all_targets)
    
    acc = 0
    kappa = 0
    f1 = 0
    recall = 0
    if config.clinical_target in ["subj_type", "datatype", "sex", "Nausea", "Vomit", "Photophobia", "Phonophobia"]:
        # confuse
        os.makedirs(f"{output_path}/valid_plot", exist_ok=True)
        fig_path = f"{output_path}/valid_plot/epoch{epoch:03d}_confusion.png"
        acc, kappa, f1, recall = ut.plot_confusion(all_targets, all_pred, config.clinical_target, fig_path)

    return np.mean(total_loss), acc, kappa, f1, recall