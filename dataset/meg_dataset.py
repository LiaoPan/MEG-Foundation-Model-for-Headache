import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
from scipy.stats import zscore
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from  torch.utils.data import DataLoader
from scipy.signal import resample_poly
from scipy.signal import butter, filtfilt

import sys
sys.path.append('../')
from config import Config_MAE_Clinical_predict
import mae_utils as ut

sub_type_dict = {
    "HC": 0,
    "CM": 1,
    "EM": 2,
    "NDPH": 3,
    "TTH": 4,
}

datatype_dict = {
    "rest_5m":0,
    "AEF_trials":1,
    "SEF_trials":2,
    "SEF_L_trials":2,
    "SEF_R_trials":3,
    "AEF_trials_0.5s":1,
    "SEF_L_trials_0.5s":2,
    "SEF_R_trials_0.5s":3,
}

class MEGDataset(Dataset):

    def __init__(self,root_path, clip_points, num_parcs, chan_type):
        super(MEGDataset, self).__init__()
        
        self.root_path = root_path
        self.clip_points = clip_points
        self.num_parcs = num_parcs
        self.chan_type = chan_type
        self.data_container = []
        self._init_data()

    def _init_data(self):

        if self.chan_type == "mag":   
            start_c = 0  
        elif self.chan_type == "grad1":
            start_c = 1
        else:
            start_c = 2

        data = []
        for data_type in ['rest_5m', 'AEF', 'SEF']: # 'AEF', 'SEF', 'rest_5m'
            data_f = os.listdir(f'{self.root_path}/{data_type}')
            data_f = [f for f in data_f if '.npy' in f]
            data_f.sort()
            for f in data_f[:]:
                arr = np.load(f'{self.root_path}/{data_type}/{f}')
                arr = self.z_score_seq(np.transpose(arr, (1, 0)))
                num_seq = arr.shape[1]//self.clip_points
                for seq_n in range(num_seq):  # num_seq
                    if self.num_parcs == 25:
                        seq = arr[list(range(start_c, 300, 12)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                    elif self.num_parcs == 51:  
                        seq = arr[list(range(start_c, 306, 6)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                    elif self.num_parcs == 102:  
                        seq = arr[list(range(start_c, 306, 3)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]

                    elif self.num_parcs == 75:
                        initial_indices = list(range(0, 300, 12))
                        final_indices = []
                        for index in initial_indices:
                            final_indices.extend([index, index + 1, index + 2])
                        seq = arr[final_indices, seq_n*self.clip_points:(seq_n+1)*self.clip_points]

                    elif self.num_parcs == 306 or self.chan_type=="parc":
                        seq = arr[:, seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                    
                    else:
                        raise ValueError("check num_parcs.")
                    
                    # get subj info
                    subj_no = f'{f[:-4]}_seq{seq_n:03d}'
                    # data format 
                    data.append({
                        'data': seq,
                        'data_type': data_type,
                        'subj_no': subj_no,
                        })
        self.data_container = data
        del data
            
    def __getitem__(self, item):

        sample = self.data_container[item]
        return sample

    def __len__(self):

        return len(self.data_container)
    
    def z_score_array(self, arr): # map array to z
        z_scores = (arr - np.mean(arr)) / np.std(arr)
        return z_scores
    
    def z_score_seq(self, arr): # map every channel to z
        arr_norm = np.zeros(arr.shape)
        c = arr.shape[0]
        for c_n in range(c):
            arr_norm[c_n] = self.z_score_array(arr[c_n])
        return arr_norm
        

class ClinicalDataset(Dataset):
    def __init__(self,root_path, config):
        super(ClinicalDataset, self).__init__()

        self.root_path = root_path
        self.clip_points = config.seq_len
        self.num_parcs = config.num_parcs
        self.target_path = config.target_path
        self.target_name = config.clinical_target
        self.target_arr_path = config.target_arr_path
        self.chan_type = config.chan_type
        self.selected_data= config.selected_data
        self.outdim = config.outdim
        self.use_data = config.use_data
        self.model_name = config.model_name
        self.select_grp = config.select_grp

        self.data_container = []
        self._init_data()

    def _init_data(self):
        if self.chan_type == "mag":   
            start_c = 0  
        elif self.chan_type == "grad1":
            start_c = 1
        else:
            start_c = 2
        
        if self.selected_data == None:
            data_types = ['AEF_trials', 'SEF_L_trials', 'SEF_R_trials', 'rest_5m']
        else:
            data_types = [self.selected_data]

        data = []
        print(f"data_types:{data_types}")
        for data_type in data_types: # 'AEF', 'SEF', 'rest_5m'
            data_f = os.listdir(f'{self.root_path}/{data_type}')
            data_f = [f for f in data_f if '.npy' in f]
            data_f.sort()

            for f in data_f[:]:
                # if we have target and target is not nan
                grp, no = f.split("_")[0], f.split(".")[0].split("_")[1]

                if self.target_name == "subj_type":
                    if self.outdim == 2:
                        if grp not in ["HC", self.select_grp]:
                            continue
                        else:
                            target = 0 if f.split("_")[0] == "HC" else 1
                    elif self.outdim == 5:
                        target = sub_type_dict[f.split("_")[0]]
                    else:
                        raise ValueError("num of subj_types error.")
                    
                elif self.target_name == "datatype":
                        target = datatype_dict[data_type]
                else:
                    target_data = pickle.load(open(f"{self.target_path}/{self.target_name}.pkl", "rb"))
                    if f"{grp}-{no}" not in target_data:
                        continue
                    else:
                        target = target_data[f"{grp}-{no}"]

                arr = np.load(f'{self.root_path}/{data_type}/{f}')
                if self.use_data!="seq":
                    subj_no = f'{f[:-4]}'
                    # data format 
                    data.append({
                        'data': arr,
                        'data_type': data_type,
                        'subj_no': subj_no,
                        f'{self.target_name}': target,
                        })
                else:
                    arr = arr.T
                    # 基线对齐 
                    if data_type != 'rest_5m':
                        arr = arr.reshape(306, -1, 100)
                        arr = (arr-np.mean(arr[:,:,:30], axis=2, keepdims=True))/np.std(arr[:,:,:30], axis=2, keepdims=True)
                        arr = arr.reshape(306, -1)
                    else:
                        arr = self.z_score_seq(arr)
                    num_seq = arr.shape[1]//self.clip_points
                    for seq_n in range(num_seq):     
                        if self.num_parcs == 25:      
                            seq = arr[list(range(start_c, 300, 12)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                        elif self.num_parcs == 51:      
                            seq = arr[list(range(start_c, 306, 6)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                        elif self.num_parcs == 102:      
                            seq = arr[list(range(start_c, 306, 3)), seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                        elif self.num_parcs == 75:
                            initial_indices = list(range(0, 300, 12))
                            final_indices = []
                            for index in initial_indices:
                                final_indices.extend([index, index + 1, index + 2])
                            seq = arr[final_indices, seq_n*self.clip_points:(seq_n+1)*self.clip_points]
                        elif self.num_parcs == 306 or self.chan_type=="parc":
                            seq = arr[:, seq_n*self.clip_points:(seq_n+1)*self.clip_points]    
                        else:
                            raise ValueError("check num_parcs.")
                        
                        subj_no = f'{f[:-4]}_seq{seq_n:03d}'
                            
                        # data format 
                        data.append({
                            'data': seq,
                            'data_type': data_type,
                            'subj_no': subj_no,
                            f'{self.target_name}': target,
                            })
               
        self.data_container = data
        del data
            
    def __getitem__(self, item):

        sample = self.data_container[item]
        return sample

    def __len__(self):

        return len(self.data_container)
    
    def z_score_array(self, arr): # map array to z
        z_scores = (arr - np.mean(arr)) / np.std(arr)
        return z_scores
    
    def z_score_seq(self, arr): # map every channel to z
        arr_norm = np.zeros(arr.shape)
        c = arr.shape[0]
        for c_n in range(c):
            arr_norm[c_n] = self.z_score_array(arr[c_n])
        return arr_norm

class SubjDataset(Dataset):
    def __init__(self,root_path, config):
        super(SubjDataset, self).__init__()

        self.root_path = root_path
        self.select_grp = config.select_grp
        self.data_type = config.selected_data
        self.class_n = config.outdim

        self.data_container = []
        self._init_data()

    def _init_data(self):
        data = []
        data_f = os.listdir(self.root_path)
        data_f = [f for f in data_f if '.npy' in f]
        data_f.sort()
        for f in data_f:
            grp = f.split("_")[0]
            name = f.split(".")[0]
            if self.class_n==2:
                if grp not in ["HC", self.select_grp]:
                    continue
                else:
                    target = 0 if grp=="HC" else 1
            if self.class_n==3:
                if grp=="HC":
                    target=0
                elif grp=="CM":
                    target=1
                else:
                    target=2
            arr = np.load(f'{self.root_path}/{f}')
            if np.isnan(arr).any or np.isinf(arr).any:
                ValueError("input seq has nan or inf.")
            # data format 
            data.append({
                'data': arr,
                'data_type': self.data_type,
                'subj_no': name,
                'subj_type': target,
                })  
        self.data_container = data
        del data
            
    def __getitem__(self, item):

        sample = self.data_container[item]
        return sample

    def __len__(self):

        return len(self.data_container)
    
        
