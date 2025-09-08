import numpy as np 
import mne
import os
from scipy.stats import zscore
import pickle

from osl_dynamics.utils import plotting

def track_grp_subj(grp, subj_no):
    if grp == "EM":
        if subj_no >= 30:
            ori_grp = "MO"
            ori_subj_no = subj_no-30
        else:
            ori_grp = "MA"
            ori_subj_no = subj_no
    elif grp == "CM" and subj_no >= 200:
        ori_grp = "CM-MOH"
        ori_subj_no = subj_no-200
    else:
        ori_grp = grp
        ori_subj_no = subj_no
        
    return ori_grp, ori_subj_no

tag_ids = {
    'AEF':[67, 195],
    'SEF_L':[65, 193],
    'SEF_R':[66, 194],
}

main_folder = "meg_lm/results/meg_pretrain_MR0.2/new_meg306_3coord32_splitbysubj/epoch_495"
tmin = -0.1
tmax = 0.4
tags = ["SEF_R"]# "AEF", "SEF_L", "SEF_R"

for tag in tags:
    # 找到所有文件
    files = os.listdir(f"{main_folder}/0_wb_arr")
    samples = [f for f in files if tag.split('_')[0] in f and "sample.npy" in f]
    preds = [f for f in files if tag.split('_')[0] in f and "pred.npy" in f]
    masks = [f for f in files if tag.split('_')[0] in f and "mask.npy" in f]
    samples.sort()
    preds.sort()
    masks.sort()
    
    # 文件所对应信息
    grps = [f.split("_")[0] for f in samples]
    subjs = [int(f.split("_")[1]) for f in samples]
    seqs = [int(f.split("_")[2][-3:]) for f in samples]

    raw_all_epochs = []
    masked_all_epochs = []
    subj_all_epochs = []
    print(len(grps))
    for fn in range(len(grps)): # len(grps)，文件长度
        # load data and reshape what we want
        sample = np.load(f"{main_folder}/0_wb_arr/{samples[fn]}")
        pred = np.load(f"{main_folder}/0_wb_arr/{preds[fn]}")
        mask = np.load(f"{main_folder}/0_wb_arr/{masks[fn]}")
        subj_name = f"{grps[fn]}_{subjs[fn]:03d}"
        # print(subj_name)
        chs, patch_size, seq_n = sample.shape[0], pred.shape[1], sample.shape[1]//pred.shape[1]
        t_len = sample.shape[1]
        pred = pred.reshape(chs, -1)
        mask = mask.reshape(chs, -1)
        # print(mask.shape)

        # 如果需要找特定通道类型的响应，需要在这里筛选
        mask, sample, pred = mask[:], sample[:], pred[:]

        grp, subj, seq = grps[fn], subjs[fn], seqs[fn]
        ori_grp, ori_subj = track_grp_subj(grp, subj)

        # restore predicted signal (非mask处拼接回原来的数据)
        re_signal = np.zeros(sample.shape)
        for c in range(chs):
            for s in range(seq_n):
                if mask[c, s] == 1:
                    re_signal[c, s*patch_size:(s+1)*patch_size] = pred[c, s*patch_size:(s+1)*patch_size]
                else:
                    re_signal[c, s*patch_size:(s+1)*patch_size] = sample[c, s*patch_size:(s+1)*patch_size]
        
        # load raw
        raw = mne.io.read_raw_fif(f"meg_lm/s100_f45/{ori_grp}/{tag.split('_')[0]}/{ori_subj:03d}_{tag.split('_')[0]}_tsss_clean_raw/{ori_subj:03d}_{tag.split('_')[0]}_tsss_clean_preproc_raw.fif")

        new_array = raw.get_data(reject_by_annotation = "omit")
        # zscore
        meg_index = [i for i in range(len(raw.ch_names)) if "MEG" in raw.ch_names[i]]
        for i in meg_index:
            new_array[i, :] = zscore(new_array[i, :])
        raw_ = mne.io.RawArray(new_array, raw.info)

        start_index, end_index = seq*t_len, (seq+1)*t_len
        t1, t2 = raw_.times[start_index], raw_.times[end_index-1]
        raw__ = raw_.copy()
        raw__.crop(tmin=t1,tmax=t2)


        # pack arr
        pred_info = mne.create_info(
                        ch_names=[f"meg{c}" for c in range(chs)],
                        ch_types="misc",
                        sfreq=raw__.info["sfreq"],
                        verbose=False,
                    )
        pred_raw = mne.io.RawArray(re_signal, pred_info)
        # Copy timing info
        pred_raw.set_meas_date(raw__.info["meas_date"])
        pred_raw.__dict__["_first_samps"] = raw__.__dict__["_first_samps"]
        pred_raw.__dict__["_last_samps"] = raw__.__dict__["_last_samps"]
        pred_raw.__dict__["_cropped_samp"] = raw__.__dict__["_cropped_samp"]
        pred_raw.set_annotations(raw__._annotations)
        chan_raw = raw__.copy().pick("stim")
        chan_data = chan_raw.get_data()
        chan_info = mne.create_info(
            chan_raw.ch_names,
            raw__.info["sfreq"],
            ["stim"] * chan_data.shape[0],
        )
        chan_raw = mne.io.RawArray(chan_data, chan_info, verbose=False)
        pred_raw.add_channels([chan_raw], force_update_info=True)

        # if we can find events from raw
        try:    
            # ------------------------------- find raw evoke ---------------------------------------
            events__ = mne.find_events(raw__, stim_channel="STI101", min_duration=0.005, shortest_event=1)
            trig__ = list(set(events__[:, 2]))

            idx = []
            for i in range(events__.shape[0]):
                if events__[i,2] in trig__ and events__[i,0]-abs(tmin)*raw.info["sfreq"] >= start_index and events__[i,0]+abs(tmax)*raw.info["sfreq"] < end_index:
                    if events__[i,2] in tag_ids[tag]:
                        idx.append(i)

            if idx != []:
                epochs__ = mne.Epochs(raw__, events__[idx,:], tmin=tmin, tmax=tmax, preload=True)
                epochs__ = epochs__.get_data(picks="meg") # [n, c, t]
                epochs__ -= np.mean(
                                epochs__[:, :, : int(abs(tmin) * raw.info["sfreq"])],
                                axis=2,
                                keepdims=True,
                            )
                epochs___ = epochs__[:]
                masked_epochs = [[] for _ in range(306)]
                for i in range(len(idx)):
                    mask_id, mask_id_ = (events__[i,0]-raw__.first_samp)//patch_size, (events__[i,0]-raw__.first_samp+30)//patch_size
                    for c in range(chs):
                        if mask[c, mask_id] == 1 and mask[c, mask_id_] == 1:
                            masked_epochs[c].append(epochs___[i, c])
                z_epochs___ = masked_epochs
                raw_all_epochs.append(z_epochs___)
                subj_all_epochs.append(subj_name)

            
            # ------------------------------- find pred evoke ---------------------------------------
            pred_events = mne.find_events(pred_raw, stim_channel="STI101", min_duration=0.005, shortest_event=1)
            pred_trig = list(set(pred_events[:, 2]))
            idx = []
            # 提前删除不完全在区间内的events
            for i in range(pred_events.shape[0]):
                if pred_events[i,2] in pred_trig and pred_events[i,0]-abs(tmin)*raw.info["sfreq"] >= start_index and pred_events[i,0]+abs(tmax)*raw.info["sfreq"] < end_index:
                    if pred_events[i,2] in tag_ids[tag]:
                        idx.append(i)
            if idx != []:   
                print('/'*50)
                pred_epochs = mne.Epochs(pred_raw, pred_events[idx,:], tmin=tmin, tmax=tmax, preload=True)
                pred_epochs = pred_epochs.get_data(picks="misc") # [n, c, t]
                assert pred_epochs.shape[0] == len(idx), "some bad epochs dropped in pred."
                pred_epochs -= np.mean(
                                pred_epochs[:, :, : int(abs(tmin) * raw.info["sfreq"])],
                                axis=2,
                                keepdims=True,
                            )
                masked_epochs = [[] for _ in range(306)]
                for i in range(len(idx)):
                    mask_id, mask_id_ = (pred_events[i,0]-pred_raw.first_samp)//patch_size, (pred_events[i,0]-pred_raw.first_samp+30)//patch_size
                    for c in range(chs):
                        if mask[c, mask_id] == 1 and mask[c, mask_id_] == 1:
                            # print(pred_epochs[i, c].shape)
                            masked_epochs[c].append(pred_epochs[i, c])
                if any(masked_epochs):
                    # print(len(masked_epochs[0]))
                    # masked_epochs = np.array(masked_epochs)
                    z_masked_epochs = masked_epochs
                    masked_all_epochs.append(z_masked_epochs)
            
        
        except:
            print(f"{ori_grp}-{ori_subj}_{seq} can not find events.")

    print(len(subj_all_epochs))
    print(len(raw_all_epochs))
    print(len(masked_all_epochs))
    pickle.dump(subj_all_epochs, open(f"{main_folder}/{tag}_names.pkl", "wb"))
    pickle.dump(raw_all_epochs, open(f"{main_folder}/{tag}_raw.pkl", "wb"))
    pickle.dump(masked_all_epochs, open(f"{main_folder}/{tag}_pred.pkl", "wb"))
    
    





    # raw_all_epochs = np.concatenate(raw_all_epochs)
    # masked_all_epochs = np.concatenate(masked_all_epochs)
    # raw_all_epochs = raw_all_epochs.reshape(-1, raw_all_epochs.shape[-1])
    # assert raw_all_epochs.shape == masked_all_epochs.shape, f"shape not match.{raw_all_epochs.shape}{masked_all_epochs.shape}"
    # n_epochs = raw_all_epochs.shape[0]

    # # plot raw evoke
    # print("raw_all_epochs:", raw_all_epochs.shape)
    # np.save(f"{main_folder}/{tag}_raw_{chan_type}.npy", raw_all_epochs)
    # raw_all_epochs_avg = np.mean(raw_all_epochs, axis=0)
    # se_ts_epoch = np.std(raw_all_epochs, axis=0) / np.sqrt(raw_all_epochs.shape[0])

    # t = (np.arange(raw_all_epochs_avg.shape[0])) / raw.info["sfreq"] + tmin 
    # plotting.plot_line(
    #                     [t],
    #                     [raw_all_epochs_avg],
    #                     errors=[[raw_all_epochs_avg - se_ts_epoch], [raw_all_epochs_avg + se_ts_epoch]],
    #                     x_label="Time (s)",
    #                     y_label="Signal (a.u.)",
    #                     x_range=[t[0], t[-1]],
    #                     filename = f"{main_folder}/{tag}_raw_{chan_type}_{n_epochs}.png",
    #                     )


    # # plot predicted signal evoke
    # print("masked_all_epochs:", masked_all_epochs.shape)
    # np.save(f"{main_folder}/{tag}_pred_{chan_type}.npy", masked_all_epochs)
    # masked_all_epochs_avg = np.mean(masked_all_epochs, axis=0)
    # se_ts_masked_epochs = np.std(masked_all_epochs, axis=0) / np.sqrt(masked_all_epochs.shape[0])
    # t = (np.arange(masked_all_epochs_avg.shape[0])) / raw.info["sfreq"] + tmin 
    # plotting.plot_line(
    #                     [t],
    #                     [masked_all_epochs_avg],
    #                     errors=[[masked_all_epochs_avg - se_ts_masked_epochs], [masked_all_epochs_avg + se_ts_masked_epochs]],
    #                     x_label="Time (s)",
    #                     y_label="Signal (a.u.)",
    #                     x_range=[t[0], t[-1]],
    #                     filename = f"{main_folder}/{tag}_pred_{chan_type}_{n_epochs}.png",
    #                     )

    # # plot Raw-BrainLM
    # plotting.plot_line(
    #                     [t, t],
    #                     [raw_all_epochs_avg, masked_all_epochs_avg],
    #                     errors=[[raw_all_epochs_avg - se_ts_epoch, masked_all_epochs_avg - se_ts_masked_epochs], [raw_all_epochs_avg + se_ts_epoch, masked_all_epochs_avg + se_ts_masked_epochs]],
    #                     labels = ["Raw", "BrainLM"],
    #                     x_label="Time (s)",
    #                     y_label="Signal (a.u.)",
    #                     title = f"{tag} evoke",
    #                     x_range=[t[0], t[-1]],
    #                     filename = f"{main_folder}/{tag}_{chan_type}_{n_epochs}.png",
    #                     )