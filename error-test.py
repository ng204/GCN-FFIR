# tools/smoke_test.py
import numpy as np
import torch
from feeders.feeder import Feeder
from utils import import_class

# path to your generated npz
npz_path = './fish_dataset/train_group.npz'

# change to match your model class path and args
MODEL_CLASS = 'model.gcn_devLSTM.Model'   # adjust if different
MODEL_ARGS = {
    'num_class': 3,
    'num_point': 10,
    'num_person': 1,
    'num_gcn_scales': 3,
    'graph': 'graph.distance_weighted.AdjMatrixGraph',
    'labeling_mode': None,
    'choose_model': 'LSTM',
    'hidden_size': [64,64,64],
    'kernel_size': [3,3,3],
    'stride': [1,1,1],
    'dilation': [[1,1],[1,1],[1,1]],
    'in_channels': 5,           # set to the number of features you saved (e.g., 5 for cx,cy,w,h,diag)
    'coord_channel_idx': (0,1)
}

def main():
    # load a small dataset via Feeder (debug mode)
    feeder = Feeder(data_path=npz_path, split='train', debug=True, window_size=62,
                    random_choose=False, random_shift=False, random_move=False, center='frame',
                    use_mask_for_length=True)
    data, mask, label, idx = feeder[0]
    print('single sample shapes:', data.shape, mask.shape, label, idx)
    # batchify
    batch = np.stack([feeder[i][0] for i in range(min(4, len(feeder)))], axis=0)  # (N,C,T,V,M)
    batch_mask = np.stack([feeder[i][1] for i in range(min(4, len(feeder)))], axis=0)  # (N,T,V)
    batch_label = np.array([feeder[i][2] for i in range(min(4, len(feeder)))])
    print('batch shapes raw (np):', batch.shape, batch_mask.shape, batch_label.shape)

    # model
    Model = import_class(MODEL_CLASS)
    # after you built 'batch' (np array of shape (N,C,T,V,M))
    MODEL_ARGS['in_channels'] = int(batch.shape[1])
    print(f"[smoke_test] set MODEL_ARGS['in_channels'] = {MODEL_ARGS['in_channels']}")

    model = Model(**MODEL_ARGS)
    model = model.eval().cuda()

    # to torch
    data_t = torch.as_tensor(batch, dtype=torch.float32).cuda()
    mask_t = torch.as_tensor(batch_mask, dtype=torch.bool).cuda()
    out = model(data_t, mask=mask_t)
    print('model output shape:', out.shape)

if __name__ == '__main__':
    main()
#python error-test.py