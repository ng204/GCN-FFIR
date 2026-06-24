import numpy as np
data = np.load('./fish_dataset/train_group.npz', allow_pickle=True)
x = data['x']
print(x.shape)
print(x[0, :, 0, 0, 0])