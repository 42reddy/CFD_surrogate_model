import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

path = "data/flowbench/LDC_NS_2D/128x128/"

all_X = []
all_Y = []

for family in ["harmonics", "nurbs", "skelneton"]:
    x = np.load(path + family + "_lid_driven_cavity_X.npz")["data"]
    y = np.load(path + family + "_lid_driven_cavity_Y.npz")["data"]

    Re = x[:, 0]
    sdf = x[:, 1]
    mask = x[:, 2] == 0        # 1 inside the obstacle, as in our simulations

    all_X.append(np.stack([mask, np.log10(Re), sdf], axis=1).astype(np.float32))
    all_Y.append(y[:, :3].astype(np.float32))      # u, v, p

X = np.concatenate(all_X)
Y = np.concatenate(all_Y)

# every shape is run at 10 Reynolds numbers, so split by shape and not by sample
shape_id = np.arange(len(X)) // 10
shapes = np.random.default_rng(0).permutation(shape_id.max() + 1)

train = np.isin(shape_id, shapes[:240])
val = np.isin(shape_id, shapes[240:270])
test = np.isin(shape_id, shapes[270:])

# bring u, v and p to the same size so they count equally in the loss
Y_scale = Y[train].std(axis=(0, 2, 3), keepdims=True)
Y /= Y_scale

train_X, train_Y = torch.from_numpy(X[train]), torch.from_numpy(Y[train])
val_X, val_Y = torch.from_numpy(X[val]), torch.from_numpy(Y[val])
test_X, test_Y = torch.from_numpy(X[test]), torch.from_numpy(Y[test])

train_loader = DataLoader(TensorDataset(train_X, train_Y), batch_size=16, shuffle=True)
val_loader = DataLoader(TensorDataset(val_X, val_Y), batch_size=16, shuffle=False)
