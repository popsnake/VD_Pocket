import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import torch
import warnings
from sklearn import metrics
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch_geometric.data import Dataset, DataLoader
import pickle
import numpy as np
from torch_geometric.nn import EdgeConv,CGConv,HeteroConv, Linear, SAGEConv, GATConv, global_max_pool, MLP, AttentiveFP,global_mean_pool,BatchNorm,HANConv,HGTConv,GCN,HEATConv
from torch.utils.data.sampler import SubsetRandomSampler
import random
from torch_scatter import scatter_mean,scatter_sum,scatter_max
from sklearn.linear_model import LinearRegression
import scipy
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
import os

seed = 100
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
device = torch.device('cuda') 


class BIPLnet(torch.nn.Module):
    def __init__(self,metadata=None):
        super().__init__()
        self.ligandgnn = AttentiveFP(in_channels=18,hidden_channels=64,out_channels=16,edge_dim=12,num_timesteps=3,num_layers=3)
        self.proteingnn = AttentiveFP(in_channels=18,hidden_channels=64,out_channels=16,edge_dim=12,num_timesteps=3,num_layers=3)
        self.protein_seq_mpl = MLP(channel_list=[1024,2048,512,16],dropout=0.1)
        self.out = MLP(channel_list=[48,256,32,8,1],dropout=0.1)


    def forward(self, data):
        g_l = data[0]
        g_p = data[1]
        pro_seq = data[2]

        l = self.ligandgnn(x=g_l.x,edge_index=g_l.edge_index,edge_attr=g_l.edge_attr,batch=g_l.batch)
        p = self.proteingnn(x=g_p.x,edge_index=g_p.edge_index,edge_attr=g_p.edge_attr,batch=g_p.batch)
        p_seq = self.protein_seq_mpl(pro_seq)

        emb = torch.cat((l,p,p_seq),dim=1)

        y_hat = self.out(emb)
        return torch.squeeze(y_hat)


class PLBA_Dataset(Dataset):
    def __init__(self, *args):
        if(args[0]=="file"):
            filepath = args[1]
            f = open(filepath, 'rb')
            self.G_list = pickle.load(f)
            self.len = len(self.G_list)
        elif(args[0]=='list'):
            self.G_list = args[1]
            self.len = len(args[1])


    def __getitem__(self, index):
        G = self.G_list[index]
        return G[0], G[1], G[2], G[3]

    def __len__(self):
        return self.len

    def k_fold(self,train_idx,val_idx):
        train_list = [ self.G_list[i] for i in train_idx ]
        val_list = [self.G_list[i] for i in val_idx ]
        return train_list,val_list

    def merge(self,data):
        self.G_list += data
        return self.G_list

    def len(self):
        return self.len

    def get(self, idx):
        data = self.G_list[idx]
        return data


def set_gpu(data, device):
    data.pop(3)
    data_gpu = []
    for g in data:
        data_gpu.append(g.to(device))
    return data_gpu

def my_test(model, test_loader, out_dir):
    indices = []
    p_affinity = []
    g_affinity = []

    model.eval()
    global_idx = 0

    with torch.no_grad():
        for data in test_loader:

            # ===== ground truth affinity =====
            gt = data[0].y.detach().cpu().view(-1)
            batch_size = gt.size(0)

            g_affinity.extend(gt.tolist())
            indices.extend(list(range(global_idx, global_idx + batch_size)))
            global_idx += batch_size

            # ===== prediction =====
            data_gpu = set_gpu(data, device)
            predict = model(data_gpu).detach().cpu().view(-1)

            p_affinity.extend(predict.tolist())

    # ===== metrics =====
    mae = mean_absolute_error(g_affinity, p_affinity)
    rmse = mean_squared_error(g_affinity, p_affinity, squared=False)

    print("\n=== Ablation Test Metrics ===")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")

    # ===== save csv =====
    df = pd.DataFrame({
        "index": indices,
        "true_affinity": g_affinity,
        "pred_affinity": p_affinity
    })

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "test_predictions.csv")
    df.to_csv(csv_path, index=False)

    print(f"\nPrediction CSV saved to: {csv_path}")

    return mae, rmse

if __name__ == '__main__':
    """ Please use the process.py file to preprocess the raw data and set up the training, validation, and test sets """

    print("loading data")

    test_set = PLBA_Dataset('file','../data/test.pkl')

    test_loader = DataLoader(dataset=test_set, batch_size=128, pin_memory=True)

    # metadata = test_set[0][2].metadata()

    model = BIPLnet(metadata=None).to(device)
    dummy_data = next(iter(test_loader))
    dummy_data = set_gpu(dummy_data, device)
    model(dummy_data)

    filepath = './output/'
    m_state_dict = torch.load(filepath+'best_model.pt', map_location=device)
    model.load_state_dict(m_state_dict, False)
    
    my_test(model, test_loader, filepath)







