import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, threshold=1e-2):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.threshold = threshold
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()
        self.temperature = 2.0
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=False)
        nn.init.constant_(self.bias, 0.0)
        # Initialize gates to be roughly 1 after sigmoid
        nn.init.constant_(self.gate_scores, 2.0)
        
    def forward(self, x):
        # gate calculation
        gates = torch.sigmoid(self.gate_scores / self.temperature)
        
        # simulated hard pruning
        if not self.training:
            # strictly apply mask
            mask = (gates >= self.threshold).float()
            pruned_weights = self.weight * mask
        else:
            # During training: prune strictly, multiply with gates for flowing gradients
            mask = (gates >= self.threshold).float()
            pruned_weights = self.weight * gates * mask
            
        return F.linear(x, pruned_weights, self.bias)

    def get_sparsity(self):
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores / self.temperature)
            mask = (gates >= self.threshold).float()
            active = mask.sum().item()
            total = self.in_features * self.out_features
            return 1.0 - (active / total), active, total


class NeuroWeaveNet(nn.Module):
    def __init__(self):
        super(NeuroWeaveNet, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)
        
    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def update_temperature(self, temp):
        self.fc1.temperature = temp
        self.fc2.temperature = temp
        self.fc3.temperature = temp
        
    def get_sparsity_info(self):
        s1, a1, t1 = self.fc1.get_sparsity()
        s2, a2, t2 = self.fc2.get_sparsity()
        s3, a3, t3 = self.fc3.get_sparsity()
        
        total_active = a1 + a2 + a3
        total_params = t1 + t2 + t3
        
        overall_sparsity = 1.0 - (total_active / total_params) if total_params > 0 else 0
        
        return {
            'layer_1': {'sparsity': s1, 'active': a1, 'total': t1},
            'layer_2': {'sparsity': s2, 'active': a2, 'total': t2},
            'layer_3': {'sparsity': s3, 'active': a3, 'total': t3},
            'overall': {'sparsity': overall_sparsity, 'active': total_active, 'total': total_params}
        }
