import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
from .model import NeuroWeaveNet
from .utils import ensure_dir_exists

def get_dataloaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    ensure_dir_exists('./data')
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, pin_memory=True)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, pin_memory=True)
    
    return trainloader, testloader

def custom_loss(model, outputs, targets, criterion, lambda1, lambda2):
    base_loss = criterion(outputs, targets)
    
    l1_penalty = 0.0
    flops_penalty = 0.0
    
    for module in model.modules():
        if isinstance(module, type(model.fc1)):  # PrunableLinear
            gates = torch.sigmoid(module.gate_scores / module.temperature)
            l1_penalty += torch.sum(torch.abs(gates))
            flops_penalty += torch.sum(gates)
            
    return base_loss + lambda1 * l1_penalty + lambda2 * flops_penalty

def train_model(epochs=10, lambda1=0.001, lambda2=0.0001, device='cpu'):
    print(f"--- Training with lambda1={lambda1}, lambda2={lambda2} on {device} ---")
    trainloader, testloader = get_dataloaders()
    model = NeuroWeaveNet().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    temp_start = 2.0
    temp_end = 0.1
    
    metrics = {'epoch_times': [], 'accuracies': []}
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # Temperature annealing
        current_temp = temp_start - (temp_start - temp_end) * (epoch / max(1, epochs - 1))
        model.update_temperature(current_temp)
        
        # Dynamic Regrowth: every 5 epochs
        if epoch > 0 and epoch % 5 == 0:
            print(f"Epoch {epoch}: Dynamic Regrowth Triggered")
            with torch.no_grad():
                for module in model.modules():
                    if isinstance(module, type(model.fc1)) and hasattr(module.weight, 'grad') and module.weight.grad is not None:
                        grad_mag = torch.abs(module.weight.grad)
                        gates = torch.sigmoid(module.gate_scores / module.temperature)
                        mask = (gates < module.threshold)
                        
                        if mask.sum() > 0:
                            k = max(1, int(0.05 * mask.sum().item()))
                            masked_grads = grad_mag * mask.float()
                            # avoid topk on empty/too small tensor safely
                            k = min(k, masked_grads.numel())
                            if k > 0:
                                threshold_val = torch.topk(masked_grads.view(-1), k).values[-1]
                                reactivate_mask = masked_grads >= threshold_val
                                module.gate_scores[reactivate_mask] += 2.0
                            
        model.train()
        for data in trainloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = custom_loss(model, outputs, labels, criterion, lambda1, lambda2)
            loss.backward()
            optimizer.step()
            
        epoch_time = time.time() - start_time
        metrics['epoch_times'].append(epoch_time)
        
        # Evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data in testloader:
                inputs, labels = data[0].to(device), data[1].to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        accuracy = 100 * correct / total
        metrics['accuracies'].append(accuracy)
        sparsity_info = model.get_sparsity_info()
        print(f"Epoch {epoch+1}/{epochs} | Acc: {accuracy:.2f}% | Sparsity: {sparsity_info['overall']['sparsity']*100:.2f}% | Temp: {current_temp:.2f}")

    # Calculate inference time
    model.eval()
    inf_start = time.time()
    with torch.no_grad():
        for i, data in enumerate(testloader):
            inputs = data[0].to(device)
            _ = model(inputs)
            if i >= 10: break
    inf_time = (time.time() - inf_start) / 10.0
    
    final_metrics = {
        'test_accuracy': metrics['accuracies'][-1],
        'overall_sparsity': model.get_sparsity_info()['overall']['sparsity'],
        'inference_time_batch_sec': inf_time,
        'active_parameters': model.get_sparsity_info()['overall']['active'],
        'total_parameters': model.get_sparsity_info()['overall']['total']
    }
    
    return model, final_metrics
