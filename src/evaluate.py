import matplotlib.pyplot as plt
import torch

def plot_gates_histogram(model, save_path):
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, 'gate_scores') and isinstance(module.gate_scores, torch.nn.Parameter):
                gates = torch.sigmoid(module.gate_scores / module.temperature).cpu().numpy().flatten()
                all_gates.extend(gates.tolist())
    
    plt.figure(figsize=(10,6))
    plt.hist(all_gates, bins=50, color='skyblue', edgecolor='black')
    plt.title('Gate Value Distribution')
    plt.xlabel('Gate Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.close()

def plot_sparsity_vs_accuracy(results, save_path):
    lambdas = list(results.keys())
    # filter out non-lambda keys
    lambdas = [l for l in lambdas if l.startswith('lambda')]
    
    sparsities = [results[l]['overall_sparsity'] * 100 for l in lambdas]
    accuracies = [results[l]['test_accuracy'] for l in lambdas]
    
    plt.figure(figsize=(10,6))
    plt.plot(sparsities, accuracies, marker='o', linestyle='-', color='purple', markersize=8)
    for i, l in enumerate(lambdas):
        plt.annotate(f"{l}", (sparsities[i], accuracies[i]), textcoords="offset points", xytext=(0,10), ha='center')
        
    plt.title('Sparsity vs Accuracy Trade-off')
    plt.xlabel('Sparsity (%)')
    plt.ylabel('Test Accuracy (%)')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.close()
