import torch
from src.train import train_model
from src.evaluate import plot_gates_histogram, plot_sparsity_vs_accuracy
from src.utils import ensure_dir_exists, save_json

def run_pipeline():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    ensure_dir_exists('results/plots')
    
    # 3 epochs locally for demonstration speed, change to 10 for full completion
    # as prompt asks for completion speed, but specifies train for 10 epochs
    epochs_val = 10 
    
    lambdas_to_test = [0.0001, 0.001, 0.01]
    all_metrics = {}
    best_model = None
    best_sparsity = -1
    
    for l_val in lambdas_to_test:
        model, metrics = train_model(epochs=epochs_val, lambda1=l_val, lambda2=l_val*0.1, device=device)
        all_metrics[f"lambda_{l_val}"] = metrics
        
        plot_gates_histogram(model, f'results/plots/histogram_lambda_{l_val}.png')
        
        if metrics['overall_sparsity'] > best_sparsity:
            best_sparsity = metrics['overall_sparsity']
            best_model = model
            torch.save(model.state_dict(), 'results/best_model.pth')
            
    plot_sparsity_vs_accuracy(all_metrics, 'results/plots/sparsity_vs_accuracy.png')
    all_metrics['model_info'] = best_model.get_sparsity_info() if best_model else {}
    
    save_json(all_metrics, 'results/metrics.json')
    print("Pipeline completed successfully!")

if __name__ == '__main__':
    run_pipeline()
