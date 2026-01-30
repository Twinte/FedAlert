"""
FedAlert Models
Neural network architectures for experiments
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import copy


class SimpleCNN(nn.Module):
    """
    Simple CNN for image classification
    Works with both 1-channel (MNIST/FMNIST) and 3-channel (CIFAR) inputs
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 input_size: int = 32,
                 num_classes: int = 10,
                 hidden_dim: int = 128):
        super().__init__()
        
        self.input_channels = input_channels
        self.input_size = input_size
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate size after conv layers
        # After 2 pooling layers: size // 4
        conv_output_size = (input_size // 4) ** 2 * 64
        
        # Fully connected layers
        self.fc1 = nn.Linear(conv_output_size, hidden_dim)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        # Conv block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Conv block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def get_features(self, x):
        """Get intermediate features (for analysis)"""
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        features = F.relu(self.fc1(x))
        return features


class SimpleCNNNoBN(nn.Module):
    """
    Simple CNN without BatchNorm (better for FL with heterogeneous data)
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 input_size: int = 32,
                 num_classes: int = 10,
                 hidden_dim: int = 128):
        super().__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        conv_output_size = (input_size // 4) ** 2 * 64
        
        self.fc1 = nn.Linear(conv_output_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class DeepCNN(nn.Module):
    """
    Deeper CNN for more complex tasks
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 input_size: int = 32,
                 num_classes: int = 10):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Calculate output size
        feat_size = input_size // 8
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * feat_size * feat_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class MLP(nn.Module):
    """
    Multi-layer perceptron (for simpler datasets)
    """
    
    def __init__(self,
                 input_dim: int = 784,
                 hidden_dims: list = [256, 128],
                 num_classes: int = 10):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.network(x)


def create_model(dataset: str, 
                 model_type: str = 'simple_cnn',
                 num_classes: int = 10) -> nn.Module:
    """
    Create model based on dataset and type
    
    Args:
        dataset: Dataset name (CIFAR10, FMNIST, MNIST, etc.)
        model_type: 'simple_cnn', 'simple_cnn_nobn', 'deep_cnn', 'mlp'
        num_classes: Number of output classes
    
    Returns:
        PyTorch model
    """
    dataset = dataset.upper()
    
    # Determine input dimensions
    if dataset in ['CIFAR10', 'CIFAR100']:
        input_channels = 3
        input_size = 32
    elif dataset in ['FMNIST', 'FASHION-MNIST', 'FASHIONMNIST', 'MNIST']:
        input_channels = 1
        input_size = 28
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Create model
    if model_type == 'simple_cnn':
        return SimpleCNN(input_channels, input_size, num_classes)
    elif model_type == 'simple_cnn_nobn':
        return SimpleCNNNoBN(input_channels, input_size, num_classes)
    elif model_type == 'deep_cnn':
        return DeepCNN(input_channels, input_size, num_classes)
    elif model_type == 'mlp':
        input_dim = input_channels * input_size * input_size
        return MLP(input_dim, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB"""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute total gradient norm across all parameters"""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def compute_weight_divergence(model1: nn.Module, model2: nn.Module) -> float:
    """Compute L2 distance between two models"""
    total_dist = 0.0
    with torch.no_grad():
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            total_dist += (p1 - p2).pow(2).sum().item()
    return total_dist ** 0.5


def clone_model(model: nn.Module) -> nn.Module:
    """Create a deep copy of a model"""
    return copy.deepcopy(model)


def average_models(models: list, weights: Optional[list] = None) -> dict:
    """
    Average model parameters (FedAvg aggregation)
    
    Args:
        models: List of models or state_dicts
        weights: Optional weights for weighted averaging
    
    Returns:
        Averaged state_dict
    """
    if not models:
        raise ValueError("No models to average")
    
    # Get state dicts
    if isinstance(models[0], nn.Module):
        state_dicts = [m.state_dict() for m in models]
    else:
        state_dicts = models
    
    # Default to equal weights
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        # Normalize weights
        total = sum(weights)
        weights = [w / total for w in weights]
    
    # Average
    avg_state = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts])
        weight_tensor = torch.tensor(weights, device=stacked.device).view(-1, *[1]*(stacked.dim()-1))
        avg_state[key] = (stacked * weight_tensor).sum(dim=0)
    
    return avg_state


def trimmed_mean_models(models: list, trim_ratio: float = 0.1) -> dict:
    """
    Trimmed mean aggregation (robust to outliers)
    
    Args:
        models: List of models or state_dicts
        trim_ratio: Fraction to trim from each end
    
    Returns:
        Trimmed mean state_dict
    """
    if not models:
        raise ValueError("No models to aggregate")
    
    if isinstance(models[0], nn.Module):
        state_dicts = [m.state_dict() for m in models]
    else:
        state_dicts = models
    
    n = len(state_dicts)
    trim_n = int(n * trim_ratio)
    
    avg_state = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts])
        
        if trim_n > 0 and n > 2 * trim_n:
            # Sort along client dimension and trim
            sorted_params, _ = torch.sort(stacked, dim=0)
            trimmed = sorted_params[trim_n:-trim_n]
            avg_state[key] = torch.mean(trimmed, dim=0)
        else:
            avg_state[key] = torch.mean(stacked, dim=0)
    
    return avg_state
