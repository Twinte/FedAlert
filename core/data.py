"""
FedAlert Data Loading
Dataset loading and federated partitioning
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class FederatedDataLoader:
    """
    Load and partition datasets for federated learning experiments
    
    Supports:
    - CIFAR10, CIFAR100
    - FMNIST (Fashion-MNIST)
    - MNIST
    
    Partitioning strategies:
    - IID: Random uniform split
    - Dirichlet: Non-IID with controllable heterogeneity
    - Shard: Each client gets k random classes
    """
    
    def __init__(self,
                 dataset_name: str = 'CIFAR10',
                 num_clients: int = 50,
                 partition_type: str = 'dirichlet',
                 dirichlet_alpha: float = 0.5,
                 num_shards_per_client: int = 2,
                 batch_size: int = 32,
                 data_dir: str = './data',
                 seed: int = 42):
        """
        Args:
            dataset_name: Name of dataset (CIFAR10, FMNIST, MNIST)
            num_clients: Number of FL clients
            partition_type: 'iid', 'dirichlet', 'shard'
            dirichlet_alpha: Concentration parameter (lower = more heterogeneous)
            num_shards_per_client: For shard partitioning
            batch_size: Batch size for data loaders
            data_dir: Directory to store/load data
            seed: Random seed for reproducibility
        """
        self.dataset_name = dataset_name.upper()
        self.num_clients = num_clients
        self.partition_type = partition_type
        self.dirichlet_alpha = dirichlet_alpha
        self.num_shards_per_client = num_shards_per_client
        self.batch_size = batch_size
        self.data_dir = Path(data_dir)
        self.seed = seed
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Load data
        self.train_data, self.test_data = self._load_dataset()
        self.num_classes = self._get_num_classes()
        
        # Create partitions
        self.client_data: Dict[int, DataLoader] = {}
        self.client_indices: Dict[int, List[int]] = {}
        self._partition_data()
        
        # Create test loader
        self.test_loader = DataLoader(
            self.test_data, batch_size=batch_size, shuffle=False
        )
    
    def _load_dataset(self) -> Tuple[datasets.VisionDataset, datasets.VisionDataset]:
        """Load the specified dataset"""
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        if self.dataset_name == 'CIFAR10':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), 
                                   (0.2470, 0.2435, 0.2616))
            ])
            train = datasets.CIFAR10(
                root=self.data_dir, train=True, download=True, transform=transform
            )
            test = datasets.CIFAR10(
                root=self.data_dir, train=False, download=True, transform=transform
            )
            self.input_channels = 3
            self.input_size = 32
            
        elif self.dataset_name == 'CIFAR100':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408),
                                   (0.2675, 0.2565, 0.2761))
            ])
            train = datasets.CIFAR100(
                root=self.data_dir, train=True, download=True, transform=transform
            )
            test = datasets.CIFAR100(
                root=self.data_dir, train=False, download=True, transform=transform
            )
            self.input_channels = 3
            self.input_size = 32
            
        elif self.dataset_name in ['FMNIST', 'FASHION-MNIST', 'FASHIONMNIST']:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,))
            ])
            train = datasets.FashionMNIST(
                root=self.data_dir, train=True, download=True, transform=transform
            )
            test = datasets.FashionMNIST(
                root=self.data_dir, train=False, download=True, transform=transform
            )
            self.input_channels = 1
            self.input_size = 28
            
        elif self.dataset_name == 'MNIST':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            train = datasets.MNIST(
                root=self.data_dir, train=True, download=True, transform=transform
            )
            test = datasets.MNIST(
                root=self.data_dir, train=False, download=True, transform=transform
            )
            self.input_channels = 1
            self.input_size = 28
            
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
        
        return train, test
    
    def _get_num_classes(self) -> int:
        """Get number of classes for the dataset"""
        if self.dataset_name in ['CIFAR10', 'FMNIST', 'FASHION-MNIST', 'FASHIONMNIST', 'MNIST']:
            return 10
        elif self.dataset_name == 'CIFAR100':
            return 100
        return 10
    
    def _partition_data(self):
        """Partition data among clients"""
        
        # Get all labels
        if hasattr(self.train_data, 'targets'):
            labels = np.array(self.train_data.targets)
        else:
            labels = np.array([y for _, y in self.train_data])
        
        n_samples = len(labels)
        indices = np.arange(n_samples)
        
        if self.partition_type == 'iid':
            self._partition_iid(indices)
            
        elif self.partition_type == 'dirichlet':
            self._partition_dirichlet(indices, labels)
            
        elif self.partition_type == 'shard':
            self._partition_shard(indices, labels)
            
        else:
            raise ValueError(f"Unknown partition type: {self.partition_type}")
        
        # Create data loaders
        for client_id, client_indices in self.client_indices.items():
            subset = Subset(self.train_data, client_indices)
            self.client_data[client_id] = DataLoader(
                subset, batch_size=self.batch_size, shuffle=True
            )
    
    def _partition_iid(self, indices: np.ndarray):
        """IID partitioning: random uniform split"""
        np.random.shuffle(indices)
        splits = np.array_split(indices, self.num_clients)
        
        for client_id, split in enumerate(splits):
            self.client_indices[client_id] = split.tolist()
    
    def _partition_dirichlet(self, indices: np.ndarray, labels: np.ndarray):
        """
        Dirichlet partitioning for non-IID data
        
        Lower alpha = more heterogeneous (each client gets fewer classes)
        Higher alpha = more homogeneous (approaches IID)
        """
        n_classes = self.num_classes
        
        # Initialize empty client indices
        for client_id in range(self.num_clients):
            self.client_indices[client_id] = []
        
        # For each class, distribute samples according to Dirichlet
        for c in range(n_classes):
            class_indices = indices[labels == c]
            np.random.shuffle(class_indices)
            
            # Sample proportions from Dirichlet
            proportions = np.random.dirichlet([self.dirichlet_alpha] * self.num_clients)
            
            # Convert proportions to actual counts
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
            
            # Split and assign
            splits = np.split(class_indices, proportions)
            for client_id, split in enumerate(splits):
                self.client_indices[client_id].extend(split.tolist())
        
        # Shuffle each client's data
        for client_id in self.client_indices:
            np.random.shuffle(self.client_indices[client_id])
    
    def _partition_shard(self, indices: np.ndarray, labels: np.ndarray):
        """
        Shard partitioning: each client gets k random classes
        """
        n_classes = self.num_classes
        
        # Sort indices by label
        sorted_indices = indices[np.argsort(labels)]
        
        # Create shards (each shard = samples from one class)
        shards = np.array_split(sorted_indices, n_classes * 2)  # 2 shards per class
        np.random.shuffle(shards)
        
        # Assign shards to clients
        for client_id in range(self.num_clients):
            start = client_id * self.num_shards_per_client
            end = start + self.num_shards_per_client
            client_shards = shards[start % len(shards):end % len(shards) + 1]
            
            self.client_indices[client_id] = np.concatenate(client_shards).tolist()
    
    def get_client_loader(self, client_id: int) -> DataLoader:
        """Get data loader for a specific client"""
        return self.client_data[client_id]
    
    def get_test_loader(self) -> DataLoader:
        """Get test data loader"""
        return self.test_loader
    
    def get_client_stats(self) -> Dict[int, Dict]:
        """Get statistics about each client's data"""
        stats = {}
        
        for client_id, loader in self.client_data.items():
            labels = []
            for _, y in loader:
                labels.extend(y.numpy())
            labels = np.array(labels)
            
            # Class distribution
            class_counts = np.bincount(labels, minlength=self.num_classes)
            
            stats[client_id] = {
                'n_samples': len(labels),
                'n_classes': len(np.unique(labels)),
                'class_distribution': class_counts.tolist(),
                'dominant_class': int(np.argmax(class_counts)),
                'class_entropy': self._compute_entropy(class_counts / class_counts.sum())
            }
        
        return stats
    
    def _compute_entropy(self, probs: np.ndarray) -> float:
        """Compute entropy of a probability distribution"""
        probs = probs[probs > 0]  # Avoid log(0)
        return -np.sum(probs * np.log(probs))
    
    def reset_client_loader(self, client_id: int, X: torch.Tensor, Y: torch.Tensor):
        """Replace a client's data with new data (for drift injection)"""
        dataset = TensorDataset(X, Y)
        self.client_data[client_id] = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )
    
    def extract_client_data(self, client_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract all data from a client's loader as tensors"""
        X_list, Y_list = [], []
        for x, y in self.client_data[client_id]:
            X_list.append(x)
            Y_list.append(y)
        
        return torch.cat(X_list), torch.cat(Y_list)
    
    def get_summary(self) -> Dict:
        """Get summary of the federated dataset"""
        stats = self.get_client_stats()
        
        samples_per_client = [s['n_samples'] for s in stats.values()]
        classes_per_client = [s['n_classes'] for s in stats.values()]
        
        return {
            'dataset': self.dataset_name,
            'num_clients': self.num_clients,
            'partition_type': self.partition_type,
            'total_train_samples': sum(samples_per_client),
            'total_test_samples': len(self.test_data),
            'num_classes': self.num_classes,
            'avg_samples_per_client': np.mean(samples_per_client),
            'std_samples_per_client': np.std(samples_per_client),
            'avg_classes_per_client': np.mean(classes_per_client),
            'min_classes_per_client': np.min(classes_per_client),
            'max_classes_per_client': np.max(classes_per_client),
        }


def create_data_loader(config: 'ExperimentConfig') -> FederatedDataLoader:
    """Create data loader from experiment config"""
    return FederatedDataLoader(
        dataset_name=config.dataset,
        num_clients=config.num_clients,
        partition_type=config.partition_type,
        dirichlet_alpha=config.dirichlet_alpha,
        batch_size=config.batch_size,
        seed=config.seeds[0] if config.seeds else 42
    )
