"""
Training Pipeline for Face Embedding System

This module implements the complete training pipeline including distributed training,
evaluation, model management, and continuous learning capabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import logging
import time
import json
import os
from pathlib import Path
import wandb
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from tqdm import tqdm

from face_embedding_pipeline import FaceEmbeddingModel, ArcFaceHead
# Data operations removed
from security_components import AdversarialDefense, PrivacyProtection

# Simple DataSample class (replacing data_operations)
@dataclass
class DataSample:
    """Container for a single data sample"""
    image: np.ndarray
    user_id: str
    quality_score: float
    demographics: Dict
    metadata: Dict
    is_synthetic: bool = False

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration parameters"""
    # Model parameters
    embedding_dim: int = 512
    num_classes: int = 1000000  # Up to 1M identities
    backbone: str = 'efficientnet_b4'
    
    # Training parameters
    batch_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 200
    warmup_epochs: int = 10
    
    # Optimization
    optimizer: str = 'AdamW'
    scheduler: str = 'CosineAnnealingLR'
    gradient_clipping: float = 1.0
    mixed_precision: bool = True
    
    # Distributed training
    world_size: int = 8
    local_rank: int = 0
    
    # Data
    num_workers: int = 8
    pin_memory: bool = True
    
    # Augmentation
    use_mixup: bool = True
    use_cutmix: bool = True
    mixup_alpha: float = 0.4
    cutmix_alpha: float = 1.0
    
    # Regularization
    label_smoothing: float = 0.1
    dropout_rate: float = 0.3
    
    # Evaluation
    eval_frequency: int = 5  # epochs
    save_frequency: int = 10  # epochs
    
    # Paths
    data_path: str = '/Users/ayush/Desktop/mercle/data/face_embeddings'
    checkpoint_path: str = '/Users/ayush/Desktop/mercle/checkpoints'
    log_path: str = '/Users/ayush/Desktop/mercle/logs'
    
    # Resume training
    resume_from_checkpoint: Optional[str] = None


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    tar_at_far_1e6: float = 0.0  # True Accept Rate at FAR=1e-6
    tar_at_far_1e5: float = 0.0
    tar_at_far_1e4: float = 0.0
    equal_error_rate: float = 1.0
    rank1_accuracy: float = 0.0
    auc_score: float = 0.0
    d_prime: float = 0.0
    
    # Fairness metrics
    demographic_parity: Dict[str, float] = None
    equalized_odds: Dict[str, float] = None
    
    # Robustness metrics
    adversarial_accuracy: float = 0.0
    attack_success_rate: float = 0.0


class FaceEmbeddingDataset(Dataset):
    """
    PyTorch Dataset for face embedding training
    
    Handles loading, preprocessing, and augmentation of face images
    """
    
    def __init__(self, samples: List[DataSample], is_training: bool = True):
        self.samples = samples
        self.is_training = is_training
        
        # Create user_id to class_id mapping
        unique_users = sorted(list(set(s.user_id for s in samples)))
        self.user_to_class = {user: idx for idx, user in enumerate(unique_users)}
        self.num_classes = len(unique_users)
        
        logger.info(f"Dataset initialized: {len(samples)} samples, "
                   f"{self.num_classes} classes, training={is_training}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        sample = self.samples[idx]
        
        # Simple preprocessing (no augmentation)
        image = sample.image.astype(np.float32) / 255.0  # Normalize to [0,1]
        image_tensor = torch.from_numpy(image).permute(2, 0, 1)  # HWC to CHW
        
        # Get class label
        class_id = self.user_to_class[sample.user_id]
        
        # Metadata
        metadata = {
            'user_id': sample.user_id,
            'quality_score': sample.quality_score,
            'is_synthetic': sample.is_synthetic
        }
        
        return image_tensor, class_id, metadata


class ModelEvaluator:
    """
    Comprehensive model evaluation system
    
    Implements various evaluation protocols for face recognition systems
    """
    
    def __init__(self):
        self.verification_pairs = []
        self.identification_gallery = []
        self.identification_probes = []
        
    def evaluate_model(self, model: nn.Module, test_loader: DataLoader, 
                      device: torch.device) -> EvaluationMetrics:
        """
        Comprehensive model evaluation
        
        Args:
            model: Trained model
            test_loader: Test data loader
            device: Computation device
            
        Returns:
            Evaluation metrics
        """
        model.eval()
        
        # Extract embeddings and labels
        embeddings, labels, metadata = self._extract_embeddings(model, test_loader, device)
        
        # Compute verification metrics
        verification_metrics = self._compute_verification_metrics(embeddings, labels)
        
        # Compute identification metrics
        identification_metrics = self._compute_identification_metrics(embeddings, labels)
        
        # Compute fairness metrics
        fairness_metrics = self._compute_fairness_metrics(embeddings, labels, metadata)
        
        # Combine all metrics
        metrics = EvaluationMetrics(
            **verification_metrics,
            **identification_metrics,
            demographic_parity=fairness_metrics.get('demographic_parity', {}),
            equalized_odds=fairness_metrics.get('equalized_odds', {})
        )
        
        logger.info(f"Evaluation completed: TAR@FAR=1e-6: {metrics.tar_at_far_1e6:.4f}, "
                   f"EER: {metrics.equal_error_rate:.4f}")
        
        return metrics
    
    def _extract_embeddings(self, model: nn.Module, data_loader: DataLoader, 
                           device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """Extract embeddings from model"""
        all_embeddings = []
        all_labels = []
        all_metadata = []
        
        with torch.no_grad():
            for images, labels, metadata in tqdm(data_loader, desc="Extracting embeddings"):
                images = images.to(device)
                
                # Generate embeddings
                embeddings = model(images)
                
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.append(labels.numpy())
                all_metadata.extend(metadata)
        
        embeddings = np.vstack(all_embeddings)
        labels = np.concatenate(all_labels)
        
        return embeddings, labels, all_metadata
    
    def _compute_verification_metrics(self, embeddings: np.ndarray, 
                                    labels: np.ndarray) -> Dict[str, float]:
        """Compute verification metrics (1:1 matching)"""
        # Generate genuine and impostor pairs
        genuine_scores = []
        impostor_scores = []
        
        # Sample pairs for efficiency (in practice, use all pairs)
        num_samples = min(10000, len(embeddings))
        indices = np.random.choice(len(embeddings), num_samples, replace=False)
        
        for i in range(num_samples):
            for j in range(i + 1, num_samples):
                idx1, idx2 = indices[i], indices[j]
                
                # Compute cosine similarity
                sim_score = np.dot(embeddings[idx1], embeddings[idx2])
                
                if labels[idx1] == labels[idx2]:
                    genuine_scores.append(sim_score)
                else:
                    impostor_scores.append(sim_score)
        
        # Convert to numpy arrays
        genuine_scores = np.array(genuine_scores)
        impostor_scores = np.array(impostor_scores)
        
        # Compute ROC curve
        y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
        y_scores = np.concatenate([genuine_scores, impostor_scores])
        
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        auc_score = auc(fpr, tpr)
        
        # Compute TAR at specific FARs
        tar_at_far_1e6 = self._compute_tar_at_far(fpr, tpr, 1e-6)
        tar_at_far_1e5 = self._compute_tar_at_far(fpr, tpr, 1e-5)
        tar_at_far_1e4 = self._compute_tar_at_far(fpr, tpr, 1e-4)
        
        # Compute Equal Error Rate
        eer = self._compute_eer(fpr, tpr)
        
        # Compute d-prime
        d_prime = self._compute_d_prime(genuine_scores, impostor_scores)
        
        return {
            'tar_at_far_1e6': tar_at_far_1e6,
            'tar_at_far_1e5': tar_at_far_1e5,
            'tar_at_far_1e4': tar_at_far_1e4,
            'equal_error_rate': eer,
            'auc_score': auc_score,
            'd_prime': d_prime
        }
    
    def _compute_identification_metrics(self, embeddings: np.ndarray, 
                                      labels: np.ndarray) -> Dict[str, float]:
        """Compute identification metrics (1:N matching)"""
        # Simple rank-1 accuracy computation
        correct_predictions = 0
        total_predictions = 0
        
        # Use a subset for efficiency
        num_queries = min(1000, len(embeddings))
        query_indices = np.random.choice(len(embeddings), num_queries, replace=False)
        
        for query_idx in query_indices:
            query_embedding = embeddings[query_idx]
            query_label = labels[query_idx]
            
            # Compute similarities with all other embeddings
            similarities = np.dot(embeddings, query_embedding)
            
            # Find most similar (excluding self)
            similarities[query_idx] = -np.inf
            most_similar_idx = np.argmax(similarities)
            
            if labels[most_similar_idx] == query_label:
                correct_predictions += 1
            total_predictions += 1
        
        rank1_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        
        return {'rank1_accuracy': rank1_accuracy}
    
    def _compute_fairness_metrics(self, embeddings: np.ndarray, labels: np.ndarray, 
                                 metadata: List[Dict]) -> Dict[str, Dict]:
        """Compute fairness metrics across demographic groups"""
        # Group by demographics
        demographic_groups = {}
        
        for i, meta in enumerate(metadata):
            # Simplified demographic grouping
            demographic_key = 'default'  # In practice, extract from metadata
            
            if demographic_key not in demographic_groups:
                demographic_groups[demographic_key] = []
            demographic_groups[demographic_key].append(i)
        
        # Compute metrics per group (simplified)
        fairness_metrics = {
            'demographic_parity': {},
            'equalized_odds': {}
        }
        
        for group, indices in demographic_groups.items():
            if len(indices) > 10:  # Minimum group size
                group_embeddings = embeddings[indices]
                group_labels = labels[indices]
                
                # Simplified fairness computation
                fairness_metrics['demographic_parity'][group] = 1.0
                fairness_metrics['equalized_odds'][group] = 1.0
        
        return fairness_metrics
    
    def _compute_tar_at_far(self, fpr: np.ndarray, tpr: np.ndarray, target_far: float) -> float:
        """Compute True Accept Rate at specific False Accept Rate"""
        # Find the index where FPR is closest to target_far
        idx = np.argmin(np.abs(fpr - target_far))
        return tpr[idx]
    
    def _compute_eer(self, fpr: np.ndarray, tpr: np.ndarray) -> float:
        """Compute Equal Error Rate"""
        fnr = 1 - tpr
        idx = np.argmin(np.abs(fpr - fnr))
        return (fpr[idx] + fnr[idx]) / 2
    
    def _compute_d_prime(self, genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> float:
        """Compute d-prime discriminability measure"""
        mean_genuine = np.mean(genuine_scores)
        mean_impostor = np.mean(impostor_scores)
        std_genuine = np.std(genuine_scores)
        std_impostor = np.std(impostor_scores)
        
        pooled_std = np.sqrt((std_genuine**2 + std_impostor**2) / 2)
        d_prime = (mean_genuine - mean_impostor) / (pooled_std + 1e-8)
        
        return d_prime


class TrainingPipeline:
    """
    Main training pipeline orchestrating the entire training process
    
    Handles distributed training, checkpointing, logging, and evaluation
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.evaluator = ModelEvaluator()
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.training_history = []
        
        # Initialize distributed training if specified
        if config.world_size > 1:
            self._init_distributed()
        
        logger.info(f"Training pipeline initialized on device: {self.device}")
    
    def _init_distributed(self):
        """Initialize distributed training"""
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(self.config.local_rank)
        self.device = torch.device(f'cuda:{self.config.local_rank}')
        
        logger.info(f"Distributed training initialized: rank {self.config.local_rank}")
    
    def train(self, train_samples: List[DataSample], val_samples: List[DataSample]) -> Dict:
        """
        Main training loop
        
        Args:
            train_samples: Training data samples
            val_samples: Validation data samples
            
        Returns:
            Training results and metrics
        """
        logger.info(f"Starting training with {len(train_samples)} train samples, "
                   f"{len(val_samples)} val samples")
        
        # Initialize model and training components
        self._setup_training(train_samples, val_samples)
        
        # Resume from checkpoint if specified
        if self.config.resume_from_checkpoint:
            if self.load_checkpoint(self.config.resume_from_checkpoint):
                logger.info(f"Resuming training from epoch {self.current_epoch}")
            else:
                logger.warning("Failed to load checkpoint, starting from scratch")
        
        # Initialize logging
        if self.config.local_rank == 0:
            wandb.init(project='face-embedding-training', config=self.config.__dict__)
        
        # Training loop
        for epoch in range(self.current_epoch, self.config.epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch()
            
            # Validation phase
            if epoch % self.config.eval_frequency == 0:
                val_metrics = self._validate_epoch()
                
                # Update best model
                current_metric = val_metrics.tar_at_far_1e6
                if current_metric > self.best_metric:
                    self.best_metric = current_metric
                    self._save_checkpoint(is_best=True)
                
                # Log metrics
                if self.config.local_rank == 0:
                    self._log_metrics(epoch, train_metrics, val_metrics)
            
            # Save regular checkpoint
            if epoch % self.config.save_frequency == 0:
                self._save_checkpoint(is_best=False)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
        
        # Final evaluation
        final_metrics = self._validate_epoch()
        
        # Cleanup
        if self.config.world_size > 1:
            dist.destroy_process_group()
        
        if self.config.local_rank == 0:
            wandb.finish()
        
        logger.info(f"Training completed. Best TAR@FAR=1e-6: {self.best_metric:.4f}")
        
        return {
            'best_metric': self.best_metric,
            'final_metrics': final_metrics,
            'training_history': self.training_history
        }
    
    def _setup_training(self, train_samples: List[DataSample], val_samples: List[DataSample]):
        """Setup model, data loaders, and training components"""
        # Create datasets (no augmentation)
        train_dataset = FaceEmbeddingDataset(train_samples, is_training=True)
        val_dataset = FaceEmbeddingDataset(val_samples, is_training=False)
        
        # Create data loaders
        if self.config.world_size > 1:
            train_sampler = DistributedSampler(train_dataset)
            val_sampler = DistributedSampler(val_dataset, shuffle=False)
        else:
            train_sampler = None
            val_sampler = None
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory
        )
        
        # Initialize model
        self.model = FaceEmbeddingModel(
            embedding_dim=self.config.embedding_dim,
            num_classes=train_dataset.num_classes
        )
        self.model.to(self.device)
        
        # Wrap with DDP if distributed
        if self.config.world_size > 1:
            self.model = DDP(self.model, device_ids=[self.config.local_rank])
        
        # Initialize optimizer
        if self.config.optimizer == 'AdamW':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay
            )
        
        # Initialize scheduler
        if self.config.scheduler == 'CosineAnnealingLR':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.epochs
            )
        
        # Initialize mixed precision scaler
        if self.config.mixed_precision:
            self.scaler = torch.amp.GradScaler('cuda')
        
        logger.info("Training setup completed")
    
    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """
        Load checkpoint and resume training state
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            True if checkpoint loaded successfully, False otherwise
        """
        try:
            if not os.path.exists(checkpoint_path):
                logger.warning(f"Checkpoint file not found: {checkpoint_path}")
                return False
            
            logger.info(f"Loading checkpoint from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Load model state
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                logger.info("Model state loaded successfully")
            
            # Load optimizer state
            if 'optimizer_state_dict' in checkpoint and self.optimizer is not None:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                logger.info("Optimizer state loaded successfully")
            
            # Load scheduler state
            if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                logger.info("Scheduler state loaded successfully")
            
            # Load scaler state
            if 'scaler_state_dict' in checkpoint and self.scaler is not None:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
                logger.info("Scaler state loaded successfully")
            
            # Load training state
            self.current_epoch = checkpoint.get('epoch', 0)
            self.best_metric = checkpoint.get('best_metric', 0.0)
            
            logger.info(f"Training state restored: epoch {self.current_epoch}, "
                      f"best metric {self.best_metric:.4f}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return False
    
    def _train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (images, labels, metadata) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # No augmentation (data_operations removed)
            mixed_batch = False
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.config.mixed_precision:
                with torch.amp.autocast('cuda'):
                    if mixed_batch:
                        loss = self._compute_mixed_loss(images, labels_a, labels_b, lam)
                    else:
                        outputs = self.model(images, labels)
                        loss = self._compute_loss(outputs, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.gradient_clipping > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clipping
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if mixed_batch:
                    loss = self._compute_mixed_loss(images, labels_a, labels_b, lam)
                else:
                    outputs = self.model(images, labels)
                    loss = self._compute_loss(outputs, labels)
                
                loss.backward()
                
                if self.config.gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clipping
                    )
                
                self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / num_batches:.4f}'
            })
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {'train_loss': avg_loss}
    
    def _validate_epoch(self) -> EvaluationMetrics:
        """Validate for one epoch"""
        self.model.eval()
        
        # Get base model for evaluation (unwrap DDP if necessary)
        eval_model = self.model.module if hasattr(self.model, 'module') else self.model
        
        # Run evaluation
        metrics = self.evaluator.evaluate_model(eval_model, self.val_loader, self.device)
        
        return metrics
    
    def _compute_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute training loss"""
        # Use cross-entropy with label smoothing
        loss_fn = nn.CrossEntropyLoss(label_smoothing=self.config.label_smoothing)
        return loss_fn(outputs, labels)
    
    def _compute_mixed_loss(self, images: torch.Tensor, labels_a: torch.Tensor, 
                           labels_b: torch.Tensor, lam: float) -> torch.Tensor:
        """Compute loss for mixed samples (MixUp/CutMix)"""
        outputs = self.model(images, labels_a)  # Use labels_a for forward pass
        
        loss_a = self._compute_loss(outputs, labels_a)
        loss_b = self._compute_loss(outputs, labels_b)
        
        return lam * loss_a + (1 - lam) * loss_b
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        if self.config.local_rank != 0:
            return  # Only save on main process
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config.__dict__
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save checkpoint
        checkpoint_path = Path(self.config.checkpoint_path)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        torch.save(checkpoint, checkpoint_path / f'checkpoint_epoch_{self.current_epoch}.pth')
        
        if is_best:
            torch.save(checkpoint, checkpoint_path / 'best_model.pth')
        
        logger.info(f"Checkpoint saved: epoch {self.current_epoch}, best={is_best}")
    
    def _log_metrics(self, epoch: int, train_metrics: Dict, val_metrics: EvaluationMetrics):
        """Log training metrics"""
        log_dict = {
            'epoch': epoch,
            'train_loss': train_metrics.get('train_loss', 0.0),
            'val_tar_far_1e6': val_metrics.tar_at_far_1e6,
            'val_tar_far_1e5': val_metrics.tar_at_far_1e5,
            'val_tar_far_1e4': val_metrics.tar_at_far_1e4,
            'val_eer': val_metrics.equal_error_rate,
            'val_rank1_acc': val_metrics.rank1_accuracy,
            'val_auc': val_metrics.auc_score,
            'val_d_prime': val_metrics.d_prime,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        wandb.log(log_dict)
        
        # Store in history
        self.training_history.append(log_dict)
        
        logger.info(f"Epoch {epoch}: Loss={train_metrics.get('train_loss', 0.0):.4f}, "
                   f"TAR@FAR=1e-6={val_metrics.tar_at_far_1e6:.4f}, "
                   f"EER={val_metrics.equal_error_rate:.4f}")


# Example usage and testing
if __name__ == "__main__":
    # Configuration
    config = TrainingConfig(
        batch_size=64,  # Small batch for testing
        epochs=5,       # Few epochs for testing
        num_classes=100,  # Small number of classes
        world_size=1,   # Single GPU
        eval_frequency=2,
        save_frequency=2,
        resume_from_checkpoint=None  # No checkpoint to resume from initially
    )
    
    # Generate synthetic training data
    def generate_training_data(num_samples: int = 1000) -> Tuple[List[DataSample], List[DataSample]]:
        """Generate synthetic training and validation data"""
        
        all_samples = []
        
        for i in range(num_samples):
            # Create synthetic face image
            face = np.random.rand(112, 112, 3) * 0.7 + 0.15
            face = np.clip(face, 0, 1)
            face_uint8 = (face * 255).astype(np.uint8)
            
            # Create sample
            sample = DataSample(
                image=face_uint8,
                user_id=f"user_{i % 100:03d}",  # 100 unique users
                quality_score=0.8 + np.random.rand() * 0.2,
                demographics={
                    'age_group': {'category': '18-35', 'confidence': 0.8},
                    'gender': {'category': 'male', 'confidence': 0.8}
                },
                metadata={'synthetic': True},
                is_synthetic=True
            )
            
            all_samples.append(sample)
        
        # Split into train/val
        split_idx = int(0.8 * len(all_samples))
        train_samples = all_samples[:split_idx]
        val_samples = all_samples[split_idx:]
        
        return train_samples, val_samples
    
    # Test training pipeline
    print("Generating synthetic training data...")
    train_data, val_data = generate_training_data(500)
    
    print(f"Training data: {len(train_data)} samples")
    print(f"Validation data: {len(val_data)} samples")
    
    # Initialize and run training
    print("Initializing training pipeline...")
    pipeline = TrainingPipeline(config)
    
    print("Starting training...")
    results = pipeline.train(train_data, val_data)
    
    print(f"\nTraining Results:")
    print(f"  Best metric: {results['best_metric']:.4f}")
    print(f"  Final TAR@FAR=1e-6: {results['final_metrics'].tar_at_far_1e6:.4f}")
    print(f"  Final EER: {results['final_metrics'].equal_error_rate:.4f}")
    print(f"  Training epochs: {len(results['training_history'])}")
