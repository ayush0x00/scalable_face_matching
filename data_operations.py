"""
Data Operations for Face Embedding Pipeline

This module handles data curation, augmentation, quality control, and training
data preparation for the face embedding system at massive scale.
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Iterator
from dataclasses import dataclass
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import json
import os
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

logger = logging.getLogger(__name__)


@dataclass
class DataSample:
    """Container for a single data sample"""
    image: np.ndarray
    user_id: str
    quality_score: float
    demographics: Dict
    metadata: Dict
    is_synthetic: bool = False


@dataclass
class DatasetStats:
    """Statistics about a dataset"""
    total_samples: int
    unique_identities: int
    quality_distribution: Dict[str, int]
    demographic_distribution: Dict[str, Dict]
    synthetic_ratio: float


class FaceQualityAssessor:
    """
    Comprehensive face quality assessment system
    
    Evaluates multiple quality factors including blur, pose, lighting,
    and occlusion to ensure high-quality training data.
    """
    
    def __init__(self):
        self.blur_threshold = 100.0
        self.pose_threshold = 30.0  # degrees
        self.lighting_threshold = 0.3
        self.occlusion_threshold = 0.2
        
        # Initialize face detection (simplified)
        self.face_cascade = None
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        except:
            logger.warning("OpenCV face cascade not available, using simplified detection")
        
        logger.info("Face Quality Assessor initialized")
    
    def assess_quality(self, image: np.ndarray) -> Tuple[float, Dict]:
        """
        Comprehensive quality assessment of face image
        
        Args:
            image: Face image [height, width, 3]
            
        Returns:
            Tuple of (overall_quality_score, detailed_scores)
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            return 0.0, {'error': 'Invalid image format'}
        
        scores = {}
        
        # Convert to grayscale for some analyses
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 1. Blur assessment
        blur_score = self._assess_blur(gray)
        scores['blur'] = blur_score
        
        # 2. Pose assessment
        pose_score = self._assess_pose(image)
        scores['pose'] = pose_score
        
        # 3. Lighting assessment
        lighting_score = self._assess_lighting(gray)
        scores['lighting'] = lighting_score
        
        # 4. Occlusion assessment
        occlusion_score = self._assess_occlusion(image)
        scores['occlusion'] = occlusion_score
        
        # 5. Resolution assessment
        resolution_score = self._assess_resolution(image)
        scores['resolution'] = resolution_score
        
        # Compute overall quality score
        weights = {
            'blur': 0.25,
            'pose': 0.20,
            'lighting': 0.20,
            'occlusion': 0.20,
            'resolution': 0.15
        }
        
        overall_score = sum(weights[key] * scores[key] for key in weights.keys())
        
        return overall_score, scores
    
    def _assess_blur(self, gray_image: np.ndarray) -> float:
        """Assess image blur using Laplacian variance"""
        laplacian_var = cv2.Laplacian(gray_image, cv2.CV_64F).var()
        blur_score = min(1.0, laplacian_var / self.blur_threshold)
        return blur_score
    
    def _assess_pose(self, image: np.ndarray) -> float:
        """Assess face pose (simplified estimation)"""
        # Simplified pose assessment using face landmarks
        # In production, would use proper pose estimation models
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect face
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) == 0:
                return 0.0
            
            # Use face bounding box to estimate pose
            x, y, w, h = faces[0]
            face_center_x = x + w // 2
            image_center_x = image.shape[1] // 2
            
            # Simple horizontal pose estimation
            horizontal_offset = abs(face_center_x - image_center_x) / (image.shape[1] / 2)
            pose_score = max(0.0, 1.0 - horizontal_offset)
            
            return pose_score
        
        # Fallback: assume reasonable pose
        return 0.8
    
    def _assess_lighting(self, gray_image: np.ndarray) -> float:
        """Assess lighting quality"""
        # Compute histogram
        hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Check for good distribution (not too dark or too bright)
        dark_pixels = np.sum(hist[:50])  # Very dark pixels
        bright_pixels = np.sum(hist[200:])  # Very bright pixels
        
        # Good lighting has balanced distribution
        lighting_score = 1.0 - max(dark_pixels, bright_pixels)
        
        return max(0.0, lighting_score)
    
    def _assess_occlusion(self, image: np.ndarray) -> float:
        """Assess face occlusion (simplified)"""
        # Simplified occlusion detection using edge density
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Moderate edge density indicates good visibility
        optimal_density = 0.1
        occlusion_score = 1.0 - abs(edge_density - optimal_density) / optimal_density
        
        return max(0.0, occlusion_score)
    
    def _assess_resolution(self, image: np.ndarray) -> float:
        """Assess image resolution adequacy"""
        height, width = image.shape[:2]
        min_resolution = 112  # Minimum acceptable resolution
        
        min_dim = min(height, width)
        if min_dim < min_resolution:
            resolution_score = min_dim / min_resolution
        else:
            resolution_score = 1.0
        
        return resolution_score


class DemographicAnalyzer:
    """
    Demographic analysis for bias detection and dataset balancing
    
    Analyzes demographic attributes to ensure fair representation
    in training data.
    """
    
    def __init__(self):
        # Simplified demographic categories
        self.age_bins = [(0, 18), (18, 35), (35, 55), (55, 100)]
        self.gender_categories = ['male', 'female', 'other']
        self.ethnicity_categories = ['asian', 'black', 'hispanic', 'white', 'other']
        
        logger.info("Demographic Analyzer initialized")
    
    def analyze_demographics(self, image: np.ndarray) -> Dict:
        """
        Analyze demographic attributes of face image
        
        Args:
            image: Face image
            
        Returns:
            Dictionary of demographic attributes with confidence scores
        """
        # Simplified demographic analysis
        # In production, would use trained demographic classification models
        
        demographics = {
            'age_group': self._estimate_age_group(image),
            'gender': self._estimate_gender(image),
            'ethnicity': self._estimate_ethnicity(image)
        }
        
        return demographics
    
    def _estimate_age_group(self, image: np.ndarray) -> Dict:
        """Estimate age group (simplified)"""
        # Simplified age estimation using image statistics
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        texture_variance = np.var(cv2.Laplacian(gray, cv2.CV_64F))
        
        # Higher texture variance often correlates with older age
        if texture_variance > 1000:
            age_group = '55+'
            confidence = 0.6
        elif texture_variance > 500:
            age_group = '35-55'
            confidence = 0.7
        elif texture_variance > 200:
            age_group = '18-35'
            confidence = 0.8
        else:
            age_group = '0-18'
            confidence = 0.6
        
        return {'category': age_group, 'confidence': confidence}
    
    def _estimate_gender(self, image: np.ndarray) -> Dict:
        """Estimate gender (simplified)"""
        # Simplified gender estimation
        # In practice, would use proper gender classification models
        
        # Use random assignment for demonstration
        # Real implementation would analyze facial features
        gender = np.random.choice(self.gender_categories)
        confidence = 0.7
        
        return {'category': gender, 'confidence': confidence}
    
    def _estimate_ethnicity(self, image: np.ndarray) -> Dict:
        """Estimate ethnicity (simplified)"""
        # Simplified ethnicity estimation
        # In practice, would use proper ethnicity classification models
        
        # Use random assignment for demonstration
        ethnicity = np.random.choice(self.ethnicity_categories)
        confidence = 0.6
        
        return {'category': ethnicity, 'confidence': confidence}
    
    def compute_dataset_diversity(self, samples: List[DataSample]) -> Dict:
        """
        Compute diversity metrics for dataset
        
        Args:
            samples: List of data samples
            
        Returns:
            Diversity metrics
        """
        if not samples:
            return {}
        
        # Extract demographic information
        age_groups = [s.demographics.get('age_group', {}).get('category', 'unknown') 
                     for s in samples]
        genders = [s.demographics.get('gender', {}).get('category', 'unknown') 
                  for s in samples]
        ethnicities = [s.demographics.get('ethnicity', {}).get('category', 'unknown') 
                      for s in samples]
        
        # Compute distributions
        diversity_metrics = {
            'age_distribution': self._compute_distribution(age_groups),
            'gender_distribution': self._compute_distribution(genders),
            'ethnicity_distribution': self._compute_distribution(ethnicities),
            'total_samples': len(samples),
            'diversity_score': self._compute_diversity_score(age_groups, genders, ethnicities)
        }
        
        return diversity_metrics
    
    def _compute_distribution(self, categories: List[str]) -> Dict:
        """Compute category distribution"""
        from collections import Counter
        counts = Counter(categories)
        total = len(categories)
        
        distribution = {cat: count/total for cat, count in counts.items()}
        return distribution
    
    def _compute_diversity_score(self, age_groups: List[str], 
                                genders: List[str], ethnicities: List[str]) -> float:
        """Compute overall diversity score"""
        # Use entropy as diversity measure
        def entropy(categories):
            from collections import Counter
            counts = Counter(categories)
            total = len(categories)
            probs = [count/total for count in counts.values()]
            return -sum(p * np.log(p + 1e-8) for p in probs)
        
        age_entropy = entropy(age_groups)
        gender_entropy = entropy(genders)
        ethnicity_entropy = entropy(ethnicities)
        
        # Normalize and combine
        max_age_entropy = np.log(len(self.age_bins))
        max_gender_entropy = np.log(len(self.gender_categories))
        max_ethnicity_entropy = np.log(len(self.ethnicity_categories))
        
        diversity_score = (
            age_entropy / max_age_entropy +
            gender_entropy / max_gender_entropy +
            ethnicity_entropy / max_ethnicity_entropy
        ) / 3
        
        return diversity_score


class DataAugmentation:
    """
    Advanced data augmentation pipeline for face images
    
    Implements geometric, photometric, and adversarial augmentations
    to improve model robustness and generalization.
    """
    
    def __init__(self):
        # Define augmentation pipeline using Albumentations
        self.train_transform = A.Compose([
            # Geometric augmentations
            A.Rotate(limit=15, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=10, p=0.5
            ),
            
            # Photometric augmentations
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5
            ),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.3),
            
            # Noise and blur
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.MotionBlur(blur_limit=7, p=0.2),
            
            # Compression artifacts
            A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
            
            # Normalization
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        
        self.val_transform = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        
        logger.info("Data Augmentation pipeline initialized")
    
    def augment_image(self, image: np.ndarray, is_training: bool = True) -> torch.Tensor:
        """
        Apply augmentation to image
        
        Args:
            image: Input image [height, width, 3]
            is_training: Whether to apply training augmentations
            
        Returns:
            Augmented image tensor
        """
        if is_training:
            augmented = self.train_transform(image=image)
        else:
            augmented = self.val_transform(image=image)
        
        return augmented['image']
    
    def mixup_augmentation(self, images: torch.Tensor, labels: torch.Tensor, 
                          alpha: float = 0.4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp augmentation
        
        Args:
            images: Batch of images
            labels: Batch of labels
            alpha: MixUp parameter
            
        Returns:
            Mixed images, original labels, permuted labels, mixing coefficient
        """
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        mixed_images = lam * images + (1 - lam) * images[index, :]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam
    
    def cutmix_augmentation(self, images: torch.Tensor, labels: torch.Tensor, 
                           alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply CutMix augmentation
        
        Args:
            images: Batch of images
            labels: Batch of labels
            alpha: CutMix parameter
            
        Returns:
            Mixed images, original labels, permuted labels, mixing coefficient
        """
        lam = np.random.beta(alpha, alpha)
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        _, _, H, W = images.size()
        
        # Generate random bounding box
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Apply CutMix
        images[:, :, bby1:bby2, bbx1:bbx2] = images[index, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual cut area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        labels_a, labels_b = labels, labels[index]
        
        return images, labels_a, labels_b, lam


class SyntheticDataGenerator:
    """
    Synthetic face data generation using GANs
    
    Generates diverse synthetic faces to augment training data
    and address demographic imbalances.
    """
    
    def __init__(self):
        # In practice, would initialize StyleGAN3 or similar model
        self.generator = None
        self.is_initialized = False
        
        logger.info("Synthetic Data Generator initialized")
    
    def generate_balanced_dataset(self, target_distribution: Dict[str, int], 
                                 demographic_constraints: Dict = None) -> List[DataSample]:
        """
        Generate synthetic faces with balanced demographics
        
        Args:
            target_distribution: Desired number of samples per demographic
            demographic_constraints: Constraints on demographic attributes
            
        Returns:
            List of synthetic data samples
        """
        synthetic_samples = []
        
        for demographic_key, count in target_distribution.items():
            # Parse demographic key (e.g., "male_18-35_asian")
            attributes = self._parse_demographic_key(demographic_key)
            
            # Generate samples for this demographic
            for i in range(count):
                synthetic_image = self._generate_face_with_attributes(attributes)
                
                sample = DataSample(
                    image=synthetic_image,
                    user_id=f"synthetic_{demographic_key}_{i:06d}",
                    quality_score=0.9,  # Synthetic faces are high quality
                    demographics=attributes,
                    metadata={'generation_method': 'stylegan3'},
                    is_synthetic=True
                )
                
                synthetic_samples.append(sample)
        
        logger.info(f"Generated {len(synthetic_samples)} synthetic samples")
        return synthetic_samples
    
    def _parse_demographic_key(self, key: str) -> Dict:
        """Parse demographic key into attributes"""
        # Simplified parsing - in practice would be more sophisticated
        parts = key.split('_')
        
        attributes = {
            'gender': {'category': parts[0] if len(parts) > 0 else 'unknown', 'confidence': 1.0},
            'age_group': {'category': parts[1] if len(parts) > 1 else 'unknown', 'confidence': 1.0},
            'ethnicity': {'category': parts[2] if len(parts) > 2 else 'unknown', 'confidence': 1.0}
        }
        
        return attributes
    
    def _generate_face_with_attributes(self, attributes: Dict) -> np.ndarray:
        """Generate synthetic face with specified attributes"""
        # Simplified synthetic face generation
        # In practice, would use trained StyleGAN3 model with conditioning
        
        # Create base face pattern
        face = np.random.rand(112, 112, 3) * 0.6 + 0.2
        
        # Add face-like structure
        center_y, center_x = 56, 56
        for y in range(112):
            for x in range(112):
                dist = np.sqrt((y - center_y)**2 + (x - center_x)**2)
                if dist < 35:  # Face region
                    face[y, x] *= 1.3
                elif dist < 45:  # Hair/background transition
                    face[y, x] *= 0.9
        
        # Apply demographic-specific modifications (simplified)
        gender = attributes.get('gender', {}).get('category', 'unknown')
        if gender == 'male':
            # Slightly darker and more angular features
            face *= 0.95
            face[:, :56] *= 1.02  # Asymmetric modification
        
        # Ensure valid range
        face = np.clip(face, 0, 1)
        
        return (face * 255).astype(np.uint8)


class DataCurator:
    """
    Data curation and quality control system
    
    Orchestrates data collection, quality assessment, demographic analysis,
    and dataset balancing for large-scale training.
    """
    
    def __init__(self):
        self.quality_assessor = FaceQualityAssessor()
        self.demographic_analyzer = DemographicAnalyzer()
        self.synthetic_generator = SyntheticDataGenerator()
        self.augmentation = DataAugmentation()
        
        # Quality thresholds
        self.min_quality_score = 0.6
        self.min_confidence_score = 0.7
        
        logger.info("Data Curator initialized")
    
    def curate_dataset(self, raw_images: List[Tuple[np.ndarray, str]], 
                      target_size: int = 1000000,
                      balance_demographics: bool = True) -> List[DataSample]:
        """
        Curate high-quality, balanced dataset from raw images
        
        Args:
            raw_images: List of (image, user_id) tuples
            target_size: Target dataset size
            balance_demographics: Whether to balance demographic distribution
            
        Returns:
            Curated dataset
        """
        logger.info(f"Starting dataset curation with {len(raw_images)} raw images")
        
        # Step 1: Quality filtering and demographic analysis
        curated_samples = []
        
        with ThreadPoolExecutor(max_workers=8) as executor:
            # Submit quality assessment tasks
            future_to_data = {
                executor.submit(self._process_single_image, img, uid): (img, uid)
                for img, uid in raw_images
            }
            
            for future in as_completed(future_to_data):
                try:
                    sample = future.result()
                    if sample and sample.quality_score >= self.min_quality_score:
                        curated_samples.append(sample)
                except Exception as e:
                    logger.warning(f"Failed to process image: {e}")
        
        logger.info(f"Quality filtering: {len(curated_samples)} samples passed")
        
        # Step 2: Demographic balancing
        if balance_demographics and len(curated_samples) > 0:
            curated_samples = self._balance_demographics(curated_samples, target_size)
        
        # Step 3: Dataset statistics
        stats = self._compute_dataset_statistics(curated_samples)
        logger.info(f"Final dataset statistics: {stats}")
        
        return curated_samples[:target_size]
    
    def _process_single_image(self, image: np.ndarray, user_id: str) -> Optional[DataSample]:
        """Process single image with quality assessment and demographic analysis"""
        try:
            # Quality assessment
            quality_score, quality_details = self.quality_assessor.assess_quality(image)
            
            # Demographic analysis
            demographics = self.demographic_analyzer.analyze_demographics(image)
            
            # Create sample
            sample = DataSample(
                image=image,
                user_id=user_id,
                quality_score=quality_score,
                demographics=demographics,
                metadata={
                    'quality_details': quality_details,
                    'processing_timestamp': np.datetime64('now')
                },
                is_synthetic=False
            )
            
            return sample
            
        except Exception as e:
            logger.warning(f"Failed to process image for user {user_id}: {e}")
            return None
    
    def _balance_demographics(self, samples: List[DataSample], target_size: int) -> List[DataSample]:
        """Balance demographic distribution in dataset"""
        # Analyze current distribution
        diversity_metrics = self.demographic_analyzer.compute_dataset_diversity(samples)
        
        # Determine target distribution (equal representation)
        target_per_demographic = target_size // (
            len(self.demographic_analyzer.age_bins) *
            len(self.demographic_analyzer.gender_categories) *
            len(self.demographic_analyzer.ethnicity_categories)
        )
        
        # Group samples by demographics
        demographic_groups = {}
        for sample in samples:
            key = self._get_demographic_key(sample.demographics)
            if key not in demographic_groups:
                demographic_groups[key] = []
            demographic_groups[key].append(sample)
        
        # Balance groups
        balanced_samples = []
        synthetic_needed = {}
        
        for key, group_samples in demographic_groups.items():
            if len(group_samples) >= target_per_demographic:
                # Randomly sample if we have too many
                selected = np.random.choice(
                    group_samples, target_per_demographic, replace=False
                )
                balanced_samples.extend(selected)
            else:
                # Use all samples and note deficit
                balanced_samples.extend(group_samples)
                deficit = target_per_demographic - len(group_samples)
                if deficit > 0:
                    synthetic_needed[key] = deficit
        
        # Generate synthetic samples for underrepresented groups
        if synthetic_needed:
            synthetic_samples = self.synthetic_generator.generate_balanced_dataset(
                synthetic_needed
            )
            balanced_samples.extend(synthetic_samples)
        
        logger.info(f"Demographic balancing: {len(balanced_samples)} total samples, "
                   f"{sum(synthetic_needed.values())} synthetic")
        
        return balanced_samples
    
    def _get_demographic_key(self, demographics: Dict) -> str:
        """Convert demographics dict to string key"""
        gender = demographics.get('gender', {}).get('category', 'unknown')
        age_group = demographics.get('age_group', {}).get('category', 'unknown')
        ethnicity = demographics.get('ethnicity', {}).get('category', 'unknown')
        
        return f"{gender}_{age_group}_{ethnicity}"
    
    def _compute_dataset_statistics(self, samples: List[DataSample]) -> DatasetStats:
        """Compute comprehensive dataset statistics"""
        if not samples:
            return DatasetStats(0, 0, {}, {}, 0.0)
        
        # Basic counts
        total_samples = len(samples)
        unique_identities = len(set(s.user_id for s in samples))
        synthetic_count = sum(1 for s in samples if s.is_synthetic)
        synthetic_ratio = synthetic_count / total_samples
        
        # Quality distribution
        quality_bins = {'low': 0, 'medium': 0, 'high': 0}
        for sample in samples:
            if sample.quality_score < 0.6:
                quality_bins['low'] += 1
            elif sample.quality_score < 0.8:
                quality_bins['medium'] += 1
            else:
                quality_bins['high'] += 1
        
        # Demographic distribution
        demographic_dist = self.demographic_analyzer.compute_dataset_diversity(samples)
        
        stats = DatasetStats(
            total_samples=total_samples,
            unique_identities=unique_identities,
            quality_distribution=quality_bins,
            demographic_distribution=demographic_dist,
            synthetic_ratio=synthetic_ratio
        )
        
        return stats


# Example usage and testing
if __name__ == "__main__":
    # Initialize data curator
    curator = DataCurator()
    
    # Generate synthetic raw data for testing
    def generate_test_data(num_samples: int = 1000) -> List[Tuple[np.ndarray, str]]:
        """Generate test data"""
        test_data = []
        
        for i in range(num_samples):
            # Create synthetic face image
            face = np.random.rand(112, 112, 3) * 0.7 + 0.15
            
            # Add face-like structure
            center_y, center_x = 56, 56
            for y in range(112):
                for x in range(112):
                    dist = np.sqrt((y - center_y)**2 + (x - center_x)**2)
                    if dist < 40:
                        face[y, x] *= 1.2
            
            face = np.clip(face, 0, 1)
            face_uint8 = (face * 255).astype(np.uint8)
            
            user_id = f"test_user_{i:06d}"
            test_data.append((face_uint8, user_id))
        
        return test_data
    
    # Test data curation pipeline
    print("Generating test data...")
    test_raw_data = generate_test_data(100)  # Small test set
    
    print("Starting data curation...")
    curated_dataset = curator.curate_dataset(
        test_raw_data,
        target_size=80,
        balance_demographics=True
    )
    
    print(f"\nCuration Results:")
    print(f"  Input samples: {len(test_raw_data)}")
    print(f"  Output samples: {len(curated_dataset)}")
    print(f"  Average quality score: {np.mean([s.quality_score for s in curated_dataset]):.3f}")
    print(f"  Synthetic samples: {sum(1 for s in curated_dataset if s.is_synthetic)}")
    
    # Test augmentation
    print("\nTesting data augmentation...")
    augmentation = DataAugmentation()
    
    if curated_dataset:
        sample_image = curated_dataset[0].image
        augmented_tensor = augmentation.augment_image(sample_image, is_training=True)
        print(f"  Original image shape: {sample_image.shape}")
        print(f"  Augmented tensor shape: {augmented_tensor.shape}")
        print(f"  Tensor range: [{augmented_tensor.min():.3f}, {augmented_tensor.max():.3f}]")
