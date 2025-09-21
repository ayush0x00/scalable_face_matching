"""
Security Components for Face Embedding Pipeline

This module implements security measures including presentation attack detection,
adversarial robustness, privacy protection, and monitoring systems.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import hashlib
import hmac
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)


@dataclass
class SecurityAssessment:
    """Container for security assessment results"""
    is_live: bool
    is_adversarial: bool
    attack_probability: float
    confidence: float
    detected_attacks: List[str]
    metadata: Dict


class PresentationAttackDetector:
    """
    Multi-modal presentation attack detection system
    
    Detects various spoofing attempts including photos, videos, 3D masks,
    and deepfakes using multiple detection modalities.
    """
    
    def __init__(self):
        self.liveness_detector = LivenessNet()
        self.depth_estimator = DepthEstimator()
        self.texture_analyzer = TextureAnalyzer()
        self.temporal_analyzer = TemporalConsistencyAnalyzer()
        
        # Ensemble weights for different detection methods
        self.ensemble_weights = {
            'liveness': 0.3,
            'depth': 0.25,
            'texture': 0.25,
            'temporal': 0.2
        }
        
        logger.info("Presentation Attack Detector initialized")
    
    def detect_attack(self, face_sequence: List[np.ndarray], metadata: Dict = None) -> SecurityAssessment:
        """
        Detect presentation attacks using multi-modal analysis
        
        Args:
            face_sequence: List of face images (temporal sequence)
            metadata: Additional metadata (camera info, etc.)
            
        Returns:
            Security assessment with attack detection results
        """
        if not face_sequence:
            raise ValueError("Empty face sequence provided")
        
        current_frame = face_sequence[-1]
        detected_attacks = []
        scores = {}
        
        # Liveness detection
        liveness_score = self.liveness_detector.predict(current_frame)
        scores['liveness'] = liveness_score
        if liveness_score < 0.5:
            detected_attacks.append('static_image')
        
        # Depth analysis
        depth_score = self.depth_estimator.analyze_depth_consistency(current_frame)
        scores['depth'] = depth_score
        if depth_score < 0.4:
            detected_attacks.append('flat_surface')
        
        # Texture analysis
        texture_score = self.texture_analyzer.analyze_texture_quality(current_frame)
        scores['texture'] = texture_score
        if texture_score < 0.6:
            detected_attacks.append('printed_photo')
        
        # Temporal consistency (if multiple frames available)
        temporal_score = 1.0
        if len(face_sequence) > 1:
            temporal_score = self.temporal_analyzer.analyze_sequence(face_sequence)
            scores['temporal'] = temporal_score
            if temporal_score < 0.5:
                detected_attacks.append('video_replay')
        
        # Ensemble decision
        attack_probability = self._compute_ensemble_score(scores)
        is_live = attack_probability < 0.5
        confidence = abs(attack_probability - 0.5) * 2  # Distance from decision boundary
        
        assessment = SecurityAssessment(
            is_live=is_live,
            is_adversarial=False,  # Handled by separate detector
            attack_probability=attack_probability,
            confidence=confidence,
            detected_attacks=detected_attacks,
            metadata={
                'individual_scores': scores,
                'sequence_length': len(face_sequence)
            }
        )
        
        logger.info(f"PAD assessment: live={is_live}, prob={attack_probability:.3f}, "
                   f"attacks={detected_attacks}")
        
        return assessment
    
    def _compute_ensemble_score(self, scores: Dict[str, float]) -> float:
        """Compute weighted ensemble score"""
        weighted_sum = 0.0
        total_weight = 0.0
        
        for method, score in scores.items():
            if method in self.ensemble_weights:
                weight = self.ensemble_weights[method]
                weighted_sum += weight * (1.0 - score)  # Convert to attack probability
                total_weight += weight
        
        if total_weight == 0:
            return 0.5  # Neutral if no valid scores
        
        return weighted_sum / total_weight


class LivenessNet(nn.Module):
    """
    Neural network for liveness detection
    
    Detects whether a face image shows signs of life (eye blinks, micro-movements)
    """
    
    def __init__(self):
        super().__init__()
        
        # Lightweight CNN for liveness detection
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for liveness prediction"""
        features = self.features(x)
        features = features.view(features.size(0), -1)
        liveness_score = self.classifier(features)
        return liveness_score
    
    def predict(self, image: np.ndarray) -> float:
        """Predict liveness score for single image"""
        # Preprocess image
        if image.shape != (112, 112, 3):
            image = cv2.resize(image, (112, 112))
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            self.eval()
            score = self.forward(image_tensor)
            return float(score.item())


class DepthEstimator:
    """
    Depth-based spoof detection
    
    Analyzes depth cues to detect flat surfaces (photos, screens)
    """
    
    def __init__(self):
        # Simplified depth analysis using image gradients and texture
        pass
    
    def analyze_depth_consistency(self, image: np.ndarray) -> float:
        """
        Analyze depth consistency in face image
        
        Args:
            image: Face image
            
        Returns:
            Depth consistency score [0, 1]
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Compute gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Analyze gradient distribution
        grad_mean = np.mean(gradient_magnitude)
        grad_std = np.std(gradient_magnitude)
        
        # Real faces have more complex gradient patterns
        complexity_score = min(1.0, grad_std / (grad_mean + 1e-6))
        
        # Analyze local variance (real faces have more local variation)
        local_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        variance_score = min(1.0, local_variance / 1000.0)
        
        # Combine scores
        depth_score = 0.6 * complexity_score + 0.4 * variance_score
        
        return float(depth_score)


class TextureAnalyzer:
    """
    Texture-based spoof detection
    
    Analyzes texture patterns to detect printed photos and screen displays
    """
    
    def __init__(self):
        # Initialize texture analysis parameters
        self.lbp_radius = 1
        self.lbp_n_points = 8
    
    def analyze_texture_quality(self, image: np.ndarray) -> float:
        """
        Analyze texture quality to detect printing artifacts
        
        Args:
            image: Face image
            
        Returns:
            Texture quality score [0, 1]
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Compute Local Binary Pattern
        lbp = self._compute_lbp(gray)
        
        # Analyze LBP histogram
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=256, range=[0, 256])
        lbp_hist = lbp_hist.astype(float)
        lbp_hist /= (lbp_hist.sum() + 1e-6)
        
        # Compute entropy (higher entropy = more natural texture)
        entropy = -np.sum(lbp_hist * np.log(lbp_hist + 1e-6))
        entropy_score = min(1.0, entropy / 5.0)
        
        # Analyze frequency domain
        fft = np.fft.fft2(gray)
        fft_magnitude = np.abs(fft)
        high_freq_energy = np.mean(fft_magnitude[gray.shape[0]//4:, gray.shape[1]//4:])
        freq_score = min(1.0, high_freq_energy / 100.0)
        
        # Combine scores
        texture_score = 0.7 * entropy_score + 0.3 * freq_score
        
        return float(texture_score)
    
    def _compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Compute Local Binary Pattern"""
        height, width = image.shape
        lbp = np.zeros((height, width), dtype=np.uint8)
        
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                center = image[i, j]
                code = 0
                
                # 8-connected neighborhood
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp[i, j] = code
        
        return lbp


class TemporalConsistencyAnalyzer:
    """
    Temporal consistency analysis for video-based attacks
    
    Detects unnatural temporal patterns in face sequences
    """
    
    def __init__(self):
        self.min_sequence_length = 3
    
    def analyze_sequence(self, face_sequence: List[np.ndarray]) -> float:
        """
        Analyze temporal consistency in face sequence
        
        Args:
            face_sequence: List of face images in temporal order
            
        Returns:
            Temporal consistency score [0, 1]
        """
        if len(face_sequence) < self.min_sequence_length:
            return 0.5  # Neutral score for insufficient data
        
        # Compute optical flow between consecutive frames
        flow_scores = []
        for i in range(1, len(face_sequence)):
            prev_frame = cv2.cvtColor(face_sequence[i-1], cv2.COLOR_RGB2GRAY)
            curr_frame = cv2.cvtColor(face_sequence[i], cv2.COLOR_RGB2GRAY)
            
            # Compute optical flow
            flow = cv2.calcOpticalFlowPyrLK(
                prev_frame, curr_frame,
                None, None,
                winSize=(15, 15),
                maxLevel=2
            )[0]
            
            if flow is not None:
                flow_magnitude = np.sqrt(flow[:, 0]**2 + flow[:, 1]**2)
                avg_flow = np.mean(flow_magnitude)
                flow_scores.append(avg_flow)
        
        if not flow_scores:
            return 0.5
        
        # Analyze flow consistency
        flow_variance = np.var(flow_scores)
        flow_mean = np.mean(flow_scores)
        
        # Natural motion has moderate flow with some variation
        consistency_score = 1.0 - min(1.0, flow_variance / (flow_mean + 1e-6))
        
        # Check for periodic patterns (video loops)
        periodicity_score = self._detect_periodicity(flow_scores)
        
        # Combine scores
        temporal_score = 0.7 * consistency_score + 0.3 * (1.0 - periodicity_score)
        
        return float(temporal_score)
    
    def _detect_periodicity(self, signal: List[float]) -> float:
        """Detect periodic patterns in signal"""
        if len(signal) < 6:
            return 0.0
        
        # Simple autocorrelation-based periodicity detection
        signal_array = np.array(signal)
        autocorr = np.correlate(signal_array, signal_array, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Look for peaks in autocorrelation (excluding zero lag)
        if len(autocorr) > 3:
            max_autocorr = np.max(autocorr[1:len(autocorr)//2])
            periodicity = max_autocorr / (autocorr[0] + 1e-6)
            return min(1.0, periodicity)
        
        return 0.0


class AdversarialDefense:
    """
    Defense mechanisms against adversarial attacks
    
    Implements detection and mitigation strategies for adversarial examples
    """
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.anomaly_detector = IsolationForest(contamination=0.001)
        self.input_scaler = StandardScaler()
        self.is_trained = False
        
        logger.info("Adversarial Defense initialized")
    
    def train_detector(self, clean_embeddings: np.ndarray) -> None:
        """
        Train anomaly detector on clean embeddings
        
        Args:
            clean_embeddings: Clean face embeddings for training
        """
        # Normalize embeddings
        scaled_embeddings = self.input_scaler.fit_transform(clean_embeddings)
        
        # Train isolation forest
        self.anomaly_detector.fit(scaled_embeddings)
        self.is_trained = True
        
        logger.info(f"Adversarial detector trained on {len(clean_embeddings)} clean embeddings")
    
    def detect_adversarial(self, embedding: np.ndarray, confidence_threshold: float = 0.8) -> bool:
        """
        Detect if embedding is adversarial
        
        Args:
            embedding: Face embedding to check
            confidence_threshold: Threshold for adversarial detection
            
        Returns:
            True if embedding is likely adversarial
        """
        if not self.is_trained:
            logger.warning("Adversarial detector not trained, returning False")
            return False
        
        # Scale embedding
        scaled_embedding = self.input_scaler.transform(embedding.reshape(1, -1))
        
        # Compute anomaly score
        anomaly_score = self.anomaly_detector.decision_function(scaled_embedding)[0]
        anomaly_prediction = self.anomaly_detector.predict(scaled_embedding)[0]
        
        # Convert to probability
        is_adversarial = anomaly_prediction == -1
        
        return is_adversarial
    
    def input_transformation_defense(self, image: np.ndarray) -> np.ndarray:
        """
        Apply input transformations to mitigate adversarial perturbations
        
        Args:
            image: Input image
            
        Returns:
            Transformed image
        """
        # Apply random transformations to disrupt adversarial perturbations
        transformed = image.copy()
        
        # Random noise injection
        noise_scale = 0.01
        noise = np.random.normal(0, noise_scale, image.shape)
        transformed = np.clip(transformed + noise, 0, 1)
        
        # Random compression (JPEG-like)
        transformed = self._apply_compression(transformed)
        
        # Random smoothing
        kernel_size = np.random.choice([3, 5])
        transformed = cv2.GaussianBlur(transformed, (kernel_size, kernel_size), 0)
        
        return transformed
    
    def _apply_compression(self, image: np.ndarray, quality: int = 85) -> np.ndarray:
        """Apply JPEG-like compression"""
        # Convert to uint8
        image_uint8 = (image * 255).astype(np.uint8)
        
        # Simulate compression (simplified)
        # In practice, would use actual JPEG encoding/decoding
        compressed = cv2.medianBlur(image_uint8, 3)
        
        # Convert back to float
        return compressed.astype(np.float32) / 255.0


class PrivacyProtection:
    """
    Privacy protection mechanisms for face embeddings
    
    Implements differential privacy and secure computation techniques
    """
    
    def __init__(self, epsilon: float = 1.0):
        self.epsilon = epsilon  # Privacy budget
        self.noise_scale = self._compute_noise_scale()
        self.encryption_key = Fernet.generate_key()
        self.cipher_suite = Fernet(self.encryption_key)
        
        logger.info(f"Privacy protection initialized with ε={epsilon}")
    
    def add_differential_privacy(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Add differential privacy noise to embeddings
        
        Args:
            embeddings: Original embeddings
            
        Returns:
            Privacy-preserving embeddings
        """
        # Add calibrated Laplace noise
        noise = np.random.laplace(0, self.noise_scale, embeddings.shape)
        private_embeddings = embeddings + noise
        
        # Renormalize to maintain unit norm
        norms = np.linalg.norm(private_embeddings, axis=1, keepdims=True)
        private_embeddings = private_embeddings / (norms + 1e-8)
        
        logger.info(f"Added DP noise with scale {self.noise_scale}")
        return private_embeddings
    
    def encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        """
        Encrypt embedding for secure storage
        
        Args:
            embedding: Face embedding
            
        Returns:
            Encrypted embedding bytes
        """
        # Serialize embedding
        embedding_bytes = embedding.tobytes()
        
        # Encrypt
        encrypted_bytes = self.cipher_suite.encrypt(embedding_bytes)
        
        return encrypted_bytes
    
    def decrypt_embedding(self, encrypted_bytes: bytes, embedding_shape: Tuple[int, ...]) -> np.ndarray:
        """
        Decrypt embedding from secure storage
        
        Args:
            encrypted_bytes: Encrypted embedding
            embedding_shape: Original embedding shape
            
        Returns:
            Decrypted embedding
        """
        # Decrypt
        embedding_bytes = self.cipher_suite.decrypt(encrypted_bytes)
        
        # Deserialize
        embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
        embedding = embedding.reshape(embedding_shape)
        
        return embedding
    
    def _compute_noise_scale(self) -> float:
        """Compute noise scale for differential privacy"""
        # L2 sensitivity of face embeddings (assuming unit norm)
        sensitivity = 2.0
        
        # Noise scale for Laplace mechanism
        noise_scale = sensitivity / self.epsilon
        
        return noise_scale


class SecurityMonitor:
    """
    Continuous security monitoring system
    
    Monitors system behavior and detects potential security threats
    """
    
    def __init__(self):
        self.baseline_stats = {}
        self.alert_thresholds = {
            'anomaly_rate': 0.05,
            'embedding_drift': 0.1,
            'attack_rate': 0.01
        }
        self.monitoring_buffer = []
        self.buffer_size = 1000
        
        logger.info("Security Monitor initialized")
    
    def monitor_embeddings(self, embeddings: np.ndarray, user_ids: List[str]) -> Dict:
        """
        Monitor embedding quality and detect anomalies
        
        Args:
            embeddings: Batch of embeddings to monitor
            user_ids: Corresponding user IDs
            
        Returns:
            Monitoring report
        """
        report = {
            'timestamp': np.datetime64('now'),
            'batch_size': len(embeddings),
            'anomalies': [],
            'alerts': []
        }
        
        # Compute batch statistics
        stats = self._compute_embedding_stats(embeddings)
        
        # Check for statistical anomalies
        if self.baseline_stats:
            anomalies = self._detect_statistical_anomalies(stats)
            report['anomalies'] = anomalies
            
            if len(anomalies) > len(embeddings) * self.alert_thresholds['anomaly_rate']:
                report['alerts'].append('High anomaly rate detected')
        else:
            # Initialize baseline if not set
            self.baseline_stats = stats
        
        # Update monitoring buffer
        self.monitoring_buffer.extend(list(zip(embeddings, user_ids)))
        if len(self.monitoring_buffer) > self.buffer_size:
            self.monitoring_buffer = self.monitoring_buffer[-self.buffer_size:]
        
        # Log alerts
        if report['alerts']:
            logger.warning(f"Security alerts: {report['alerts']}")
        
        return report
    
    def _compute_embedding_stats(self, embeddings: np.ndarray) -> Dict:
        """Compute statistical properties of embeddings"""
        return {
            'mean_norm': np.mean(np.linalg.norm(embeddings, axis=1)),
            'std_norm': np.std(np.linalg.norm(embeddings, axis=1)),
            'mean_embedding': np.mean(embeddings, axis=0),
            'std_embedding': np.std(embeddings, axis=0),
            'pairwise_similarity': np.mean(np.dot(embeddings, embeddings.T))
        }
    
    def _detect_statistical_anomalies(self, current_stats: Dict) -> List[str]:
        """Detect statistical anomalies compared to baseline"""
        anomalies = []
        
        # Check norm distribution
        norm_drift = abs(current_stats['mean_norm'] - self.baseline_stats['mean_norm'])
        if norm_drift > self.alert_thresholds['embedding_drift']:
            anomalies.append(f'Embedding norm drift: {norm_drift:.3f}')
        
        # Check embedding distribution
        embedding_drift = np.mean(np.abs(
            current_stats['mean_embedding'] - self.baseline_stats['mean_embedding']
        ))
        if embedding_drift > self.alert_thresholds['embedding_drift']:
            anomalies.append(f'Embedding distribution drift: {embedding_drift:.3f}')
        
        return anomalies
    
    def generate_security_report(self) -> Dict:
        """Generate comprehensive security report"""
        if not self.monitoring_buffer:
            return {'status': 'No data available'}
        
        embeddings = np.array([item[0] for item in self.monitoring_buffer])
        user_ids = [item[1] for item in self.monitoring_buffer]
        
        report = {
            'monitoring_period': f'Last {len(embeddings)} embeddings',
            'total_users': len(set(user_ids)),
            'embedding_stats': self._compute_embedding_stats(embeddings),
            'security_status': 'Normal',
            'recommendations': []
        }
        
        # Add recommendations based on analysis
        if report['embedding_stats']['std_norm'] > 0.2:
            report['recommendations'].append('High embedding norm variance detected')
        
        return report


# Example usage
if __name__ == "__main__":
    # Initialize security components
    pad = PresentationAttackDetector()
    
    # Test with synthetic face sequence
    def create_test_sequence(num_frames: int = 5) -> List[np.ndarray]:
        """Create synthetic face sequence for testing"""
        sequence = []
        for i in range(num_frames):
            # Create face-like image with slight variations
            face = np.random.rand(112, 112, 3) * 0.5 + 0.25
            face += np.random.normal(0, 0.02, face.shape)  # Add temporal noise
            face = np.clip(face, 0, 1)
            sequence.append((face * 255).astype(np.uint8))
        return sequence
    
    # Test presentation attack detection
    test_sequence = create_test_sequence()
    assessment = pad.detect_attack(test_sequence)
    
    print("Security Assessment Results:")
    print(f"  Is Live: {assessment.is_live}")
    print(f"  Attack Probability: {assessment.attack_probability:.3f}")
    print(f"  Confidence: {assessment.confidence:.3f}")
    print(f"  Detected Attacks: {assessment.detected_attacks}")
    
    # Test privacy protection
    privacy = PrivacyProtection(epsilon=1.0)
    test_embedding = np.random.randn(512).astype(np.float32)
    test_embedding = test_embedding / np.linalg.norm(test_embedding)
    
    # Add differential privacy
    private_embedding = privacy.add_differential_privacy(test_embedding.reshape(1, -1))
    print(f"\nPrivacy Protection:")
    print(f"  Original norm: {np.linalg.norm(test_embedding):.3f}")
    print(f"  Private norm: {np.linalg.norm(private_embedding):.3f}")
    print(f"  Similarity: {np.dot(test_embedding, private_embedding.flatten()):.3f}")
    
    # Test encryption
    encrypted = privacy.encrypt_embedding(test_embedding)
    decrypted = privacy.decrypt_embedding(encrypted, test_embedding.shape)
    print(f"  Encryption round-trip error: {np.mean(np.abs(test_embedding - decrypted)):.6f}")
