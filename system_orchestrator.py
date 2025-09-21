"""
System Orchestrator for Face Embedding Pipeline

This module provides the main orchestration layer that coordinates all components
of the face embedding system for production deployment at massive scale.
"""

import asyncio
import logging
import time
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import redis
import psycopg2

from face_embedding_pipeline import FaceEmbeddingPipeline, EmbeddingResult, SearchResult
from security_components import (
    PresentationAttackDetector, AdversarialDefense, 
    PrivacyProtection, SecurityMonitor
)
from data_operations import DataCurator, DataSample
from training_pipeline import TrainingPipeline, TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class SystemConfig:
    """System-wide configuration"""
    # Infrastructure
    redis_host: str = "localhost"
    redis_port: int = 6379
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "face_embeddings"
    
    # Scaling
    max_concurrent_enrollments: int = 1000
    max_concurrent_verifications: int = 5000
    batch_processing_size: int = 100
    
    # Performance
    embedding_cache_ttl: int = 3600  # 1 hour
    search_timeout: int = 1000  # milliseconds
    enrollment_timeout: int = 3000  # milliseconds
    
    # Security
    enable_pad: bool = True
    enable_adversarial_defense: bool = True
    enable_privacy_protection: bool = True
    privacy_epsilon: float = 1.0
    
    # Monitoring
    enable_monitoring: bool = True
    alert_threshold_anomaly_rate: float = 0.05
    alert_threshold_attack_rate: float = 0.01
    
    # Model management
    model_path: str = "/models/face_embedding_model.pth"
    backup_model_path: str = "/models/backup_model.pth"
    model_update_frequency: int = 86400  # 24 hours in seconds


@dataclass
class SystemMetrics:
    """System performance metrics"""
    # Throughput
    enrollments_per_second: float = 0.0
    verifications_per_second: float = 0.0
    
    # Latency
    avg_enrollment_latency: float = 0.0
    avg_verification_latency: float = 0.0
    p95_enrollment_latency: float = 0.0
    p95_verification_latency: float = 0.0
    
    # Accuracy
    current_tar_at_far_1e6: float = 0.0
    current_eer: float = 1.0
    
    # System health
    active_connections: int = 0
    cpu_utilization: float = 0.0
    memory_utilization: float = 0.0
    gpu_utilization: float = 0.0
    
    # Security
    attack_detection_rate: float = 0.0
    anomaly_detection_rate: float = 0.0
    
    # Data
    total_enrolled_identities: int = 0
    total_embeddings_processed: int = 0


class DatabaseManager:
    """
    Database management for user metadata and audit logs
    
    Handles PostgreSQL operations for storing user information,
    audit trails, and system metrics.
    """
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.connection_pool = None
        
    async def initialize(self):
        """Initialize database connections"""
        try:
            # In production, would use proper connection pooling
            self.connection = psycopg2.connect(
                host=self.config.postgres_host,
                port=self.config.postgres_port,
                database=self.config.postgres_db,
                user="face_embedding_user",  # From environment
                password="secure_password"   # From environment
            )
            
            await self._create_tables()
            logger.info("Database manager initialized")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    async def _create_tables(self):
        """Create necessary database tables"""
        create_tables_sql = """
        CREATE TABLE IF NOT EXISTS users (
            user_id VARCHAR(255) PRIMARY KEY,
            enrollment_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            quality_score FLOAT,
            demographics JSONB,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS enrollments (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(255) REFERENCES users(user_id),
            embedding_hash VARCHAR(255),
            quality_score FLOAT,
            processing_time FLOAT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS verifications (
            id SERIAL PRIMARY KEY,
            query_user_id VARCHAR(255),
            matched_user_id VARCHAR(255),
            similarity_score FLOAT,
            confidence FLOAT,
            processing_time FLOAT,
            is_successful BOOLEAN,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS security_events (
            id SERIAL PRIMARY KEY,
            event_type VARCHAR(100),
            user_id VARCHAR(255),
            details JSONB,
            severity VARCHAR(50),
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS system_metrics (
            id SERIAL PRIMARY KEY,
            metric_name VARCHAR(100),
            metric_value FLOAT,
            metadata JSONB,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS idx_users_enrollment_timestamp ON users(enrollment_timestamp);
        CREATE INDEX IF NOT EXISTS idx_verifications_timestamp ON verifications(timestamp);
        CREATE INDEX IF NOT EXISTS idx_security_events_timestamp ON security_events(timestamp);
        """
        
        cursor = self.connection.cursor()
        cursor.execute(create_tables_sql)
        self.connection.commit()
        cursor.close()
    
    async def store_user(self, user_id: str, demographics: Dict, quality_score: float):
        """Store user information"""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT INTO users (user_id, quality_score, demographics)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    quality_score = EXCLUDED.quality_score,
                    demographics = EXCLUDED.demographics,
                    updated_at = CURRENT_TIMESTAMP
            """, (user_id, quality_score, json.dumps(demographics)))
            
            self.connection.commit()
            cursor.close()
            
        except Exception as e:
            logger.error(f"Failed to store user {user_id}: {e}")
            self.connection.rollback()
    
    async def log_enrollment(self, user_id: str, embedding_hash: str, 
                           quality_score: float, processing_time: float):
        """Log enrollment event"""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT INTO enrollments (user_id, embedding_hash, quality_score, processing_time)
                VALUES (%s, %s, %s, %s)
            """, (user_id, embedding_hash, quality_score, processing_time))
            
            self.connection.commit()
            cursor.close()
            
        except Exception as e:
            logger.error(f"Failed to log enrollment for {user_id}: {e}")
            self.connection.rollback()
    
    async def log_verification(self, query_user_id: str, matched_user_id: Optional[str],
                             similarity_score: float, confidence: float, 
                             processing_time: float, is_successful: bool):
        """Log verification event"""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT INTO verifications 
                (query_user_id, matched_user_id, similarity_score, confidence, 
                 processing_time, is_successful)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (query_user_id, matched_user_id, similarity_score, 
                  confidence, processing_time, is_successful))
            
            self.connection.commit()
            cursor.close()
            
        except Exception as e:
            logger.error(f"Failed to log verification: {e}")
            self.connection.rollback()
    
    async def log_security_event(self, event_type: str, user_id: Optional[str],
                                details: Dict, severity: str = "medium"):
        """Log security event"""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT INTO security_events (event_type, user_id, details, severity)
                VALUES (%s, %s, %s, %s)
            """, (event_type, user_id, json.dumps(details), severity))
            
            self.connection.commit()
            cursor.close()
            
        except Exception as e:
            logger.error(f"Failed to log security event: {e}")
            self.connection.rollback()


class SystemOrchestrator:
    """
    Main system orchestrator coordinating all components
    
    Provides high-level API for enrollment, verification, and system management
    while handling scaling, security, and monitoring concerns.
    """
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.metrics = SystemMetrics()
        
        # Core components
        self.pipeline = None
        self.security_monitor = None
        self.pad_detector = None
        self.adversarial_defense = None
        self.privacy_protection = None
        self.db_manager = None
        
        # Async components
        self.enrollment_semaphore = None
        self.verification_semaphore = None
        self.executor = None
        
        # Monitoring
        self.metrics_history = []
        self.last_metrics_update = time.time()
        
        logger.info("System Orchestrator initialized")
    
    async def initialize(self):
        """Initialize all system components"""
        logger.info("Initializing system components...")
        
        # Initialize core pipeline
        self.pipeline = FaceEmbeddingPipeline(self.config.model_path)
        
        # Initialize security components
        if self.config.enable_pad:
            self.pad_detector = PresentationAttackDetector()
        
        if self.config.enable_adversarial_defense:
            self.adversarial_defense = AdversarialDefense(self.pipeline.model)
        
        if self.config.enable_privacy_protection:
            self.privacy_protection = PrivacyProtection(self.config.privacy_epsilon)
        
        if self.config.enable_monitoring:
            self.security_monitor = SecurityMonitor()
        
        # Initialize database
        self.db_manager = DatabaseManager(self.config)
        await self.db_manager.initialize()
        
        # Initialize async components
        self.enrollment_semaphore = asyncio.Semaphore(self.config.max_concurrent_enrollments)
        self.verification_semaphore = asyncio.Semaphore(self.config.max_concurrent_verifications)
        self.executor = ThreadPoolExecutor(max_workers=20)
        
        # Start background tasks
        asyncio.create_task(self._metrics_collection_loop())
        asyncio.create_task(self._health_check_loop())
        
        logger.info("System initialization completed")
    
    async def enroll_user(self, user_id: str, face_images: List[np.ndarray], 
                         metadata: Dict = None) -> Dict[str, Any]:
        """
        Enroll a user with comprehensive security and quality checks
        
        Args:
            user_id: Unique user identifier
            face_images: List of face images for enrollment
            metadata: Additional metadata
            
        Returns:
            Enrollment result with status and metrics
        """
        start_time = time.time()
        
        async with self.enrollment_semaphore:
            try:
                # Input validation
                if not face_images or len(face_images) == 0:
                    return {
                        'success': False,
                        'error': 'No face images provided',
                        'user_id': user_id
                    }
                
                # Use the best quality image for enrollment
                best_image = await self._select_best_image(face_images)
                
                # Security checks
                security_result = await self._perform_security_checks(
                    face_images, user_id, "enrollment"
                )
                
                if not security_result['passed']:
                    await self.db_manager.log_security_event(
                        'enrollment_security_failure',
                        user_id,
                        security_result,
                        severity='high'
                    )
                    
                    return {
                        'success': False,
                        'error': 'Security checks failed',
                        'details': security_result,
                        'user_id': user_id
                    }
                
                # Perform enrollment
                enrollment_result = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.pipeline.enroll_user,
                    user_id,
                    best_image
                )
                
                # Apply privacy protection if enabled
                if self.config.enable_privacy_protection:
                    protected_embedding = self.privacy_protection.add_differential_privacy(
                        enrollment_result.embedding.reshape(1, -1)
                    )
                    enrollment_result.embedding = protected_embedding.flatten()
                
                # Store user information
                demographics = metadata.get('demographics', {}) if metadata else {}
                await self.db_manager.store_user(
                    user_id, demographics, enrollment_result.quality_score
                )
                
                # Log enrollment
                embedding_hash = self._compute_embedding_hash(enrollment_result.embedding)
                processing_time = time.time() - start_time
                
                await self.db_manager.log_enrollment(
                    user_id, embedding_hash, enrollment_result.quality_score, processing_time
                )
                
                # Update metrics
                self._update_enrollment_metrics(processing_time)
                
                result = {
                    'success': True,
                    'user_id': user_id,
                    'quality_score': enrollment_result.quality_score,
                    'confidence': enrollment_result.confidence,
                    'processing_time': processing_time,
                    'security_checks': security_result
                }
                
                logger.info(f"User {user_id} enrolled successfully in {processing_time:.3f}s")
                return result
                
            except asyncio.TimeoutError:
                return {
                    'success': False,
                    'error': 'Enrollment timeout',
                    'user_id': user_id
                }
            except Exception as e:
                logger.error(f"Enrollment failed for user {user_id}: {e}")
                return {
                    'success': False,
                    'error': str(e),
                    'user_id': user_id
                }
    
    async def verify_user(self, face_images: List[np.ndarray], 
                         threshold: float = 0.8, metadata: Dict = None) -> Dict[str, Any]:
        """
        Verify a user against enrolled identities
        
        Args:
            face_images: List of face images for verification
            threshold: Similarity threshold for positive match
            metadata: Additional metadata
            
        Returns:
            Verification result with matches and metrics
        """
        start_time = time.time()
        
        async with self.verification_semaphore:
            try:
                # Input validation
                if not face_images or len(face_images) == 0:
                    return {
                        'success': False,
                        'error': 'No face images provided'
                    }
                
                # Use the best quality image for verification
                best_image = await self._select_best_image(face_images)
                
                # Security checks
                security_result = await self._perform_security_checks(
                    face_images, None, "verification"
                )
                
                if not security_result['passed']:
                    await self.db_manager.log_security_event(
                        'verification_security_failure',
                        None,
                        security_result,
                        severity='medium'
                    )
                    
                    return {
                        'success': False,
                        'error': 'Security checks failed',
                        'details': security_result
                    }
                
                # Perform verification
                search_results = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.pipeline.verify_user,
                    best_image,
                    threshold
                )
                
                processing_time = time.time() - start_time
                
                # Log verification
                matched_user_id = search_results[0].user_id if search_results else None
                similarity_score = search_results[0].similarity_score if search_results else 0.0
                confidence = search_results[0].confidence if search_results else 0.0
                is_successful = len(search_results) > 0
                
                await self.db_manager.log_verification(
                    None,  # query_user_id unknown in verification
                    matched_user_id,
                    similarity_score,
                    confidence,
                    processing_time,
                    is_successful
                )
                
                # Update metrics
                self._update_verification_metrics(processing_time)
                
                result = {
                    'success': True,
                    'matches': [
                        {
                            'user_id': match.user_id,
                            'similarity_score': match.similarity_score,
                            'confidence': match.confidence,
                            'metadata': match.metadata
                        }
                        for match in search_results
                    ],
                    'processing_time': processing_time,
                    'security_checks': security_result,
                    'total_matches': len(search_results)
                }
                
                logger.info(f"Verification completed in {processing_time:.3f}s, "
                           f"found {len(search_results)} matches")
                return result
                
            except asyncio.TimeoutError:
                return {
                    'success': False,
                    'error': 'Verification timeout'
                }
            except Exception as e:
                logger.error(f"Verification failed: {e}")
                return {
                    'success': False,
                    'error': str(e)
                }
    
    async def _select_best_image(self, images: List[np.ndarray]) -> np.ndarray:
        """Select the best quality image from a list"""
        if len(images) == 1:
            return images[0]
        
        # Simple quality selection based on image statistics
        # In production, would use proper quality assessment
        best_image = images[0]
        best_score = 0.0
        
        for image in images:
            # Simple quality score based on contrast and sharpness
            gray = np.mean(image, axis=2) if len(image.shape) == 3 else image
            contrast = np.std(gray)
            sharpness = np.var(np.gradient(gray))
            
            quality_score = contrast * 0.6 + sharpness * 0.4
            
            if quality_score > best_score:
                best_score = quality_score
                best_image = image
        
        return best_image
    
    async def _perform_security_checks(self, images: List[np.ndarray], 
                                     user_id: Optional[str], operation: str) -> Dict[str, Any]:
        """Perform comprehensive security checks"""
        security_result = {
            'passed': True,
            'checks': {},
            'threats_detected': [],
            'confidence': 1.0
        }
        
        try:
            # Presentation Attack Detection
            if self.config.enable_pad and self.pad_detector:
                pad_assessment = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.pad_detector.detect_attack,
                    images
                )
                
                security_result['checks']['presentation_attack'] = {
                    'is_live': pad_assessment.is_live,
                    'attack_probability': pad_assessment.attack_probability,
                    'confidence': pad_assessment.confidence,
                    'detected_attacks': pad_assessment.detected_attacks
                }
                
                if not pad_assessment.is_live:
                    security_result['passed'] = False
                    security_result['threats_detected'].extend(pad_assessment.detected_attacks)
            
            # Adversarial Defense
            if self.config.enable_adversarial_defense and self.adversarial_defense:
                # Generate embedding for adversarial check
                test_embedding = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self._generate_embedding_for_security_check,
                    images[0]
                )
                
                is_adversarial = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.adversarial_defense.detect_adversarial,
                    test_embedding
                )
                
                security_result['checks']['adversarial'] = {
                    'is_adversarial': is_adversarial,
                    'confidence': 0.8  # Placeholder
                }
                
                if is_adversarial:
                    security_result['passed'] = False
                    security_result['threats_detected'].append('adversarial_example')
            
            # Update overall confidence
            if security_result['checks']:
                confidences = [
                    check.get('confidence', 0.5) 
                    for check in security_result['checks'].values()
                ]
                security_result['confidence'] = np.mean(confidences)
            
        except Exception as e:
            logger.error(f"Security check failed: {e}")
            security_result['passed'] = False
            security_result['error'] = str(e)
        
        return security_result
    
    def _generate_embedding_for_security_check(self, image: np.ndarray) -> np.ndarray:
        """Generate embedding for security analysis"""
        # Simplified embedding generation for security checks
        processed_image = self.pipeline._preprocess_image(image)
        
        import torch
        with torch.no_grad():
            self.pipeline.model.eval()
            image_tensor = torch.from_numpy(processed_image).unsqueeze(0)
            embedding = self.pipeline.model(image_tensor).numpy().flatten()
        
        return embedding
    
    def _compute_embedding_hash(self, embedding: np.ndarray) -> str:
        """Compute hash of embedding for storage"""
        import hashlib
        embedding_bytes = embedding.tobytes()
        return hashlib.sha256(embedding_bytes).hexdigest()
    
    def _update_enrollment_metrics(self, processing_time: float):
        """Update enrollment performance metrics"""
        self.metrics.enrollments_per_second = self._compute_throughput_metric(
            'enrollments', processing_time
        )
        
        # Update latency metrics (simplified)
        self.metrics.avg_enrollment_latency = (
            self.metrics.avg_enrollment_latency * 0.9 + processing_time * 0.1
        )
    
    def _update_verification_metrics(self, processing_time: float):
        """Update verification performance metrics"""
        self.metrics.verifications_per_second = self._compute_throughput_metric(
            'verifications', processing_time
        )
        
        # Update latency metrics (simplified)
        self.metrics.avg_verification_latency = (
            self.metrics.avg_verification_latency * 0.9 + processing_time * 0.1
        )
    
    def _compute_throughput_metric(self, operation: str, processing_time: float) -> float:
        """Compute throughput metric"""
        # Simplified throughput computation
        # In production, would use proper sliding window calculations
        return 1.0 / max(processing_time, 0.001)
    
    async def _metrics_collection_loop(self):
        """Background task for collecting system metrics"""
        while True:
            try:
                await asyncio.sleep(60)  # Collect metrics every minute
                
                # Update system metrics
                current_time = time.time()
                self.metrics.total_embeddings_processed += 1  # Placeholder
                
                # Store metrics history
                metrics_snapshot = asdict(self.metrics)
                metrics_snapshot['timestamp'] = current_time
                self.metrics_history.append(metrics_snapshot)
                
                # Keep only last 24 hours of metrics
                cutoff_time = current_time - 86400
                self.metrics_history = [
                    m for m in self.metrics_history 
                    if m['timestamp'] > cutoff_time
                ]
                
                self.last_metrics_update = current_time
                
                logger.debug("Metrics collection completed")
                
            except Exception as e:
                logger.error(f"Metrics collection failed: {e}")
    
    async def _health_check_loop(self):
        """Background task for system health monitoring"""
        while True:
            try:
                await asyncio.sleep(30)  # Health check every 30 seconds
                
                # Check system components
                health_status = await self._perform_health_check()
                
                if not health_status['healthy']:
                    logger.warning(f"System health issues detected: {health_status}")
                    
                    # Log health issues
                    await self.db_manager.log_security_event(
                        'system_health_issue',
                        None,
                        health_status,
                        severity='medium'
                    )
                
            except Exception as e:
                logger.error(f"Health check failed: {e}")
    
    async def _perform_health_check(self) -> Dict[str, Any]:
        """Perform comprehensive system health check"""
        health_status = {
            'healthy': True,
            'components': {},
            'timestamp': time.time()
        }
        
        try:
            # Check pipeline
            health_status['components']['pipeline'] = {
                'status': 'healthy' if self.pipeline else 'unhealthy',
                'details': 'Pipeline initialized' if self.pipeline else 'Pipeline not initialized'
            }
            
            # Check database
            try:
                cursor = self.db_manager.connection.cursor()
                cursor.execute("SELECT 1")
                cursor.close()
                health_status['components']['database'] = {
                    'status': 'healthy',
                    'details': 'Database connection active'
                }
            except Exception as e:
                health_status['healthy'] = False
                health_status['components']['database'] = {
                    'status': 'unhealthy',
                    'details': f'Database error: {e}'
                }
            
            # Check security components
            health_status['components']['security'] = {
                'pad_detector': 'enabled' if self.pad_detector else 'disabled',
                'adversarial_defense': 'enabled' if self.adversarial_defense else 'disabled',
                'privacy_protection': 'enabled' if self.privacy_protection else 'disabled'
            }
            
        except Exception as e:
            health_status['healthy'] = False
            health_status['error'] = str(e)
        
        return health_status
    
    async def get_system_metrics(self) -> Dict[str, Any]:
        """Get current system metrics"""
        return {
            'current_metrics': asdict(self.metrics),
            'pipeline_stats': self.pipeline.get_system_stats() if self.pipeline else {},
            'last_update': self.last_metrics_update,
            'metrics_history_length': len(self.metrics_history)
        }
    
    async def shutdown(self):
        """Graceful system shutdown"""
        logger.info("Starting system shutdown...")
        
        # Close executor
        if self.executor:
            self.executor.shutdown(wait=True)
        
        # Close database connection
        if self.db_manager and self.db_manager.connection:
            self.db_manager.connection.close()
        
        logger.info("System shutdown completed")


# Example usage and API endpoints
if __name__ == "__main__":
    async def main():
        # Initialize system
        config = SystemConfig(
            max_concurrent_enrollments=100,
            max_concurrent_verifications=500,
            enable_monitoring=True
        )
        
        orchestrator = SystemOrchestrator(config)
        await orchestrator.initialize()
        
        # Test enrollment
        print("Testing enrollment...")
        test_face = np.random.rand(112, 112, 3) * 255
        test_face = test_face.astype(np.uint8)
        
        enrollment_result = await orchestrator.enroll_user(
            "test_user_001",
            [test_face],
            metadata={'source': 'test'}
        )
        
        print(f"Enrollment result: {enrollment_result}")
        
        # Test verification
        print("\nTesting verification...")
        verification_result = await orchestrator.verify_user([test_face])
        print(f"Verification result: {verification_result}")
        
        # Get system metrics
        print("\nSystem metrics:")
        metrics = await orchestrator.get_system_metrics()
        print(f"Metrics: {metrics}")
        
        # Cleanup
        await orchestrator.shutdown()
    
    # Run the example
    asyncio.run(main())
