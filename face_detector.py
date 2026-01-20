"""
Core face detection module supporting multiple detection backends
"""
import cv2
import numpy as np
import face_recognition
from typing import List, Tuple, Dict, Optional, Union
import logging
from config import get_config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceDetector:
    """
    Face detection class supporting multiple backends
    """
    
    def __init__(self, method: str = 'opencv', config=None):
        """
        Initialize face detector
        
        Args:
            method: Detection method ('opencv' or 'face_recognition')
            config: Configuration object
        """
        self.config = config or get_config()
        self.method = method.lower()
        self.cascade = None
        
        if self.method == 'opencv':
            self._init_opencv()
        elif self.method == 'face_recognition':
            logger.info("Using face_recognition library for detection")
        else:
            raise ValueError(f"Unsupported detection method: {method}")
    
    def _init_opencv(self):
        """Initialize OpenCV cascade classifier"""
        try:
            # Use custom cascade path if provided, otherwise use default
            cascade_path = (self.config.OPENCV_CASCADE_PATH or 
                          cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.cascade = cv2.CascadeClassifier(cascade_path)
            
            if self.cascade.empty():
                raise ValueError("Failed to load cascade classifier")
            
            logger.info(f"OpenCV cascade classifier loaded from: {cascade_path}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenCV cascade: {e}")
            raise
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces in an image
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of dictionaries containing face detection results
        """
        if self.method == 'opencv':
            return self._detect_opencv(image)
        elif self.method == 'face_recognition':
            return self._detect_face_recognition(image)
        else:
            raise ValueError(f"Unsupported detection method: {self.method}")
    
    def _detect_opencv(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces using OpenCV
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of face detection results
        """
        try:
            # Convert to grayscale for detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=self.config.SCALE_FACTOR,
                minNeighbors=self.config.MIN_NEIGHBORS,
                minSize=(self.config.MIN_FACE_SIZE, self.config.MIN_FACE_SIZE)
            )
            
            results = []
            for i, (x, y, w, h) in enumerate(faces):
                # Calculate confidence (OpenCV doesn't provide confidence directly)
                # We'll use a simple heuristic based on face size
                confidence = min(1.0, (w * h) / (100 * 100))  # Normalize by 100x100 face
                
                if confidence >= self.config.CONFIDENCE_THRESHOLD:
                    results.append({
                        'id': i,
                        'bbox': {
                            'x': int(x),
                            'y': int(y),
                            'width': int(w),
                            'height': int(h)
                        },
                        'confidence': float(confidence),
                        'method': 'opencv'
                    })
            
            logger.info(f"OpenCV detected {len(results)} faces")
            return results
            
        except Exception as e:
            logger.error(f"OpenCV face detection failed: {e}")
            return []
    
    def _detect_face_recognition(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces using face_recognition library
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of face detection results
        """
        try:
            # Convert BGR to RGB (face_recognition expects RGB)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect face locations
            face_locations = face_recognition.face_locations(rgb_image)
            
            # Get face encodings for additional features
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            results = []
            for i, ((top, right, bottom, left), encoding) in enumerate(zip(face_locations, face_encodings)):
                # Calculate face dimensions
                width = right - left
                height = bottom - top
                
                # Simple confidence based on face size and encoding quality
                confidence = min(1.0, (width * height) / (50 * 50))
                
                if confidence >= self.config.CONFIDENCE_THRESHOLD:
                    results.append({
                        'id': i,
                        'bbox': {
                            'x': int(left),
                            'y': int(top),
                            'width': int(width),
                            'height': int(height)
                        },
                        'confidence': float(confidence),
                        'encoding': encoding.tolist(),  # Face encoding for recognition
                        'method': 'face_recognition'
                    })
            
            logger.info(f"face_recognition detected {len(results)} faces")
            return results
            
        except Exception as e:
            logger.error(f"face_recognition detection failed: {e}")
            return []
    
    def draw_faces(self, image: np.ndarray, faces: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes around detected faces
        
        Args:
            image: Input image
            faces: List of face detection results
            
        Returns:
            Image with drawn bounding boxes
        """
        result_image = image.copy()
        
        for face in faces:
            bbox = face['bbox']
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
            
            # Draw rectangle
            cv2.rectangle(
                result_image,
                (x, y),
                (x + w, y + h),
                self.config.RECTANGLE_COLOR,
                self.config.RECTANGLE_THICKNESS
            )
            
            # Draw confidence score
            confidence_text = f"{face['confidence']:.2f}"
            cv2.putText(
                result_image,
                confidence_text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.config.RECTANGLE_COLOR,
                1
            )
        
        return result_image
    
    def process_image(self, image_path: str, output_path: Optional[str] = None) -> Dict:
        """
        Process a single image file
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save result image
            
        Returns:
            Dictionary containing detection results and metadata
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Resize if too large
            height, width = image.shape[:2]
            if max(height, width) > self.config.MAX_IMAGE_SIZE:
                scale = self.config.MAX_IMAGE_SIZE / max(height, width)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height))
                logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")
            
            # Detect faces
            faces = self.detect_faces(image)
            
            # Draw faces if requested and save output
            if output_path and self.config.DRAW_RECTANGLES:
                result_image = self.draw_faces(image, faces)
                cv2.imwrite(output_path, result_image)
                logger.info(f"Result saved to: {output_path}")
            
            return {
                'image_path': image_path,
                'image_size': {'width': image.shape[1], 'height': image.shape[0]},
                'faces_detected': len(faces),
                'faces': faces,
                'method': self.method,
                'output_path': output_path
            }
            
        except Exception as e:
            logger.error(f"Failed to process image {image_path}: {e}")
            return {
                'image_path': image_path,
                'error': str(e),
                'faces_detected': 0,
                'faces': []
            }

def create_detector(method: str = None, config=None) -> FaceDetector:
    """
    Factory function to create face detector
    
    Args:
        method: Detection method
        config: Configuration object
        
    Returns:
        FaceDetector instance
    """
    config = config or get_config()
    method = method or config.DETECTION_METHOD
    return FaceDetector(method=method, config=config)

