"""
Unit tests for the face detection system
"""
import unittest
import numpy as np
import cv2
import os
import sys
import tempfile
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_detector import FaceDetector, create_detector
from utils import (
    validate_image_format, 
    resize_image, 
    load_image_safe,
    save_image_safe,
    calculate_face_area,
    calculate_face_center,
    filter_faces_by_size,
    format_detection_results
)
from config import get_config, Config

class TestFaceDetector(unittest.TestCase):
    """Test cases for FaceDetector class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = get_config()
        self.sample_image = self.create_test_image()
    
    def create_test_image(self, width=200, height=150):
        """Create a simple test image"""
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image.fill(128)  # Gray background
        
        # Add a simple face-like pattern
        center_x, center_y = width // 2, height // 2
        cv2.circle(image, (center_x, center_y), 40, (200, 200, 200), -1)
        cv2.circle(image, (center_x - 15, center_y - 10), 3, (0, 0, 0), -1)
        cv2.circle(image, (center_x + 15, center_y - 10), 3, (0, 0, 0), -1)
        cv2.ellipse(image, (center_x, center_y + 15), (10, 5), 0, 0, 180, (0, 0, 0), 1)
        
        return image
    
    def test_detector_initialization_opencv(self):
        """Test OpenCV detector initialization"""
        detector = FaceDetector(method='opencv', config=self.config)
        self.assertEqual(detector.method, 'opencv')
        self.assertIsNotNone(detector.cascade)
    
    def test_detector_initialization_face_recognition(self):
        """Test face_recognition detector initialization"""
        try:
            detector = FaceDetector(method='face_recognition', config=self.config)
            self.assertEqual(detector.method, 'face_recognition')
        except ImportError:
            self.skipTest("face_recognition library not available")
    
    def test_invalid_method(self):
        """Test invalid detection method"""
        with self.assertRaises(ValueError):
            FaceDetector(method='invalid_method', config=self.config)
    
    def test_detect_faces_opencv(self):
        """Test face detection with OpenCV"""
        detector = FaceDetector(method='opencv', config=self.config)
        faces = detector.detect_faces(self.sample_image)
        
        self.assertIsInstance(faces, list)
        # Each face should have required fields
        for face in faces:
            self.assertIn('id', face)
            self.assertIn('bbox', face)
            self.assertIn('confidence', face)
            self.assertIn('method', face)
            self.assertEqual(face['method'], 'opencv')
    
    def test_detect_faces_face_recognition(self):
        """Test face detection with face_recognition"""
        try:
            detector = FaceDetector(method='face_recognition', config=self.config)
            faces = detector.detect_faces(self.sample_image)
            
            self.assertIsInstance(faces, list)
            for face in faces:
                self.assertIn('id', face)
                self.assertIn('bbox', face)
                self.assertIn('confidence', face)
                self.assertIn('method', face)
                self.assertEqual(face['method'], 'face_recognition')
                # face_recognition should also provide encodings
                if faces:  # Only check if faces were detected
                    self.assertIn('encoding', face)
        except ImportError:
            self.skipTest("face_recognition library not available")
    
    def test_draw_faces(self):
        """Test drawing bounding boxes on faces"""
        detector = FaceDetector(method='opencv', config=self.config)
        faces = detector.detect_faces(self.sample_image)
        
        # Create mock face data if no faces detected
        if not faces:
            faces = [{
                'id': 0,
                'bbox': {'x': 50, 'y': 50, 'width': 100, 'height': 100},
                'confidence': 0.8,
                'method': 'opencv'
            }]
        
        result_image = detector.draw_faces(self.sample_image, faces)
        
        # Check that result image has same dimensions
        self.assertEqual(result_image.shape, self.sample_image.shape)
        # Check that image was modified (not identical)
        self.assertFalse(np.array_equal(result_image, self.sample_image))
    
    def test_process_image(self):
        """Test processing a single image file"""
        detector = FaceDetector(method='opencv', config=self.config)
        
        # Save test image to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            cv2.imwrite(tmp_file.name, self.sample_image)
            
            # Process the image
            result = detector.process_image(tmp_file.name)
            
            # Clean up
            os.unlink(tmp_file.name)
        
        # Check result structure
        self.assertIn('image_path', result)
        self.assertIn('image_size', result)
        self.assertIn('faces_detected', result)
        self.assertIn('faces', result)
        self.assertIn('method', result)
        
        self.assertIsInstance(result['faces_detected'], int)
        self.assertIsInstance(result['faces'], list)
        self.assertEqual(result['method'], 'opencv')
    
    def test_create_detector_factory(self):
        """Test detector factory function"""
        detector = create_detector(method='opencv')
        self.assertIsInstance(detector, FaceDetector)
        self.assertEqual(detector.method, 'opencv')

class TestUtils(unittest.TestCase):
    """Test cases for utility functions"""
    
    def test_validate_image_format(self):
        """Test image format validation"""
        supported_formats = ['jpg', 'jpeg', 'png', 'bmp']
        
        self.assertTrue(validate_image_format('test.jpg', supported_formats))
        self.assertTrue(validate_image_format('test.JPEG', supported_formats))
        self.assertTrue(validate_image_format('test.png', supported_formats))
        self.assertFalse(validate_image_format('test.gif', supported_formats))
        self.assertFalse(validate_image_format('test.txt', supported_formats))
    
    def test_resize_image(self):
        """Test image resizing"""
        # Create test image
        image = np.zeros((400, 600, 3), dtype=np.uint8)
        
        # Resize to max 300
        resized = resize_image(image, 300)
        
        # Check that max dimension is 300
        self.assertLessEqual(max(resized.shape[:2]), 300)
        
        # Check aspect ratio is maintained
        original_ratio = image.shape[1] / image.shape[0]  # width/height
        resized_ratio = resized.shape[1] / resized.shape[0]
        self.assertAlmostEqual(original_ratio, resized_ratio, places=2)
    
    def test_calculate_face_area(self):
        """Test face area calculation"""
        bbox = {'x': 10, 'y': 20, 'width': 100, 'height': 80}
        area = calculate_face_area(bbox)
        self.assertEqual(area, 8000)  # 100 * 80
    
    def test_calculate_face_center(self):
        """Test face center calculation"""
        bbox = {'x': 10, 'y': 20, 'width': 100, 'height': 80}
        center_x, center_y = calculate_face_center(bbox)
        self.assertEqual(center_x, 60)  # 10 + 100/2
        self.assertEqual(center_y, 60)  # 20 + 80/2
    
    def test_filter_faces_by_size(self):
        """Test filtering faces by minimum area"""
        faces = [
            {'bbox': {'x': 0, 'y': 0, 'width': 50, 'height': 50}},  # area: 2500
            {'bbox': {'x': 0, 'y': 0, 'width': 20, 'height': 20}},  # area: 400
            {'bbox': {'x': 0, 'y': 0, 'width': 40, 'height': 40}},  # area: 1600
        ]
        
        filtered = filter_faces_by_size(faces, min_area=1000)
        self.assertEqual(len(filtered), 2)  # Only first and third face
    
    def test_format_detection_results(self):
        """Test result formatting"""
        results = {
            'faces_detected': 2,
            'faces': [
                {'id': 0, 'bbox': {'x': 10, 'y': 20, 'width': 30, 'height': 40}},
                {'id': 1, 'bbox': {'x': 50, 'y': 60, 'width': 70, 'height': 80}}
            ]
        }
        
        # Test JSON formatting
        json_result = format_detection_results(results, 'json')
        self.assertIsInstance(json_result, str)
        # Should be valid JSON
        parsed = json.loads(json_result)
        self.assertEqual(parsed['faces_detected'], 2)
        
        # Test XML formatting
        xml_result = format_detection_results(results, 'xml')
        self.assertIsInstance(xml_result, str)
        self.assertIn('<detection_results>', xml_result)

class TestConfig(unittest.TestCase):
    """Test cases for configuration"""
    
    def test_default_config(self):
        """Test default configuration values"""
        config = get_config()
        
        self.assertIn(config.DETECTION_METHOD, ['opencv', 'face_recognition'])
        self.assertIsInstance(config.CONFIDENCE_THRESHOLD, float)
        self.assertIsInstance(config.MAX_IMAGE_SIZE, int)
        self.assertIsInstance(config.SUPPORTED_FORMATS, list)
        self.assertGreater(config.MAX_IMAGE_SIZE, 0)
        self.assertGreaterEqual(config.CONFIDENCE_THRESHOLD, 0.0)
        self.assertLessEqual(config.CONFIDENCE_THRESHOLD, 1.0)
    
    def test_config_inheritance(self):
        """Test configuration class inheritance"""
        from config import DevelopmentConfig, ProductionConfig, TestingConfig
        
        dev_config = DevelopmentConfig()
        prod_config = ProductionConfig()
        test_config = TestingConfig()
        
        # All should inherit from base Config
        self.assertTrue(hasattr(dev_config, 'DETECTION_METHOD'))
        self.assertTrue(hasattr(prod_config, 'DETECTION_METHOD'))
        self.assertTrue(hasattr(test_config, 'DETECTION_METHOD'))
        
        # Development should have debug enabled
        self.assertTrue(dev_config.FLASK_DEBUG)
        
        # Production should have debug disabled
        self.assertFalse(prod_config.FLASK_DEBUG)

def create_test_suite():
    """Create test suite"""
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTest(unittest.makeSuite(TestFaceDetector))
    suite.addTest(unittest.makeSuite(TestUtils))
    suite.addTest(unittest.makeSuite(TestConfig))
    
    return suite

if __name__ == '__main__':
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    suite = create_test_suite()
    result = runner.run(suite)
    
    # Exit with error code if tests failed
    sys.exit(0 if result.wasSuccessful() else 1)

