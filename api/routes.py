"""
API routes for face detection system
"""
import os
import cv2
import numpy as np
from flask import Blueprint, request, jsonify, send_file
from werkzeug.utils import secure_filename
import tempfile
import logging
from typing import Dict, List
import base64
from io import BytesIO
from PIL import Image

from face_detector import create_detector
from utils import (
    validate_image_format, 
    load_image_safe, 
    save_image_safe,
    format_detection_results,
    create_detection_summary
)
from config import get_config

# Setup logging
logger = logging.getLogger(__name__)

# Create blueprint
api_bp = Blueprint('api', __name__)

# Global detector instance
detector = None
config = None

def init_detector():
    """Initialize the face detector"""
    global detector, config
    config = get_config()
    detector = create_detector(config=config)
    logger.info(f"Face detector initialized with method: {detector.method}")

@api_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'face-detection-api',
        'version': '1.0.0',
        'detector_method': detector.method if detector else 'not_initialized'
    })

@api_bp.route('/detect', methods=['POST'])
def detect_faces():
    """
    Detect faces in uploaded image
    
    Expected form data:
    - image: Image file
    - draw_boxes: Optional boolean to draw bounding boxes
    - return_image: Optional boolean to return processed image
    """
    try:
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        # Validate file format
        if not validate_image_format(file.filename, config.SUPPORTED_FORMATS):
            return jsonify({
                'error': f'Unsupported file format. Supported formats: {config.SUPPORTED_FORMATS}'
            }), 400
        
        # Get optional parameters
        draw_boxes = request.form.get('draw_boxes', 'false').lower() == 'true'
        return_image = request.form.get('return_image', 'false').lower() == 'true'
        
        # Read image data
        image_data = file.read()
        
        # Convert to OpenCV format
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        # Resize if too large
        if max(image.shape[:2]) > config.MAX_IMAGE_SIZE:
            scale = config.MAX_IMAGE_SIZE / max(image.shape[:2])
            new_width = int(image.shape[1] * scale)
            new_height = int(image.shape[0] * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        # Detect faces
        faces = detector.detect_faces(image)
        
        # Prepare response
        response_data = {
            'filename': secure_filename(file.filename),
            'image_size': {
                'width': image.shape[1],
                'height': image.shape[0]
            },
            'faces_detected': len(faces),
            'faces': faces,
            'method': detector.method
        }
        
        # Add processed image if requested
        if return_image:
            if draw_boxes and faces:
                processed_image = detector.draw_faces(image, faces)
            else:
                processed_image = image
            
            # Convert to base64
            _, buffer = cv2.imencode('.jpg', processed_image)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            response_data['processed_image'] = f"data:image/jpeg;base64,{image_base64}"
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Face detection error: {e}")
        return jsonify({'error': str(e)}), 500

@api_bp.route('/batch', methods=['POST'])
def batch_detect():
    """
    Process multiple images for face detection
    
    Expected form data:
    - images: Multiple image files
    """
    try:
        # Check if image files are present
        if 'images' not in request.files:
            return jsonify({'error': 'No image files provided'}), 400
        
        files = request.files.getlist('images')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No image files selected'}), 400
        
        results = []
        
        for file in files:
            try:
                # Validate file format
                if not validate_image_format(file.filename, config.SUPPORTED_FORMATS):
                    results.append({
                        'filename': secure_filename(file.filename),
                        'error': f'Unsupported file format',
                        'faces_detected': 0,
                        'faces': []
                    })
                    continue
                
                # Read and process image
                image_data = file.read()
                nparr = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if image is None:
                    results.append({
                        'filename': secure_filename(file.filename),
                        'error': 'Invalid image data',
                        'faces_detected': 0,
                        'faces': []
                    })
                    continue
                
                # Resize if needed
                if max(image.shape[:2]) > config.MAX_IMAGE_SIZE:
                    scale = config.MAX_IMAGE_SIZE / max(image.shape[:2])
                    new_width = int(image.shape[1] * scale)
                    new_height = int(image.shape[0] * scale)
                    image = cv2.resize(image, (new_width, new_height))
                
                # Detect faces
                faces = detector.detect_faces(image)
                
                results.append({
                    'filename': secure_filename(file.filename),
                    'image_size': {
                        'width': image.shape[1],
                        'height': image.shape[0]
                    },
                    'faces_detected': len(faces),
                    'faces': faces,
                    'method': detector.method
                })
                
            except Exception as e:
                logger.error(f"Error processing {file.filename}: {e}")
                results.append({
                    'filename': secure_filename(file.filename),
                    'error': str(e),
                    'faces_detected': 0,
                    'faces': []
                })
        
        # Create summary
        summary = create_detection_summary(results)
        
        return jsonify({
            'summary': summary,
            'results': results
        })
        
    except Exception as e:
        logger.error(f"Batch detection error: {e}")
        return jsonify({'error': str(e)}), 500

@api_bp.route('/config', methods=['GET'])
def get_config_info():
    """Get current configuration information"""
    return jsonify({
        'detection_method': config.DETECTION_METHOD,
        'confidence_threshold': config.CONFIDENCE_THRESHOLD,
        'max_image_size': config.MAX_IMAGE_SIZE,
        'supported_formats': config.SUPPORTED_FORMATS,
        'min_face_size': config.MIN_FACE_SIZE,
        'scale_factor': config.SCALE_FACTOR,
        'min_neighbors': config.MIN_NEIGHBORS
    })

@api_bp.route('/methods', methods=['GET'])
def get_available_methods():
    """Get available detection methods"""
    return jsonify({
        'available_methods': ['opencv', 'face_recognition'],
        'current_method': detector.method if detector else None,
        'descriptions': {
            'opencv': 'Fast Haar cascade-based detection, good for real-time applications',
            'face_recognition': 'More accurate deep learning-based detection with face encodings'
        }
    })

@api_bp.route('/switch_method', methods=['POST'])
def switch_detection_method():
    """
    Switch detection method
    
    Expected JSON:
    - method: Detection method ('opencv' or 'face_recognition')
    """
    try:
        data = request.get_json()
        if not data or 'method' not in data:
            return jsonify({'error': 'Method not specified'}), 400
        
        method = data['method'].lower()
        if method not in ['opencv', 'face_recognition']:
            return jsonify({'error': 'Invalid method. Use "opencv" or "face_recognition"'}), 400
        
        # Reinitialize detector with new method
        global detector
        detector = create_detector(method=method, config=config)
        
        return jsonify({
            'message': f'Detection method switched to {method}',
            'current_method': detector.method
        })
        
    except Exception as e:
        logger.error(f"Error switching method: {e}")
        return jsonify({'error': str(e)}), 500

@api_bp.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large. Maximum size allowed is 16MB'}), 413

@api_bp.errorhandler(400)
def bad_request(e):
    """Handle bad request error"""
    return jsonify({'error': 'Bad request'}), 400

@api_bp.errorhandler(500)
def internal_error(e):
    """Handle internal server error"""
    return jsonify({'error': 'Internal server error'}), 500

