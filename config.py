"""
Configuration settings for the Face Detection System
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Base configuration class"""
    
    # Detection settings
    DETECTION_METHOD = os.getenv('DETECTION_METHOD', 'opencv')  # 'opencv' or 'face_recognition'
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '0.5'))
    MIN_FACE_SIZE = int(os.getenv('MIN_FACE_SIZE', '30'))
    SCALE_FACTOR = float(os.getenv('SCALE_FACTOR', '1.1'))
    MIN_NEIGHBORS = int(os.getenv('MIN_NEIGHBORS', '5'))
    
    # Image processing settings
    MAX_IMAGE_SIZE = int(os.getenv('MAX_IMAGE_SIZE', '2048'))  # Max width/height in pixels
    SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'webp']
    
    # API settings
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', '5000'))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', '16777216'))  # 16MB
    
    # Output settings
    OUTPUT_FORMAT = os.getenv('OUTPUT_FORMAT', 'json')  # 'json' or 'xml'
    DRAW_RECTANGLES = os.getenv('DRAW_RECTANGLES', 'True').lower() == 'true'
    RECTANGLE_COLOR = tuple(map(int, os.getenv('RECTANGLE_COLOR', '0,255,0').split(',')))
    RECTANGLE_THICKNESS = int(os.getenv('RECTANGLE_THICKNESS', '2'))
    
    # Logging settings
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'face_detection.log')
    
    # Model paths (for custom models)
    OPENCV_CASCADE_PATH = os.getenv('OPENCV_CASCADE_PATH', '')
    CUSTOM_MODEL_PATH = os.getenv('CUSTOM_MODEL_PATH', '')

class DevelopmentConfig(Config):
    """Development configuration"""
    FLASK_DEBUG = True
    LOG_LEVEL = 'DEBUG'

class ProductionConfig(Config):
    """Production configuration"""
    FLASK_DEBUG = False
    LOG_LEVEL = 'WARNING'

class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    FLASK_DEBUG = True
    LOG_LEVEL = 'DEBUG'

# Configuration mapping
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}

def get_config(config_name=None):
    """Get configuration based on environment"""
    if config_name is None:
        config_name = os.getenv('FLASK_ENV', 'default')
    return config.get(config_name, config['default'])

