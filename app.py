"""
Flask application for face detection API
"""
import os
import logging
from flask import Flask, jsonify, request
from flask_cors import CORS
from config import get_config
from api.routes import api_bp, init_detector

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_app(config_name=None):
    """
    Application factory pattern
    
    Args:
        config_name: Configuration environment name
        
    Returns:
        Flask application instance
    """
    app = Flask(__name__)
    
    # Load configuration
    config = get_config(config_name)
    app.config.from_object(config)
    
    # Set maximum content length for file uploads
    app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH
    
    # Enable CORS for cross-origin requests
    CORS(app)
    
    # Initialize face detector
    with app.app_context():
        init_detector()
    
    # Register blueprints
    app.register_blueprint(api_bp, url_prefix='/api/v1')
    
    # Root endpoint
    @app.route('/')
    def index():
        return jsonify({
            'service': 'Face Detection API',
            'version': '1.0.0',
            'status': 'running',
            'endpoints': {
                'health': '/api/v1/health',
                'detect': '/api/v1/detect',
                'batch': '/api/v1/batch',
                'config': '/api/v1/config',
                'methods': '/api/v1/methods',
                'switch_method': '/api/v1/switch_method'
            },
            'documentation': {
                'detect': 'POST /api/v1/detect - Upload image file for face detection',
                'batch': 'POST /api/v1/batch - Upload multiple images for batch processing',
                'health': 'GET /api/v1/health - Service health check',
                'config': 'GET /api/v1/config - Get current configuration',
                'methods': 'GET /api/v1/methods - Get available detection methods',
                'switch_method': 'POST /api/v1/switch_method - Switch detection method'
            }
        })
    
    # Global error handlers
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Endpoint not found'}), 404
    
    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({'error': 'Method not allowed'}), 405
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413
    
    @app.errorhandler(500)
    def internal_server_error(error):
        logger.error(f"Internal server error: {error}")
        return jsonify({'error': 'Internal server error'}), 500
    
    return app

def main():
    """Main entry point for running the application"""
    # Get configuration
    config = get_config()
    
    # Create Flask app
    app = create_app()
    
    # Create upload directories
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('output', exist_ok=True)
    
    logger.info(f"Starting Face Detection API server...")
    logger.info(f"Detection method: {config.DETECTION_METHOD}")
    logger.info(f"Server will run on {config.FLASK_HOST}:{config.FLASK_PORT}")
    
    # Run the application
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True
    )

if __name__ == '__main__':
    main()

