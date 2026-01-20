# Face Detection System

A comprehensive face detection system built with OpenCV and face_recognition libraries, featuring both REST API and command-line interfaces.

## Features

- **Multiple Detection Backends**: Support for OpenCV Haar cascades and face_recognition library
- **REST API**: Flask-based web service for face detection
- **Command Line Interface**: Standalone CLI tool for batch processing
- **Flexible Input**: Support for single images, batch processing, and various image formats
- **Detailed Results**: Bounding box coordinates, confidence scores, and face encodings
- **Docker Support**: Containerized deployment for easy scaling

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd codegen
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

#### Web API
Start the Flask server:
```bash
python app.py
```

Upload an image for face detection:
```bash
curl -X POST -F "image=@path/to/image.jpg" http://localhost:5000/detect
```

#### Command Line
Detect faces in a single image:
```bash
python cli.py detect path/to/image.jpg
```

Process multiple images:
```bash
python cli.py batch path/to/images/
```

## API Endpoints

- `POST /detect` - Detect faces in uploaded image
- `POST /batch` - Process multiple images
- `GET /health` - Health check endpoint

## Configuration

The system can be configured through environment variables or the `config.py` file:

- `DETECTION_METHOD`: Choose between 'opencv' or 'face_recognition'
- `CONFIDENCE_THRESHOLD`: Minimum confidence for face detection
- `MAX_IMAGE_SIZE`: Maximum allowed image size for processing
- `OUTPUT_FORMAT`: Output format for results ('json', 'xml')

## Docker Deployment

Build and run with Docker:
```bash
docker build -t face-detection .
docker run -p 5000:5000 face-detection
```

Or use docker-compose:
```bash
docker-compose up
```

## Examples

See the `examples/` directory for detailed usage examples and integration patterns.

## Testing

Run the test suite:
```bash
python -m pytest tests/
```

## License

MIT License - see LICENSE file for details.

