#!/bin/bash

# Face Detection System Deployment Script

set -e

echo "🚀 Starting Face Detection System Deployment"

# Configuration
COMPOSE_FILE="docker-compose.yml"
SERVICE_NAME="face-detection"
BACKUP_DIR="backups/$(date +%Y%m%d_%H%M%S)"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    log_info "Docker and Docker Compose are available"
}

# Create necessary directories
create_directories() {
    log_info "Creating necessary directories..."
    mkdir -p uploads output logs backups deploy/ssl
    chmod 755 uploads output logs
    log_info "Directories created successfully"
}

# Backup existing data
backup_data() {
    if [ -d "uploads" ] && [ "$(ls -A uploads)" ]; then
        log_info "Backing up existing data to $BACKUP_DIR..."
        mkdir -p "$BACKUP_DIR"
        cp -r uploads "$BACKUP_DIR/"
        cp -r output "$BACKUP_DIR/" 2>/dev/null || true
        cp -r logs "$BACKUP_DIR/" 2>/dev/null || true
        log_info "Backup completed"
    else
        log_info "No existing data to backup"
    fi
}

# Build and deploy
deploy() {
    log_info "Building Docker images..."
    docker-compose -f "$COMPOSE_FILE" build
    
    log_info "Starting services..."
    docker-compose -f "$COMPOSE_FILE" up -d
    
    log_info "Waiting for services to be ready..."
    sleep 10
    
    # Health check
    if curl -f http://localhost:5000/api/v1/health > /dev/null 2>&1; then
        log_info "✅ Face Detection API is healthy"
    else
        log_error "❌ Face Detection API health check failed"
        docker-compose -f "$COMPOSE_FILE" logs "$SERVICE_NAME"
        exit 1
    fi
}

# Development deployment
deploy_dev() {
    log_info "Deploying development environment..."
    docker-compose -f "$COMPOSE_FILE" --profile dev up -d
    
    log_info "Development server will be available at http://localhost:5001"
}

# Production deployment with Nginx
deploy_production() {
    log_info "Deploying production environment with Nginx..."
    
    # Check if SSL certificates exist
    if [ ! -f "deploy/ssl/cert.pem" ] || [ ! -f "deploy/ssl/key.pem" ]; then
        log_warn "SSL certificates not found. HTTPS will not be available."
        log_warn "Place your SSL certificates in deploy/ssl/ directory:"
        log_warn "  - deploy/ssl/cert.pem"
        log_warn "  - deploy/ssl/key.pem"
    fi
    
    docker-compose -f "$COMPOSE_FILE" --profile production up -d
    
    log_info "Production server will be available at http://localhost"
    if [ -f "deploy/ssl/cert.pem" ]; then
        log_info "HTTPS will be available at https://localhost"
    fi
}

# Stop services
stop() {
    log_info "Stopping services..."
    docker-compose -f "$COMPOSE_FILE" down
    log_info "Services stopped"
}

# Clean up
cleanup() {
    log_info "Cleaning up..."
    docker-compose -f "$COMPOSE_FILE" down -v --rmi all
    docker system prune -f
    log_info "Cleanup completed"
}

# Show logs
show_logs() {
    docker-compose -f "$COMPOSE_FILE" logs -f "$SERVICE_NAME"
}

# Show status
show_status() {
    log_info "Service Status:"
    docker-compose -f "$COMPOSE_FILE" ps
    
    log_info "Health Check:"
    if curl -f http://localhost:5000/api/v1/health 2>/dev/null; then
        log_info "✅ API is healthy"
    else
        log_error "❌ API is not responding"
    fi
}

# Main script
case "$1" in
    "deploy")
        check_docker
        create_directories
        backup_data
        deploy
        log_info "🎉 Deployment completed successfully!"
        log_info "API is available at http://localhost:5000"
        ;;
    "dev")
        check_docker
        create_directories
        deploy_dev
        log_info "🎉 Development deployment completed!"
        ;;
    "production")
        check_docker
        create_directories
        backup_data
        deploy_production
        log_info "🎉 Production deployment completed!"
        ;;
    "stop")
        stop
        ;;
    "cleanup")
        cleanup
        ;;
    "logs")
        show_logs
        ;;
    "status")
        show_status
        ;;
    "restart")
        stop
        sleep 5
        check_docker
        deploy
        log_info "🎉 Restart completed!"
        ;;
    *)
        echo "Usage: $0 {deploy|dev|production|stop|cleanup|logs|status|restart}"
        echo ""
        echo "Commands:"
        echo "  deploy     - Deploy standard environment"
        echo "  dev        - Deploy development environment"
        echo "  production - Deploy production environment with Nginx"
        echo "  stop       - Stop all services"
        echo "  cleanup    - Stop services and remove containers/images"
        echo "  logs       - Show service logs"
        echo "  status     - Show service status"
        echo "  restart    - Restart services"
        exit 1
        ;;
esac

