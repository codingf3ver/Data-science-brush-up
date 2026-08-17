#!/bin/bash

# Face Verification App Quick Start Script

set -e

echo "=================================================="
echo "  Face Verification App - Quick Start"
echo "=================================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
if [ ! -f "venv/installed.flag" ]; then
    echo "📥 Installing dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    touch venv/installed.flag
else
    echo "✓ Dependencies already installed"
fi

# Check for .env file
if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env file not found!"
    echo "📝 Creating .env from .env.example..."
    cp .env.example .env
    echo ""
    echo "❗ IMPORTANT: Please edit .env file with your AWS credentials"
    echo "   Then run this script again."
    echo ""
    exit 1
fi

# Check if migrations exist
if [ ! -d "verification/migrations" ] || [ ! -f "db.sqlite3" ]; then
    echo "🗄️  Running database migrations..."
    python manage.py makemigrations
    python manage.py migrate
fi

# Check if superuser exists
echo ""
echo "🔐 Admin User Setup"
python manage.py shell -c "from django.contrib.auth.models import User; print('Admin exists:', User.objects.filter(is_superuser=True).exists())" 2>/dev/null || true

read -p "Create admin user? (y/n): " create_admin
if [ "$create_admin" = "y" ]; then
    python manage.py createsuperuser
fi

# Setup AWS resources
echo ""
read -p "🌩️  Setup AWS resources (Rekognition collection and S3 bucket)? (y/n): " setup_aws
if [ "$setup_aws" = "y" ]; then
    python manage.py setup_aws
fi

# Start server
echo ""
echo "=================================================="
echo "  🚀 Starting Development Server"
echo "=================================================="
echo ""
echo "  Application: http://localhost:8000"
echo "  Admin Panel: http://localhost:8000/admin"
echo "  API Root:    http://localhost:8000/api/"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python manage.py runserver
