#!/usr/bin/env python3
"""
Frontend startup script for ML Made Easy
"""

import subprocess
import sys
import os
import time
import requests
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import streamlit
        import pandas
        import numpy
        import plotly
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def check_backend():
    """Check if backend is running"""
    try:
        response = requests.get("http://localhost:5000/api/health", timeout=2)
        if response.status_code == 200:
            print("✅ Backend is running")
            return True
        else:
            print("⚠️  Backend is not responding properly")
            return False
    except requests.exceptions.ConnectionError:
        print("⚠️  Backend is not running. Please start it first with: python start_backend.py")
        return False
    except Exception as e:
        print(f"⚠️  Error checking backend: {e}")
        return False

def start_frontend():
    """Start the Streamlit frontend"""
    print("🎨 Starting ML Made Easy Frontend...")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check backend
    if not check_backend():
        print("\n💡 Tip: Start the backend in another terminal with: python start_backend.py")
        print("   The frontend will still work, but some features may be limited.\n")
    
    # Change to frontend directory
    frontend_dir = Path(__file__).parent / "frontend"
    os.chdir(frontend_dir)
    
    print(f"📁 Working directory: {os.getcwd()}")
    print("🌐 Starting Streamlit app on http://localhost:8501")
    print("🎨 Beautiful dark theme loaded!")
    print("\n" + "=" * 50)
    print("Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        # Start Streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "main.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], check=True)
    except KeyboardInterrupt:
        print("\n\n🛑 Frontend server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error starting frontend: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    start_frontend()