#!/usr/bin/env python3
"""
Run the Streamlit GUI for the EDA Pipeline Manager
"""

import subprocess
import sys
import os

def main():
    """Launch the Streamlit GUI"""
    try:
        # Check if streamlit is installed
        subprocess.run([sys.executable, "-c", "import streamlit"], check=True)
        
        # Launch streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
        
    except subprocess.CalledProcessError:
        print("Error: Streamlit is not installed. Please run:")
        print("pip install -r requirements.txt")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nShutting down GUI...")
        sys.exit(0)

if __name__ == "__main__":
    main()
