#!/usr/bin/env python3
"""
Climate Change Modeling Project - Setup Script

This script helps set up the environment and checks dependencies.
"""

import os
import sys
import subprocess
import pkg_resources
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required.")
        print(f"Current version: {sys.version}")
        return False
    else:
        print(f"✅ Python version: {sys.version.split()[0]}")
        return True

def check_pip():
    """Check if pip is available"""
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], 
                      capture_output=True, check=True)
        print("✅ pip is available")
        return True
    except subprocess.CalledProcessError:
        print("❌ pip is not available")
        return False

def install_requirements():
    """Install required packages"""
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    if not requirements_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    try:
        print("📦 Installing requirements...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements_file)], 
                      check=True)
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def check_installed_packages():
    """Check if key packages are installed"""
    required_packages = [
        "pandas", "numpy", "scikit-learn", "xgboost", 
        "matplotlib", "seaborn", "plotly", "flask", "jupyter"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            pkg_resources.get_distribution(package)
            print(f"✅ {package}")
        except pkg_resources.DistributionNotFound:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    return len(missing_packages) == 0

def create_directories():
    """Create necessary directories"""
    directories = ["data", "models", "src", "docs"]
    base_path = Path(__file__).parent
    
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(exist_ok=True)
        print(f"✅ Directory created/verified: {directory}/")

def check_dataset():
    """Check if dataset is available"""
    data_path = Path(__file__).parent / "data" / "climate_nana.csv"
    
    if data_path.exists():
        print(f"✅ Dataset found: {data_path}")
        return True
    else:
        print(f"⚠️  Dataset not found: {data_path}")
        print("   Please place your climate_nana.csv file in the data/ directory")
        print("   The notebook will create sample data if no dataset is found")
        return False

def main():
    """Main setup function"""
    print("🌍 Climate Change Modeling Project Setup")
    print("=" * 50)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Check pip
    if not check_pip():
        success = False
        return
    
    # Create directories
    print("\n📁 Setting up directories...")
    create_directories()
    
    # Install requirements
    print("\n📦 Checking/Installing dependencies...")
    if "--install" in sys.argv or "--force-install" in sys.argv:
        if not install_requirements():
            success = False
    
    # Check packages
    print("\n🔍 Checking installed packages...")
    if not check_installed_packages():
        print("\n💡 Some packages are missing. Run with --install to install them:")
        print(f"   python {sys.argv[0]} --install")
        success = False
    
    # Check dataset
    print("\n📊 Checking dataset...")
    check_dataset()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Place your climate_nana.csv file in the data/ directory")
        print("2. Start Jupyter Notebook: jupyter notebook")
        print("3. Open notebooks/climate_modeling_analysis.ipynb")
        print("4. Run all cells to train models")
        print("5. Start the web app: cd webapp && python app.py")
    else:
        print("❌ Setup completed with issues. Please resolve the errors above.")
    
    print("\n📚 For more information, see README.md")

if __name__ == "__main__":
    main()
