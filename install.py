"""
Date: 2024-12-19
Goal: Installation and dependency verification script
"""

import subprocess
import sys
from pathlib import Path


def check_package(package_name: str) -> bool:
    """Check if a package is installed."""
    try:
        __import__(package_name.replace("-", "_"))
        return True
    except ImportError:
        return False


def install_requirements() -> None:
    """Install dependencies from requirements.txt."""
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    if not requirements_file.exists():
        print(f"❌ requirements.txt file not found: {requirements_file}")
        return
    
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print("✅ Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Installation error: {e}")
        sys.exit(1)


def verify_imports() -> None:
    """Verify that all critical imports work."""
    print("\n🔍 Verifying imports...")
    
    imports_to_check = [
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
        ("langchain_community", "document_loaders"),
        ("langchain_community", "embeddings"),
        ("langchain_core", "documents"),
        ("langchain_chroma", "Chroma"),
        ("langchain_openai", "ChatOpenAI"),
        ("langchain_ollama", "ChatOllama"),
        ("streamlit", None),
        ("chromadb", None),
        ("sentence_transformers", None),
    ]
    
    failed = []
    for module, attr in imports_to_check:
        try:
            mod = __import__(module, fromlist=[attr] if attr else [])
            if attr:
                getattr(mod, attr)
            print(f"  ✅ {module}" + (f".{attr}" if attr else ""))
        except (ImportError, AttributeError) as e:
            print(f"  ❌ {module}" + (f".{attr}" if attr else "") + f" - {e}")
            failed.append((module, attr))
    
    if failed:
        print(f"\n❌ {len(failed)} import(s) failed")
        print("Try installing dependencies: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All imports are correct!")
        return True


def main() -> None:
    """Main function."""
    print("=" * 60)
    print("Installation and Verification - Vector Search")
    print("=" * 60)
    
    # Check Python version
    if sys.version_info < (3, 11):
        print(f"⚠️  Python {sys.version_info.major}.{sys.version_info.minor} detected")
        print("   Python 3.11+ is recommended")
    else:
        print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Install dependencies
    install_requirements()
    
    # Verify imports
    success = verify_imports()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ Installation completed successfully!")
        print("\nTo run the application:")
        print("  streamlit run app.py")
    else:
        print("❌ Some dependencies are missing")
        print("Try: pip install -r requirements.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
