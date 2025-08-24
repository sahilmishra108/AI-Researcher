#!/usr/bin/env python3
"""
Test script for AI Researcher project.
This script tests the basic functionality of all components.
"""

import os
import sys
from pathlib import Path

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from arxiv_tool import arxiv_search
        print("✓ arxiv_tool imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import arxiv_tool: {e}")
        return False
    
    try:
        from read_pdf import read_pdf
        print("✓ read_pdf imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import read_pdf: {e}")
        return False
    
    try:
        from write_pdf import render_latex_pdf
        print("✓ write_pdf imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import write_pdf: {e}")
        return False
    
    try:
        from ai_researcher_2 import graph, config
        print("✓ ai_researcher_2 imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import ai_researcher_2: {e}")
        return False
    
    return True

def test_environment():
    """Test environment setup."""
    print("\nTesting environment...")
    
    # Check for .env file
    env_file = Path(".env")
    if env_file.exists():
        print("✓ .env file exists")
    else:
        print("⚠ .env file not found (you'll need to create one with GOOGLE_API_KEY)")
    
    # Check for tectonic
    import shutil
    if shutil.which("tectonic"):
        print("✓ tectonic is installed")
    else:
        print("⚠ tectonic not found (needed for PDF generation)")
    
    # Check Python version
    if sys.version_info >= (3, 12):
        print(f"✓ Python version {sys.version_info.major}.{sys.version_info.minor} is compatible")
    else:
        print(f"✗ Python version {sys.version_info.major}.{sys.version_info.minor} is too old (need 3.12+)")
        return False
    
    return True

def test_arxiv_search():
    """Test arXiv search functionality."""
    print("\nTesting arXiv search...")
    
    try:
        from arxiv_tool import arxiv_search
        # Test with a simple query
        result = arxiv_search("machine learning")
        if result and "entries" in result:
            print(f"✓ arXiv search returned {len(result['entries'])} results")
            return True
        else:
            print("✗ arXiv search returned unexpected format")
            return False
    except Exception as e:
        print(f"✗ arXiv search failed: {e}")
        return False

def main():
    """Run all tests."""
    print("AI Researcher Project Test Suite")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_environment,
        test_arxiv_search,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 40)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Your project is ready to use.")
        print("\nNext steps:")
        print("1. Create a .env file with your GOOGLE_API_KEY")
        print("2. Run: streamlit run frontend.py")
        print("3. Or run: python ai_researcher_2.py")
    else:
        print("⚠ Some tests failed. Please fix the issues above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
