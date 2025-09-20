#!/usr/bin/env python3
"""
Basic functionality test for the AI/ML workshop code.
This script tests the core functionality without requiring all dependencies.
"""

import sys
import traceback

def test_imports():
    """Test basic imports that should be available."""
    print("Testing basic imports...")
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ Pandas imported successfully")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality of core libraries."""
    print("\nTesting basic functionality...")
    
    try:
        import numpy as np
        import pandas as pd
        
        # Test NumPy
        arr = np.array([1, 2, 3, 4, 5])
        mean_val = np.mean(arr)
        print(f"✓ NumPy basic operations work (mean: {mean_val})")
        
        # Test Pandas
        df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
        df_sum = df.sum().sum()
        print(f"✓ Pandas basic operations work (sum: {df_sum})")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False

def test_optional_imports():
    """Test optional imports that may not be available."""
    print("\nTesting optional imports...")
    
    optional_modules = [
        ('seaborn', 'sns'),
        ('sklearn', 'sklearn'),
        ('lime', 'lime'),
        ('shap', 'shap'),
        ('plotly', 'plotly')
    ]
    
    available_modules = []
    
    for module_name, import_name in optional_modules:
        try:
            __import__(import_name)
            print(f"✓ {module_name} is available")
            available_modules.append(module_name)
        except ImportError:
            print(f"⚠ {module_name} is not available (optional)")
    
    return available_modules

def main():
    """Main test function."""
    print("AI/ML Workshop Code - Basic Functionality Test")
    print("=" * 50)
    
    # Test basic imports
    if not test_imports():
        print("\n❌ Basic imports failed. Please install required packages:")
        print("pip install numpy pandas matplotlib")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality test failed.")
        return False
    
    # Test optional imports
    available_modules = test_optional_imports()
    
    print("\n" + "=" * 50)
    print("✅ Basic functionality test completed successfully!")
    print(f"Available optional modules: {', '.join(available_modules) if available_modules else 'None'}")
    
    if not available_modules:
        print("\n💡 To run all examples, install additional packages:")
        print("pip install -r requirements.txt")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        traceback.print_exc()
        sys.exit(1)
