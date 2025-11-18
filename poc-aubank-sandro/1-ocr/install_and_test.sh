#!/bin/bash

# PPT to OCR Converter - Installation and Test Script
# This script installs dependencies and runs a test conversion

set -e  # Exit on any error

echo "========================================"
echo "PPT to OCR Converter Setup"
echo "========================================"

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Script directory: $SCRIPT_DIR"
echo "Project root: $PROJECT_ROOT"
echo ""

# Check if we're in the right directory
if [ ! -f "$PROJECT_ROOT/pyproject.toml" ]; then
    echo "ERROR: pyproject.toml not found. Make sure you're running this from the correct directory."
    exit 1
fi

cd "$PROJECT_ROOT"
echo "Changed to project directory: $(pwd)"
echo ""

# Step 1: Check system requirements
echo "1. Checking system requirements..."
echo "----------------------------------------"

# Check Python version
python_version=$(python3 --version 2>/dev/null || echo "not found")
echo "Python: $python_version"

if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is required but not found"
    exit 1
fi

# Check uv
if ! command -v uv &> /dev/null; then
    echo "ERROR: uv is required but not found"
    echo "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
echo "uv: $(uv --version)"

# Check LibreOffice
if command -v libreoffice &> /dev/null; then
    libreoffice_version=$(libreoffice --version 2>/dev/null | head -n1)
    echo "LibreOffice: $libreoffice_version"
else
    echo "WARNING: LibreOffice not found - PPT conversion will fail"
    echo "Install LibreOffice:"
    echo "  macOS: brew install libreoffice"
    echo "  Ubuntu: sudo apt-get install libreoffice"
    echo "  CentOS: sudo yum install libreoffice"
    echo ""
    echo "Continue anyway? (y/N)"
    read -r continue_without_libreoffice
    if [ "$continue_without_libreoffice" != "y" ] && [ "$continue_without_libreoffice" != "Y" ]; then
        echo "Exiting. Please install LibreOffice and try again."
        exit 1
    fi
fi

echo ""

# Step 2: Install dependencies
echo "2. Installing Python dependencies..."
echo "----------------------------------------"

# Sync dependencies with uv
uv sync

# Add python-pptx for creating test files
uv add python-pptx

echo "Dependencies installed successfully"
echo ""

# Step 3: Run basic import test
echo "3. Testing basic imports..."
echo "----------------------------------------"

uv run python3 -c "
import sys
sys.path.insert(0, 'src')
try:
    from test_ocr_ppt.main import PPTToOCRConverter
    print('✓ Main converter import successful')
except ImportError as e:
    print(f'✗ Import error: {e}')
    sys.exit(1)

try:
    from domain.ocr.pdf_processor import PDFProcessor
    print('✓ PDF processor import successful')
except ImportError as e:
    print(f'✗ PDF processor import error: {e}')
    sys.exit(1)

try:
    from domain.ocr.image_analyzer import ImageAnalyzer
    print('✓ Image analyzer import successful')
except ImportError as e:
    print(f'✗ Image analyzer import error: {e}')
    sys.exit(1)

print('All imports successful!')
"

echo ""

# Step 4: Run test conversion
echo "4. Running test conversion..."
echo "----------------------------------------"

# Run the test script
echo "Creating sample PPT and testing conversion..."
uv run python3 src/test_ocr_ppt/test_converter.py

echo ""

# Step 5: Provide usage examples
echo "5. Usage Examples"
echo "----------------------------------------"

echo "The PPT to OCR converter is now ready to use!"
echo ""
echo "Basic usage:"
echo "  uv run src/test_ocr_ppt/main.py presentation.pptx"
echo "  uv run src/test_ocr_ppt/main.py presentation.pptx output.json"
echo ""
echo "Using Python directly:"
echo "  cd $PROJECT_ROOT"
echo "  python src/test_ocr_ppt/main.py presentation.pptx output.json"
echo ""

# Step 6: Environment setup recommendations
echo "6. Environment Configuration (Optional)"
echo "----------------------------------------"

echo "For Google Cloud Vision API (better OCR quality):"
echo "  export GOOGLE_APPLICATION_CREDENTIALS='path/to/credentials.json'"
echo ""
echo "For debug logging:"
echo "  export LOG_LEVEL=DEBUG"
echo ""

echo "Setup complete! 🎉"
echo ""
echo "Next steps:"
echo "  1. Place your .pptx files in the project directory"
echo "  2. Run: uv run src/test_ocr_ppt/main.py your_presentation.pptx"
echo "  3. Check the generated JSON output"

