#!/usr/bin/env python3
"""
PPT to OCR JSON Converter
Converts PowerPoint files to OCR JSON analysis results.

Usage:
    python main.py <ppt_file_path> [output_json_path]

Process Flow:
    PPT -> PDF -> Images -> OCR Analysis -> JSON Output
"""

import sys
import os
import json
import logging
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional
from uuid import uuid4
import traceback
from dotenv import load_dotenv
load_dotenv(verbose=True)

# Add src to Python path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from domain.ocr.pdf_processor import PDFProcessor
from domain.ocr.image_analyzer import ImageAnalyzer
from domain.ocr.models import OCRDocument, OCRPage, OCRResults, OCRSchema
from infra.persistence import ocr_schema_persistence_db


import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
logger.addHandler(console_handler)

class PPTToOCRConverter:
    """Converts PPT files to OCR JSON results."""
    
    def __init__(self):
        """Initialize the converter."""
        self.pdf_processor = PDFProcessor()
        self.image_analyzer = ImageAnalyzer(enable_validation=True)
        
        # Check LibreOffice availability
        # self._check_libreoffice()
    
    def _check_libreoffice(self) -> None:
        """Check if LibreOffice is available for PPT to PDF conversion."""
        try:
            result = subprocess.run(['soffice', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                logger.info(f"LibreOffice available: {result.stdout.strip()}")
            else:
                raise subprocess.SubprocessError("LibreOffice not available")
        except (subprocess.SubprocessError, FileNotFoundError, subprocess.TimeoutExpired):
            logger.error("LibreOffice not found. Please install LibreOffice for PPT conversion.")
            sys.exit(1)
    
    def convert_ppt_to_pdf(self, ppt_path: Path, output_dir: Path) -> Path:
        """
        Convert PPT file to PDF using LibreOffice.
        
        Args:
            ppt_path: Path to the PPT file
            output_dir: Directory to save the converted PDF
            
        Returns:
            Path to the converted PDF file
            
        Raises:
            ValueError: If conversion fails
        """
        if not ppt_path.exists():
            raise FileNotFoundError(f"PPT file not found: {ppt_path}")
        
        logger.info(f"Converting PPT to PDF: {ppt_path}")
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Use LibreOffice in headless mode to convert PPT to PDF
            # soffice --headless --convert-to pdf:impress_pdf_Export src/test_ocr_ppt/test.pptx --outdir src/test_ocr_ppt/
            cmd = [
                'soffice',
                '--headless',
                '--convert-to', 'pdf:impress_pdf_Export',
                str(ppt_path),
                '--outdir', str(output_dir)
            ]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=60,  # 60 second timeout
                check=True
            )
            
            # Calculate expected PDF filename
            pdf_filename = ppt_path.stem + '.pdf'
            pdf_path = output_dir / pdf_filename
            
            if not pdf_path.exists():
                raise ValueError(f"PDF conversion failed - output file not found: {pdf_path}")
            
            logger.info(f"Successfully converted PPT to PDF: {pdf_path}")
            return pdf_path
            
        except subprocess.TimeoutExpired:
            raise ValueError("PPT to PDF conversion timed out")
        except subprocess.CalledProcessError as e:
            logger.error(f"LibreOffice conversion failed: {e.stderr}")
            raise ValueError(f"PPT to PDF conversion failed: {e.stderr}")
        except Exception as e:
            logger.error(f"Unexpected error during PPT conversion: {e}")
            raise ValueError(f"PPT to PDF conversion failed: {str(e)}")
    
    def get_default_schema(self) -> Dict[str, Any]:
        """
        Get default OCR schema. If database is available, use it; otherwise use fallback.
        
        Returns:
            Default OCR schema definition
        """
        try:
            # Try to get from database
            schema_record = ocr_schema_persistence_db.get_default_schema()
            if schema_record:
                logger.info(f"Using database default schema: {schema_record.schema_name}")
                return schema_record.schema_definition
        except Exception as e:
            logger.warning(f"Database not available, using fallback schema: {e}")
        
        # Fallback schema for standalone operation
        fallback_schema = {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Main title or heading of the page"
                },
                "content": {
                    "type": "string", 
                    "description": "Main text content of the page"
                },
                "bullet_points": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of bullet points or key items"
                },
                "numbers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Any numbers or numeric data found"
                },
                "metadata": {
                    "type": "object",
                    "properties": {
                        "slide_number": {"type": "integer"},
                        "has_images": {"type": "boolean"},
                        "text_regions": {"type": "integer"}
                    }
                }
            },
            "required": ["title", "content"]
        }
        
        logger.info("Using fallback OCR schema")
        return fallback_schema
    
    def process_ppt_file(self, ppt_path: Path, output_json_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Process PPT file and convert to OCR JSON results.
        
        Args:
            ppt_path: Path to the PPT file
            output_json_path: Optional path for output JSON file
            
        Returns:
            Dictionary containing OCR analysis results
        """
        #logger.info(f"Starting PPT OCR processing: {ppt_path}")
        logger.info(f"Starting PDF OCR processing: {ppt_path}")
        # Create temporary directory for intermediate files
        with tempfile.TemporaryDirectory(prefix="ppt_ocr_") as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            logger.info(f"Using temp directory: {temp_dir}")
            
            try:
                # Step 1: Convert PPT to PDF
                #pdf_path = self.convert_ppt_to_pdf(ppt_path, temp_dir)
                pdf_path = ppt_path
                
                # Step 2: Extract PDF metadata
                pdf_metadata = self.pdf_processor.extract_pdf_metadata(pdf_path)
                logger.info(f"PDF metadata: {pdf_metadata['page_count']} pages")
                
                # Step 3: Convert PDF to images
                image_paths, _ = self.pdf_processor.convert_to_images(
                    pdf_path=pdf_path,
                    output_dir=temp_dir / "images",
                    dpi=150,
                    transform_configs=[]
                )
                logger.info(f"Generated {len(image_paths)} images from PDF")
                
                # Step 4: Get OCR schema
                ocr_schema = self.get_default_schema()
                
                # Step 5: Process each image with OCR
                ocr_results = []
                for i, image_path in enumerate(image_paths):
                    page_number = i + 1
                    logger.info(f"Processing page {page_number}/{len(image_paths)}: {image_path}")
                    
                    try:
                        # Perform OCR analysis
                        analysis_result, is_valid = self.image_analyzer.analyze_with_schema(
                            image_path=image_path,
                            schema=ocr_schema,
                            schema_name="default"
                        )
                        
                        # Extract raw text
                        if is_valid:
                            raw_text = self.image_analyzer.extract_text_from_result(analysis_result)
                        else:
                            if "error_message" in analysis_result:
                                raw_text = f"VALIDATION ERROR: {analysis_result['error_message']}"
                                if "validation_details" in analysis_result:
                                    raw_text += "\n" + "\n".join(analysis_result["validation_details"])
                            else:
                                raw_text = f"ERROR: {analysis_result.get('error', 'Unknown error')}"
                        
                        # Store page results
                        page_result = {
                            "page_number": page_number,
                            "image_path": str(image_path),
                            "validation_status": "passed" if is_valid else "failed",
                            "raw_text": raw_text,
                            "structured_content": analysis_result,
                            "processing_metadata": {
                                "schema_name": "default",
                                "validation_enabled": True,
                                "image_size": {
                                    "width": 0,  # Could extract from PIL if needed
                                    "height": 0
                                }
                            }
                        }
                        
                        ocr_results.append(page_result)
                        logger.info(f"Page {page_number} processed successfully (valid: {is_valid})")
                        
                    except Exception as e:
                        logger.error(f"Error processing page {page_number}: {e}")
                        # Add error result
                        error_result = {
                            "page_number": page_number,
                            "image_path": str(image_path),
                            "validation_status": "error",
                            "raw_text": f"PROCESSING ERROR: {str(e)}",
                            "structured_content": {"error": str(e)},
                            "processing_metadata": {
                                "schema_name": "default",
                                "validation_enabled": True,
                                "error_details": str(e)
                            }
                        }
                        ocr_results.append(error_result)
                
                # Step 6: Compile final results
                final_results = {
                    "document_info": {
                        "source_file": str(ppt_path),
                        "document_name": ppt_path.name,
                        "document_type": "ppt",
                        "total_pages": len(image_paths),
                        "processed_pages": len(ocr_results),
                        "pdf_metadata": pdf_metadata
                    },
                    "processing_summary": {
                        "successful_pages": len([r for r in ocr_results if r["validation_status"] == "passed"]),
                        "failed_pages": len([r for r in ocr_results if r["validation_status"] == "failed"]),
                        "error_pages": len([r for r in ocr_results if r["validation_status"] == "error"]),
                        "schema_used": "default"
                    },
                    "page_results": ocr_results,
                    "schema_definition": ocr_schema
                }
                
                # Step 7: Save to JSON file if specified
                if output_json_path:
                    output_json_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(output_json_path, 'w', encoding='utf-8') as f:
                        json.dump(final_results, f, ensure_ascii=False, indent=2)
                    logger.info(f"Results saved to: {output_json_path}")
                
                logger.info(f"PPT OCR processing completed: {final_results['processing_summary']}")
                return final_results
                
            except Exception as e:
                logger.error(f"Error during PPT processing: {e}")
                logger.error(traceback.format_exc())
                raise


def main():
    """Main entry point for the PPT OCR converter."""
    if len(sys.argv) < 2:
        print("Usage: python main.py <ppt_file_path> [output_json_path]")
        print("Example: python main.py presentation.pdf output.json")
        sys.exit(1)
    
    # Parse command line arguments
    ppt_path = Path(sys.argv[1])
    output_json_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    
    # Validate input file
    if not ppt_path.exists():
        logger.error(f"PPT file not found: {ppt_path}")
        sys.exit(1)
    
    # Check file extension
    #valid_extensions = {'.ppt', '.pptx', '.odp'}
    #if ppt_path.suffix.lower() not in valid_extensions:
    #    logger.error(f"Unsupported file type: {ppt_path.suffix}. Supported: {valid_extensions}")
    #    sys.exit(1)
    
    # Set default output path if not provided
    if not output_json_path:
        output_json_path = ppt_path.parent / f"{ppt_path.stem}_ocr_results.json"
    
    try:
        # Initialize converter and process file
        converter = PPTToOCRConverter()
        results = converter.process_ppt_file(ppt_path, output_json_path)
        
        # Print summary
        summary = results['processing_summary']
        print(f"\n{'='*60}")
        print(f"PPT OCR Processing Complete!")
        print(f"{'='*60}")
        print(f"Source File: {ppt_path}")
        print(f"Output File: {output_json_path}")
        print(f"Total Pages: {results['document_info']['total_pages']}")
        print(f"Successful: {summary['successful_pages']}")
        print(f"Failed: {summary['failed_pages']}")
        print(f"Errors: {summary['error_pages']}")
        print(f"Schema: {summary['schema_used']}")
        print(f"{'='*60}")
        
        # Show sample results from first page
        if results['page_results']:
            first_page = results['page_results'][0]
            print(f"\nSample from Page 1:")
            print(f"Status: {first_page['validation_status']}")
            if first_page['raw_text']:
                preview_text = first_page['raw_text'][:200]
                if len(first_page['raw_text']) > 200:
                    preview_text += "..."
                print(f"Text Preview: {preview_text}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    logger.info(f"main entry")
    sys.exit(main())

