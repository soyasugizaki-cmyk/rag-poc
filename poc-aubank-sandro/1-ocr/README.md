This script extracts all text from a PDF file using the OCR component from `tlanp-nova`.
To run it, follow these steps:

1. Move this folder into `tlanp-nova/tools/core/ocr-mcp-server/src/`.
2. Run `gcloud auth application-default login`.
3. Copy the credentials: `cp ~/.config/gcloud/application_default_credentials.json tlanp-nova/tools/core/ocr-mcp-server/credentials.json`.
4. Set the required GCP project values in the `tlanp-nova/.env` file.
5. Execute `uv run python /path/to/this/folder/main.py input.pdf output.json`.
