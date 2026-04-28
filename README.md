# OCR Invoice Extraction

This project extracts key information (tax and total) from invoice images using OCR and a local LLM (Gemma 2-9b via LiteLLM).

## Features
- Extracts text from images using Tesseract OCR
- Uses regex and LLM for robust extraction of tax and total
- Supports local LLMs via OpenAI-compatible API (LiteLLM)

## Requirements
- Python 3.8+
- Tesseract OCR installed (and path set if on Windows)
- Local LiteLLM server running Gemma 2-9b (or compatible model)
- API key for LiteLLM (set in code or via environment)

## Setup
1. Clone this repo and enter the directory:
   ```bash
   git clone https://github.com/Thee-Unruly/Agentic_OCR
   cd OCR
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install Tesseract OCR:
   - Windows: [Download here](https://github.com/tesseract-ocr/tesseract)
   - Linux: `sudo apt install tesseract-ocr`
4. Start your LiteLLM server with Gemma 2-9b model.
5. Set your API key in the code or via `.env` file.
6. Place your invoice image as `invoice.png` in the project directory.

## Usage
Run the main script:
```bash
python L2_simple.py
```

## Output
- Raw OCR text
- Regex extraction results
- LLM JSON extraction (tax and total)

## Example
```
LLM Analysis:
{
  "tax": 9.08,
  "total": 154.06
}
```

## Customization
- To use a different image, change the filename in `L2_simple.py`.
- To extract other fields, modify the prompt in the script.

## License
MIT
