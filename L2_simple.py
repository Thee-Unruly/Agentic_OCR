import os
import re
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

if os.name == 'nt':
    tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if os.path.exists(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path

def ocr_extract(image_path):
    """Extract text from image using OCR"""
    try:
        text = pytesseract.image_to_string(Image.open(image_path))
        return text
    except Exception as e:
        return f"Error reading image: {e}"

def analyze_invoice(image_path):
    """Extract invoice information using OCR + LLM"""
    print(f"\n--- Processing {image_path} ---")
    
    # Step 1: Extract text using OCR
    ocr_text = ocr_extract(image_path)
    print("Raw OCR Output:\n", ocr_text[:500], "...\n")
    
    # Step 2: Extract with regex
    tax_match = re.search(r'Tax\s*\$?([0-9.,]+)', ocr_text)
    total_match = re.search(r'TOTAL\s*\$?([0-9.,]+)', ocr_text, re.IGNORECASE)
    
    print("Regex Results:")
    print(f"  Tax: {tax_match.group(1) if tax_match else 'Not found'}")
    print(f"  Total: {total_match.group(1) if total_match else 'Not found'}")
    
    # Step 3: Use LLM for analysis
    print("\nLLM Analysis:")
    llm = ChatOpenAI(
        model="gemma2-9b",
        api_key="sk-A2PqYnyEcNmuRSMQerWgiDIs",
        base_url="http://localhost:7072/v1",
        temperature=0
    )
    
    prompt = f"""Extract the TAX AMOUNT and TOTAL AMOUNT from this invoice text. 
Return ONLY a JSON object with "tax" and "total" keys.

Invoice text:
{ocr_text}

JSON response:"""
    
    response = llm.invoke(prompt)
    print(response.content)

if __name__ == "__main__":
    analyze_invoice("invoice.png")
