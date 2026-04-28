import os
import re
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain.tools import tool

# Load environment variables from .env
load_dotenv(override=True)

# Configure Tesseract path for Windows (Update this path if Tesseract is installed elsewhere)
if os.name == 'nt':
    tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if os.path.exists(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    else:
        print("Warning: Tesseract executable not found at default path. Please update L2.py with the correct path.")

# ---------------------------------------------------------
# 2. Create OCR Tool
# ---------------------------------------------------------

@tool
def ocr_read_document(image_path: str) -> str:
    """Reads an image from the given path and returns extracted text using OCR."""
    try:
        text = pytesseract.image_to_string(Image.open(image_path))
        return text
    except Exception as e:
        return f"Error reading image: {e}"

# ---------------------------------------------------------
# 2.1 Use OCR to Parse a Sample Document
# ---------------------------------------------------------

def process_invoice_regex():
    print("\n--- Processing invoice.png with Regex ---")
    image_path = 'invoice.png'
    ocr_text = ocr_read_document.invoke({"image_path": image_path})
    print("Raw OCR Output:\n----------------\n", ocr_text)

    # 2.2 Use Regex to Extract Information
    tax_match = re.search(r'Tax\s*\$?([0-9.,]+)', ocr_text)
    total_match = re.search(r'Total\s*\$?([0-9.,]+)', ocr_text)

    if tax_match:
        print("Tax found by regex:", tax_match.group(1))
    else:
        print("Tax not found by regex.")

    if total_match:
        print("Total found by regex:", total_match.group(1))
    else:
        print("Total not found by regex.")
    
    return ocr_text

# ---------------------------------------------------------
# 3. Create the Agent
# ---------------------------------------------------------

def setup_agent():
    tools = [ocr_read_document]

    # Use local LiteLLM endpoint with Gemma 2-9b
    llm = ChatOpenAI(
        model="gemma2-9b",
        api_key="sk-A2PqYnyEcNmuRSMQerWgiDIs",
        base_url="http://localhost:7072/v1",
        temperature=0
    )

    # Create agent with the new API
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful assistant that extracts information from documents. Use the OCR tool to read the image, then provide the tax and total from the extracted text."
    )
    return agent

# ---------------------------------------------------------
# 4. Run the Agent tasks
# ---------------------------------------------------------

def run_agent_tasks(agent):
    # Task 1: Invoice Processing
    print("\n--- Running Agent on invoice.png ---")
    task_invoice = "Please process the document at 'invoice.png' using the OCR tool and extract the tax and total information."
    
    try:
        # Use streaming to get the response
        for chunk in agent.stream({"messages": [{"role": "user", "content": task_invoice}]}, stream_mode="updates"):
            print(chunk)
    except Exception as e:
        print(f"Error: {e}")

    # Task 2: Complex Table
    # print("\n--- Running Agent on table.png ---")
    # task_table = """
    #     Extract the Training Cost (FLOPs) for EN-DE for ALL methods from the table.png 
    #     using the OCR tool.
    #     Return as a list with model name and its training cost.
    # """
    # response_table = agent_executor.invoke({"input": task_table})
    # print("Table Result:", response_table["output"])

    # Task 3: Handwriting
    # print("\n--- Running Agent on fill_in_the_blanks.jpg ---")
    # task_handwriting = """
    #     Please process the document at 'fill_in_the_blanks.jpg' using ocr 
    #     and extract the following information in JSON format:
    #     - `student name`
    #     - `student answer to all the ten questions`
    # """
    # response_hw = agent_executor.invoke({"input": task_handwriting})
    # print("Handwriting Result:", response_hw["output"])

    # Task 4: Low-Quality Receipt
    # print("\n--- Running Agent on receipt.jpg ---")
    # task_receipt = """
    #     Please process the document at 'receipt.jpg' and evaluate the correctness 
    #     of the total.
    # """
    # response_receipt = agent_executor.invoke({"input": task_receipt})
    # print("Receipt Result:", response_receipt["output"])

if __name__ == "__main__":
    try:
        # Step 1: Simple Regex extraction
        process_invoice_regex()
        
        # Step 2: Agent setup and execution
        agent = setup_agent()
        run_agent_tasks(agent)
        
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure all required images are in the directory.")
    except Exception as e:
        print(f"An error occurred: {e}")