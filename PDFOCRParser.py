import os
import fitz  # PyMuPDF
from PIL import Image
import io
import base64
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from IPython.display import display, Markdown
import warnings
import glob
warnings.filterwarnings("ignore")

class PDFOCRParser:
    def __init__(self, model_name="nanonets/Nanonets-OCR-s"):
        """
        Initialize the PDF OCR Parser with Nanonets model
        
        Args:
            model_name (str): HuggingFace model name for OCR
        """
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
     #   Load the model and processor   
    def load_model(self):
        """Load the Nanonets OCR model and processor"""
        try:
            print(f"Loading model: {self.model_name}")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            print(f"Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise
    
    def pdf_to_images(self, pdf_path, dpi=200):
        """
        Convert PDF pages to PIL Images
        
        Args:
            pdf_path (str): Path to the PDF file
            dpi (int): Resolution for image conversion
            
        Returns:
            list: List of PIL Image objects
        """
        try:
            # Open PDF
            doc = fitz.open(pdf_path)
            images = []
            
            print(f"Converting PDF to images... Total pages: {len(doc)}")
            
            for page_num in range(len(doc)):
                # Get page
                page = doc.load_page(page_num)
                
                # Convert to image
                mat = fitz.Matrix(dpi/72, dpi/72)  # Scale factor for DPI
                pix = page.get_pixmap(matrix=mat)
                
                # Convert to PIL Image
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))
                images.append(img)
                
                print(f"Processed page {page_num + 1}/{len(doc)}")
            
            doc.close()
            return images
            
        except Exception as e:
            print(f"Error converting PDF to images: {str(e)}")
            raise
    
    def load_image(self, image_path):
        """
        Load an image from file path
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            PIL.Image: Loaded image
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Load image
            image = Image.open(image_path)
            
            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            print(f"Loaded image: {image_path} (Size: {image.size})")
            return image
            
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            raise
    
    def image_to_base64(self, image):
        """Convert PIL Image to base64 string"""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str
    
    # Extract text from a single image using Nanonets OCR
    def extract_text_from_image(self, image):
        """
        Extract text from a single image using Nanonets OCR
        
        Args:
            image (PIL.Image): Input image
            
        Returns:
            str: Extracted text
        """
        try:
            # Prepare the conversation for the vision model
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Extract all text from this image. Maintain formatting and structure. For tables, preserve the table structure. For equations, use LaTeX format. Use proper markdown formatting for headers and lists. Use ☐ and ☑ for checkboxes."}
                    ]
                }
            ]
            
            # Process the conversation
            text_prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            
            # Prepare inputs
            inputs = self.processor(
                text=text_prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )
            
            # Decode response
            output_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            
            # Extract only the assistant's response
            if "assistant" in output_text:
                # Find the last occurrence of assistant to get the model's response
                assistant_start = output_text.rfind("assistant")
                if assistant_start != -1:
                    # Look for the actual content after "assistant"
                    content_start = output_text.find("\n", assistant_start)
                    if content_start != -1:
                        extracted_text = output_text[content_start + 1:].strip()
                    else:
                        extracted_text = output_text[assistant_start + 9:].strip()
                else:
                    extracted_text = output_text.strip()
            else:
                extracted_text = output_text.strip()
            
            return extracted_text
            
        except Exception as e:
            print(f"Error extracting text from image: {str(e)}")
            return f"Error processing image: {str(e)}"
    
    def process_pdf(self, pdf_path, dpi=200):
        """
        Main function to process PDF and extract all text
        
        Args:
            pdf_path (str): Path to the PDF file
            dpi (int): Resolution for image conversion
            
        Returns:
            str: Combined text from all pages
        """
        try:
            # Load model if not already loaded
            if self.model is None:
                self.load_model()
            
            # Convert PDF to images
            images = self.pdf_to_images(pdf_path, dpi)
            
            # Extract text from each image
            all_text = []
            total_pages = len(images)
            
            for i, image in enumerate(images):
                print(f"Processing page {i + 1}/{total_pages} for OCR...")
                
                # Extract text from current page
                page_text = self.extract_text_from_image(image)
                all_text.append(f"# Page {i + 1}\n\n{page_text}")
            
            # Combine all text
            combined_text = "\n\n---\n\n".join(all_text)
            
            return combined_text
            
        except Exception as e:
            print(f"Error processing PDF: {str(e)}")
            return f"Error processing PDF: {str(e)}"
    
    def process_image(self, image_path):
        """
        Process a single image file and extract text
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            str: Extracted text from the image
        """
        try:
            # Load model if not already loaded
            if self.model is None:
                self.load_model()
            
            # Load image
            image = self.load_image(image_path)
            
            # Extract text
            print(f"Processing image: {os.path.basename(image_path)}")
            extracted_text = self.extract_text_from_image(image)
            
            return extracted_text
            
        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            return f"Error processing image: {str(e)}"
    
    def process_images_batch(self, image_folder, output_folder=None, supported_formats=None):
        """
        Process multiple images in a folder
        
        Args:
            image_folder (str): Path to folder containing images
            output_folder (str, optional): Path to save extracted text files
            supported_formats (list, optional): List of supported image formats
            
        Returns:
            dict: Dictionary with image filenames as keys and extracted text as values
        """
        if supported_formats is None:
            supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', '*.webp']
        
        try:
            # Load model if not already loaded
            if self.model is None:
                self.load_model()
            
            # Find all image files
            image_files = []
            for format_ext in supported_formats:
                image_files.extend(glob.glob(os.path.join(image_folder, format_ext)))
                image_files.extend(glob.glob(os.path.join(image_folder, format_ext.upper())))
            
            if not image_files:
                print(f"No image files found in {image_folder}")
                return {}
            
            print(f"Found {len(image_files)} image files to process")
            
            results = {}
            
            # Create output folder if specified
            if output_folder:
                os.makedirs(output_folder, exist_ok=True)
            
            # Process each image
            for i, image_path in enumerate(image_files):
                try:
                    print(f"\nProcessing image {i + 1}/{len(image_files)}: {os.path.basename(image_path)}")
                    
                    # Extract text
                    extracted_text = self.process_image(image_path)
                  
                    # return extracted_text
                    results[os.path.basename(image_path)] = extracted_text
                    
                    # Save to file if output folder specified
                    if output_folder:
                        base_name = os.path.splitext(os.path.basename(image_path))[0]
                        output_file = os.path.join(output_folder, f"{base_name}.md")
                        
                        with open(output_file, 'w', encoding='utf-8') as f:
                            f.write(f"# Extracted text from: {os.path.basename(image_path)}\n\n")
                            f.write(extracted_text)
                        
                        print(f"Saved extracted text to: {output_file}")
                
                except Exception as e:
                    print(f"Error processing {image_path}: {str(e)}")
                    results[os.path.basename(image_path)] = f"Error: {str(e)}"
            
            return results
            
        except Exception as e:
            print(f"Error in batch processing: {str(e)}")
            return {}
    
    def display_results(self, text):
        """Display extracted text using IPython Markdown"""
        try:
            # Display as markdown
            display(Markdown(text))
        except Exception as e:
            print(f"Error displaying results: {str(e)}")
            print("Raw text output:")
            print(text)

def save_extracted_text(text, output_file):
    """Save extracted text to a file"""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Text saved to: {output_file}")
    except Exception as e:
        print(f"Error saving text: {str(e)}")

# Main function to use the parser for PDFs
def parse_pdf_with_ocr(pdf_path, dpi=200, display_output=True):
    """
    Parse PDF using Nanonets OCR and display results
    
    Args:
        pdf_path (str): Path to the PDF file
        dpi (int): Resolution for image conversion
        display_output (bool): Whether to display results in markdown
        
    Returns:
        str: Extracted text
    """
    # Create parser instance
    parser = PDFOCRParser()
    
    # Process PDF
    print("Starting PDF OCR processing...")
    extracted_text = parser.process_pdf(pdf_path, dpi)
    save_extracted_text(extracted_text, "extracted.md")
    
    # Display results if requested
    if display_output:
        print("\n" + "="*50)
        print("EXTRACTED TEXT (Markdown Format)")
        print("="*50)
        parser.display_results(extracted_text)
    
    return extracted_text

# Main function to use the parser for single images
def parse_image_with_ocr(image_path, display_output=True, save_output=True):
    """
    Parse single image using Nanonets OCR and display results
    
    Args:
        image_path (str): Path to the image file
        display_output (bool): Whether to display results in markdown
        save_output (bool): Whether to save output to file
        
    Returns:
        str: Extracted text
    """
    # Create parser instance
    parser = PDFOCRParser()
    
    # Process image
    print("Starting image OCR processing...")
    extracted_text = parser.process_image(image_path)
    
    # Save output if requested
    if save_output:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_file = "f{base_name}_extracted.md"
        save_extracted_text(extracted_text, output_file)
    
    # Display results if requested
    if display_output:
        print("\n" + "="*50)
        print("EXTRACTED TEXT (Markdown Format)")
        print("="*50)
        parser.display_results(extracted_text)
    
    return extracted_text

# Main function for batch image processing
def parse_images_batch_with_ocr(image_folder, output_folder="extracted_images", display_summary=True):
    """
    Parse multiple images using Nanonets OCR
    
    Args:
        image_folder (str): Path to folder containing images
        output_folder (str): Path to save extracted text files
        display_summary (bool): Whether to display processing summary
        
    Returns:
        dict: Dictionary with results for each image
    """
    # Create parser instance
    parser = PDFOCRParser()
    
    # Process images
    print("Starting batch image OCR processing...")
    results = parser.process_images_batch(image_folder, output_folder)
    
    # Display summary if requested
    if display_summary and results:
        print("\n" + "="*50)
        print("BATCH PROCESSING SUMMARY")
        print("="*50)
        
        successful = sum(1 for text in results.values() if not text.startswith("Error:"))
        failed = len(results) - successful
        
        print(f"Total images processed: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        
        if failed > 0:
            print("\nFailed images:")
            for filename, text in results.items():
                if text.startswith("Error:"):
                    print(f"  - {filename}: {text}")
    
    return results

# Additional utility functions
def batch_process_pdfs(pdf_folder, output_folder="/kaggle/working/extracted_md"):
    """
    Process multiple PDFs in a folder
    
    Args:
        pdf_folder (str): Path to folder containing PDFs
        output_folder (str): Path to save extracted text files
    """
    pdf_files = glob.glob(os.path.join(pdf_folder, "*.pdf"))
    parser = PDFOCRParser()
    
    for i, pdf_file in enumerate(pdf_files):
            try:
                # Extract text
                print("*"*20)
                print(f"Processing PDF #:{i} - Name: {pdf_file}")
                text = parser.process_pdf(pdf_file)
                
                # Save to file if output folder specified
                if output_folder:
                    os.makedirs(output_folder, exist_ok=True)
                    base_name = os.path.splitext(os.path.basename(pdf_file))[0]
                    output_file = os.path.join(output_folder, f"{base_name}.md")
                    
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(text)
                        
                    print(f"Saved extracted text to: {output_file}")
                
            except Exception as e:
                print(f"Error processing {pdf_file}: {str(e)}")