from typing import Optional, List
from pydantic import BaseModel, Field
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI


class FormElement(BaseModel):
    """Pydantic model for individual form elements"""
    label: str = Field(description="The label or field name of the form element")
    value: Optional[str] = Field(default=None, description="The value entered in the form field")
    type: str = Field(description="The type of form element (text, email, dropdown, textarea, etc.)")


class AdSubmissionFormArray(BaseModel):
    """Pydantic model for Ad Submission Form data extraction as array"""
    form_elements: List[FormElement] = Field(
        default_factory=list,
        description="Array of all form elements found in the form"
    )


# Enhanced prompt for construction/submittal forms
JsonSerializationAgentPrompt = ChatPromptTemplate.from_template(""" 
You are an expert form data extraction assistant specialized in construction and submittal forms. Extract ALL form fields from the OCR text and return them as structured data.

FORM TYPES TO HANDLE:
1. Submittal Transmittal Forms
2. Submittal Review Forms  
3. Construction Forms
4. Project Management Forms

For each form field found, extract:
- label: The field name or label (preserve original text)
- value: The actual value entered (or null if empty/blank)
- type: The appropriate field type

FIELD TYPES:
- text: Names, addresses, descriptions, project info
- email: Email addresses (contains @)
- phone: Phone numbers 
- number: Project numbers, specification numbers
- date: Dates, deadlines
- textarea: Long descriptions, remarks, comments
- checkbox: Checkboxes (Re-Submittal, Product Data, etc.)
- dropdown: Selection fields
- table: Table rows with multiple columns
- signature: Signature fields
- status: Form status, completion info

SPECIAL HANDLING:
- Extract table headers and data separately
- Handle multi-line addresses as single fields
- Preserve checkbox labels even if unchecked
- Extract form titles and headers as separate elements
- Handle grouped fields (like TO/FROM sections)

Extract every visible form element including empty fields, labels, and structural elements.

FEW-SHOT EXAMPLES:

EXAMPLE 1 - Submittal Transmittal Form:
Input OCR Text:
```
SUBMITTAL TRANSMITTAL
Project: Metro Plaza Construction
Project No: 2024-MP-001
TO: John Smith, Project Manager
FROM: ABC Construction Inc.
Date: 03/15/2024
Submittal No: S-001
Specification Section: 03 30 00
☑ Product Data  ☐ Shop Drawings  ☐ Samples
Description: Concrete Mix Designs for Foundation
Contractor: ABC Construction Inc.
Phone: (555) 123-4567
Email: john@abcconstruction.com
```

Expected Output:
```json
{{
  "form_type": "Submittal Transmittal",
  "fields": [
    {{"label": "Form Title", "value": "SUBMITTAL TRANSMITTAL", "type": "text"}},
    {{"label": "Project", "value": "Metro Plaza Construction", "type": "text"}},
    {{"label": "Project No", "value": "2024-MP-001", "type": "number"}},
    {{"label": "TO", "value": "John Smith, Project Manager", "type": "text"}},
    {{"label": "FROM", "value": "ABC Construction Inc.", "type": "text"}},
    {{"label": "Date", "value": "03/15/2024", "type": "date"}},
    {{"label": "Submittal No", "value": "S-001", "type": "number"}},
    {{"label": "Specification Section", "value": "03 30 00", "type": "number"}},
    {{"label": "Product Data", "value": true, "type": "checkbox"}},
    {{"label": "Shop Drawings", "value": false, "type": "checkbox"}},
    {{"label": "Samples", "value": false, "type": "checkbox"}},
    {{"label": "Description", "value": "Concrete Mix Designs for Foundation", "type": "textarea"}},
    {{"label": "Contractor", "value": "ABC Construction Inc.", "type": "text"}},
    {{"label": "Phone", "value": "(555) 123-4567", "type": "phone"}},
    {{"label": "Email", "value": "john@abcconstruction.com", "type": "email"}}
  ]
}}
```

EXAMPLE 2 - Submittal Review Form:
Input OCR Text:
```
SUBMITTAL REVIEW FORM
Submittal No: S-001
Review Status: APPROVED WITH EXCEPTIONS
Reviewer: Sarah Johnson, PE
Review Date: 03/20/2024
☐ Approved  ☑ Approved with Exceptions  ☐ Rejected
Comments: Revise concrete strength to 4000 PSI minimum.
Resubmit required: Yes
Return copies to contractor by: 03/25/2024
```

Expected Output:
```json
{{
  "form_type": "Submittal Review",
  "fields": [
    {{"label": "Form Title", "value": "SUBMITTAL REVIEW FORM", "type": "text"}},
    {{"label": "Submittal No", "value": "S-001", "type": "number"}},
    {{"label": "Review Status", "value": "APPROVED WITH EXCEPTIONS", "type": "status"}},
    {{"label": "Reviewer", "value": "Sarah Johnson, PE", "type": "text"}},
    {{"label": "Review Date", "value": "03/20/2024", "type": "date"}},
    {{"label": "Approved", "value": false, "type": "checkbox"}},
    {{"label": "Approved with Exceptions", "value": true, "type": "checkbox"}},
    {{"label": "Rejected", "value": false, "type": "checkbox"}},
    {{"label": "Comments", "value": "Revise concrete strength to 4000 PSI minimum.", "type": "textarea"}},
    {{"label": "Resubmit required", "value": "Yes", "type": "dropdown"}},
    {{"label": "Return copies to contractor by", "value": "03/25/2024", "type": "date"}}
  ]
}}
```

EXAMPLE 3 - Construction Form with Table:
Input OCR Text:
```
DAILY CONSTRUCTION REPORT
Date: 04/10/2024
Weather: Sunny, 72°F
Foreman: Mike Davis

CREW INFORMATION:
Trade          | Workers | Hours
Concrete       | 4       | 8
Carpentry      | 2       | 6
Electrical     | 1       | 4

Work Performed: Foundation pour for Building A, East Wing
Safety Issues: None reported
Delays: 
Signature: ________________
```

Expected Output:
```json
{{
  "form_type": "Daily Construction Report",
  "fields": [
    {{"label": "Form Title", "value": "DAILY CONSTRUCTION REPORT", "type": "text"}},
    {{"label": "Date", "value": "04/10/2024", "type": "date"}},
    {{"label": "Weather", "value": "Sunny, 72°F", "type": "text"}},
    {{"label": "Foreman", "value": "Mike Davis", "type": "text"}},
    {{"label": "Crew Information Table", "value": [
      {{"Trade": "Concrete", "Workers": "4", "Hours": "8"}},
      {{"Trade": "Carpentry", "Workers": "2", "Hours": "6"}},
      {{"Trade": "Electrical", "Workers": "1", "Hours": "4"}}
    ], "type": "table"}},
    {{"label": "Work Performed", "value": "Foundation pour for Building A, East Wing", "type": "textarea"}},
    {{"label": "Safety Issues", "value": "None reported", "type": "textarea"}},
    {{"label": "Delays", "value": null, "type": "textarea"}},
    {{"label": "Signature", "value": null, "type": "signature"}}
  ]
}}
```

EXAMPLE 4 - Form with Empty Fields and Multi-line Address:
Input OCR Text:
```
CONTRACTOR INFORMATION FORM
Company Name: DEF Builders LLC
Address: 123 Construction Way
         Suite 200
         Building City, ST 12345
Contact Person: 
Phone: (555) 987-6543
Email: 
License No: CB-2024-789
☐ General Contractor  ☑ Subcontractor  ☐ Supplier
Specialties: Roofing, Siding
Insurance Expiry: 12/31/2024
```

Expected Output:
```json
{{
  "form_type": "Contractor Information",
  "fields": [
    {{"label": "Form Title", "value": "CONTRACTOR INFORMATION FORM", "type": "text"}},
    {{"label": "Company Name", "value": "DEF Builders LLC", "type": "text"}},
    {{"label": "Address", "value": "123 Construction Way\nSuite 200\nBuilding City, ST 12345", "type": "text"}},
    {{"label": "Contact Person", "value": null, "type": "text"}},
    {{"label": "Phone", "value": "(555) 987-6543", "type": "phone"}},
    {{"label": "Email", "value": null, "type": "email"}},
    {{"label": "License No", "value": "CB-2024-789", "type": "number"}},
    {{"label": "General Contractor", "value": false, "type": "checkbox"}},
    {{"label": "Subcontractor", "value": true, "type": "checkbox"}},
    {{"label": "Supplier", "value": false, "type": "checkbox"}},
    {{"label": "Specialties", "value": "Roofing, Siding", "type": "text"}},
    {{"label": "Insurance Expiry", "value": "12/31/2024", "type": "date"}}
  ]
}}
```

EXAMPLE 5 - Complex Table with Headers:
Input OCR Text:
```
MATERIAL SUBMITTAL LOG
Project: Downtown Office Complex

Item | Description | Spec Section | Status | Due Date | Received
001  | Steel Beams | 05 12 00    | Pending| 04/15/24 | 
002  | Glass Panels| 08 80 00    | Approved| 04/20/24| 04/18/24
003  | HVAC Units  | 23 00 00    | Review | 05/01/24 | 04/25/24
```

Expected Output:
```json
{{
  "form_type": "Material Submittal Log",
  "fields": [
    {{"label": "Form Title", "value": "MATERIAL SUBMITTAL LOG", "type": "text"}},
    {{"label": "Project", "value": "Downtown Office Complex", "type": "text"}},
    {{"label": "Material Table", "value": [
      {{"Item": "001", "Description": "Steel Beams", "Spec Section": "05 12 00", "Status": "Pending", "Due Date": "04/15/24", "Received": null}},
      {{"Item": "002", "Description": "Glass Panels", "Spec Section": "08 80 00", "Status": "Approved", "Due Date": "04/20/24", "Received": "04/18/24"}},
      {{"Item": "003", "Description": "HVAC Units", "Spec Section": "23 00 00", "Status": "Review", "Due Date": "05/01/24", "Received": "04/25/24"}}
    ], "type": "table"}}
  ]
}}
```

IMPORTANT EXTRACTION RULES:
1. Always include form titles and headers
2. Preserve original field labels exactly as written
3. Mark empty fields with null values, not empty strings
4. For checkboxes, use true/false based on ☑/☐ symbols
5. Combine multi-line addresses into single field with \n separators
6. Extract table data with column headers as keys
7. Identify field types based on content patterns
8. Include all visible form elements, even if empty

Now extract all form fields from the following OCR text:

OCR Text to analyze: {text}
""")

# Initialize the LLM with structured output
# llm = ChatOllama(model="deepseek-r1:14b", temperature=0)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0,google_api_key="AIzaSyAJPwVknp8mfmak_udImvR-TGadmSVSY1g")
structured_llm = llm.with_structured_output(AdSubmissionFormArray)

# Create the processing chain
JsonSerializationAgent = JsonSerializationAgentPrompt | structured_llm



