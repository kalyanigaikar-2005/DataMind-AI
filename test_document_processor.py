
from src.document_processor import process_document


documents = [
    "documents/pdf/Sales_Report.pdf",
    "documents/docx/Company_Policy.docx",
    "documents/txt/Research_Notes.txt"
]


all_results = []


for file_path in documents:

    result = process_document(file_path)

    all_results.append(result)

    print("\nFile Name:", result["file_name"])
    print("File Type:", result["file_type"])
    print("Character Count:", result["character_count"])

    print("\nExtracted Text:")
    print(result["text"])

    print("\n" + "=" * 60)


print("\nAll documents processed successfully!")
print("Total documents processed:", len(all_results))
