
from io import BytesIO
from src.document_processor import process_uploaded_document


class FakeUpload:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


# Test TXT upload
txt_file = FakeUpload(
    "test_notes.txt",
    b"DataMind AI supports universal document analysis."
)

result = process_uploaded_document(txt_file)

print("\nDOCUMENT UPLOAD TEST")
print("File:", result["file_name"])
print("Text:", result["text"])
print("Characters:", result["character_count"])

print("\nDocument upload test passed!")
