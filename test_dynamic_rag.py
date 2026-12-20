
from src.rag_handler import (
    initialize_rag_system,
    process_uploaded_documents,
    answer_document_query,
    get_uploaded_documents
)

from io import BytesIO
from docx import Document


# Create a sample document in memory.
document = Document()

document.add_heading(
    "Employee Information",
    level=1
)

document.add_paragraph(
    "Employees receive 25 paid leaves annually."
)

document.add_paragraph(
    "Working hours are from 10 AM to 7 PM."
)

document_stream = BytesIO()

document.save(document_stream)

document_stream.seek(0)


class UploadedFile:

    def __init__(self, name, content):

        self.name = name
        self.content = content

    def getvalue(self):

        return self.content


uploaded_file = UploadedFile(
    "Test_Employee_Policy.docx",
    document_stream.getvalue()
)


# Create a unique test session.
session_id = "rag_test_" + __import__("uuid").uuid4().hex


print("\n===== DYNAMIC RAG TEST =====")


# Step 1: Initialize.
initialize_rag_system(session_id=session_id)


# Step 2: Upload document.
results = process_uploaded_documents(
    uploaded_files=[uploaded_file],
    session_id=session_id
)


print("\nUploaded Documents:")

for item in get_uploaded_documents(session_id):

    print(item)


# Step 3: Ask a question.
answer = answer_document_query(
    query="How many paid leaves do employees receive?",
    session_id=session_id
)

print("\n===== FINAL ANSWER =====")
print(answer)


# Step 4: Ask a follow-up question.
answer = answer_document_query(
    query="What are the working hours?",
    session_id=session_id
)

print("\n===== FOLLOW-UP ANSWER =====")
print(answer)
