from src.rag_handler import (
    initialize_rag_system,
    answer_document_query
)


# Initialize RAG system
initialize_rag_system()


# Test multiple document questions
test_queries = [
    "How many paid leaves do employees receive?",
    "What are the working hours?",
    "What was the total sales revenue?",
    "Which programming language is used for data analysis?"
]


print("\n===== RAG HANDLER TESTING =====")

for query in test_queries:

    print("\nUser Question:", query)

    answer = answer_document_query(query)

    print("\nFinal Answer:", answer)

    print("-" * 60)


print("\nRAG handler testing completed!")