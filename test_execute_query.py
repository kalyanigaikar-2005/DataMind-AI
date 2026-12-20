
from src.rag_handler import initialize_rag_system
from src.query_router import execute_query


# Initialize all required RAG components
initialize_rag_system()


# Questions for all three AI engines
test_queries = [

    # DOCUMENT RAG QUESTIONS
    "How many paid leaves do employees receive?",
    "What are the working hours?",

    # HR DATASET QUESTIONS
    "What is the average monthly income of employees?",
    "How many employees have left the company?",
    "What is the total number of employees?",

    # RETAIL DATASET QUESTIONS
    "What is the total sales revenue?",
    "What is the total sales quantity?",

    # GENERAL GEMINI QUESTIONS
    "What is Artificial Intelligence?",
    "Explain machine learning in simple language."

]


print("\n===== DATAMIND AI - COMPLETE INTEGRATED TESTING =====")


for query in test_queries:

    print("\nUser Question:", query)

    answer = execute_query(query)

    print("\nReturned Answer:", answer)

    print("=" * 80)


print("\nAll integrated tests completed!")
