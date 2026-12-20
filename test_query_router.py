
from src.query_router import classify_query


test_queries = [
    "How many paid leaves do employees receive?",
    "What are the working hours?",
    "What is the average monthly income?",
    "Show total sales revenue from the dataset.",
    "Explain what machine learning is."
]


print("\n===== QUERY ROUTER TESTING =====")

for query in test_queries:

    intent = classify_query(query)

    print("Final Intent:", intent)
    print("-" * 50)


print("\nQuery router testing completed!")
