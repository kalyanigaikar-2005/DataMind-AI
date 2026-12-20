from src.query_router import classify_query

test_queries = [

    "How many paid leaves do employees receive?",

    "What are the working hours?",

    "Which programming language is used for data analysis?",

    "What is the average monthly income of employees?",

    "How many employees have left the company?",

    "What is the total sales revenue?",

    "What is Artificial Intelligence?",

    "Explain machine learning in simple language."

]

for query in test_queries:

    print("\nQuestion:", query)

    intent = classify_query(query)

    print("Final Intent:", intent)

    print("-" * 60)