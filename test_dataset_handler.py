
from src.dataset_handler import (
    load_datasets,
    answer_dataset_query
)


# Load both datasets
load_datasets()


# Test questions
test_queries = [

    # HR Analytics
    "What is the average monthly income of employees?",
    "How many employees have left the company?",
    "What is the total number of employees?",

    # Online Retail Analytics
    "What is the total sales revenue?",
    "What is the total sales quantity?",
    "How many total orders are there?",
    "How many unique customers are there?",
    "Which country has the highest number of transactions?"

]


print("\n===== DATAMIND AI - DATASET HANDLER TESTING =====")


for query in test_queries:

    print("\nUser Question:", query)

    answer = answer_dataset_query(query)

    print("\nFinal Answer:", answer)

    print("-" * 70)


print("\nDataset handler testing completed!")
