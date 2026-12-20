
import pandas as pd

from src.dataset_handler import (
    analyze_uploaded_dataset,
    answer_uploaded_dataset_query
)

df = pd.DataFrame({
    "Experience Years": [1, 2, 3, 4, 5],
    "Salary": [25000, 35000, 45000, 55000, 65000],
    "Department": [
        "IT", "HR", "IT", "Finance", "HR"
    ]
})

print("DATASET PROFILE")

profile = analyze_uploaded_dataset(df)

print(profile)

print("\nQUESTION TEST")

questions = [
    "How many records are there?",
    "What is the average salary?",
    "What is the highest salary?",
    "Show the top three salaries.",
    "Which columns are available?",
    "Which department has the highest average salary?"
]

for question in questions:

    print("\nQuestion:", question)

    answer = answer_uploaded_dataset_query(
        query=question,
        df=df,
        dataset_name="Test Salary Dataset"
    )

    print("Answer:", answer)
