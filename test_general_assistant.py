from src.llm_engine import (
    initialize_gemini,
    generate_general_answer
)

llm = initialize_gemini()

test_queries = [
    "What is Artificial Intelligence?",
    "Explain machine learning in simple language.",
    "What is the difference between AI and ML?"
]

for query in test_queries:

    print("\nUser Question:", query)

    answer = generate_general_answer(
        query=query,
        llm=llm
    )

    print("\nFinal Answer:", answer)

    print("-" * 70)