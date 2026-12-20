from src.llm_engine import initialize_gemini


# Initialize Gemini
llm = initialize_gemini()


# Send a test question
response = llm.invoke(
    "Explain data analytics in two simple sentences."
)


# Display response
print("\nGemini Response:")
print(response.content)