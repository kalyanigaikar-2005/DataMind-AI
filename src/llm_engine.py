import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Load API key from .env file
load_dotenv()

def get_google_api_key():
    # First, check Streamlit Cloud Secrets
    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
        if api_key:
            return api_key
    except Exception:
        pass

    # Otherwise, use local .env
    return os.getenv("GOOGLE_API_KEY")


GOOGLE_API_KEY = get_google_api_key()

def initialize_gemini():

    print("\n===== DATAMIND AI - GEMINI CONNECTION =====")

    if not GOOGLE_API_KEY:
        raise ValueError(
            "Google API key not found. Check your .env file."
        )

    # Initialize Gemini model
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY
    )

    print("Gemini model initialized successfully!")

    return llm


# ==========================================
# GENERAL GEMINI ASSISTANT
# ==========================================

def generate_general_answer(query, llm):

    print("\n===== DATAMIND AI - GENERAL GEMINI ASSISTANT =====")

    prompt = f"""
You are DataMind AI, an intelligent AI assistant.

Your job is to answer general questions clearly and accurately.

Instructions:
1. Give simple and understandable answers.
2. Explain technical concepts step by step when needed.
3. Do not invent facts.
4. If you are unsure, clearly mention it.
5. Keep answers relevant to the user's question.

User Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    answer = response.text

    print("\nGenerated Answer:")
    print(answer)

    return answer


# ==========================================
# RAG ANSWER GENERATION
# ==========================================

def generate_rag_answer(query, retrieved_documents, llm, chat_history=None):

    print("\n===== DATAMIND AI - RAG ANSWER GENERATION =====")

    # Step 1: Prepare document context
    context = ""

    for document in retrieved_documents:

        context += f"""
Source: {document['metadata']['file_name']}

Content:
{document['content']}

"""

    # Step 2: Prepare previous conversation history
    conversation_context = ""

    if chat_history:

        for role, content, timestamp in chat_history:

            conversation_context += f"""
{role.upper()}: {content}
"""

    else:

        conversation_context = "No previous conversation available."

    # Step 3: Create prompt
    prompt = f"""
You are DataMind AI, an intelligent document research assistant.

Use the conversation history to understand the user's current question.

Answer factual questions using ONLY the provided document context.

Rules:
1. Do not invent information.
2. If the answer is unavailable in the documents, clearly say so.
3. Use conversation history to understand follow-up questions.
4. Do not treat previous AI answers as independent factual evidence.
5. Give clear and simple answers.
6. Mention the source document when document information is used.

Previous Conversation:
{conversation_context}

Retrieved Document Context:
{context}

Current User Question:
{query}

Answer:
"""

    # Step 4: Generate answer using Gemini
    response = llm.invoke(prompt)

    # Step 5: Extract answer text
    answer = response.text

    print("\nGenerated Answer:")
    print(answer)

    return answer
