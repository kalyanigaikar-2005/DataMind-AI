
import json
import re
import pandas as pd

from src.llm_engine import (
    initialize_gemini,
    generate_general_answer
)

from src.dataset_handler import answer_uploaded_dataset_query

from src.rag_handler import answer_document_query


# ============================================================
# 1. EXTRACT GEMINI RESPONSE
# ============================================================

def _get_response_text(response):

    content = getattr(response, "text", None)

    if content:
        return str(content).strip()

    content = getattr(response, "content", "")

    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in content
        ).strip()

    return str(content).strip()


# ============================================================
# 2. FALLBACK INTENT CLASSIFICATION
# ============================================================

def _fallback_classification(query, has_datasets, has_documents):

    query = query.lower()

    dataset_keywords = [
        "dataset", "data", "rows", "columns", "average",
        "total", "sum", "count", "maximum", "minimum",
        "highest", "lowest", "correlation", "distribution",
        "sales", "revenue", "profit", "attrition",
        "employees", "department", "monthly income",
        "quantity", "unit price", "missing values",
        "duplicate records", "top 5", "top 10"
    ]

    document_keywords = [
        "document", "pdf", "report", "notes", "policy",
        "working hours", "paid leaves", "company rules",
        "according to the document", "in the uploaded file",
        "what does the file say", "as mentioned in",
        "terms and conditions"
    ]

    mentions_dataset = any(
        keyword in query for keyword in dataset_keywords
    )

    mentions_document = any(
        keyword in query for keyword in document_keywords
    )

    if has_datasets and has_documents:
        if mentions_dataset and mentions_document:
            return "hybrid"

    if has_datasets and mentions_dataset:
        return "dataset"

    if has_documents and mentions_document:
        return "document"

    if has_datasets and not has_documents and mentions_dataset:
        return "dataset"

    if has_documents and not has_datasets and mentions_document:
        return "document"

    return "general"


# ============================================================
# 3. GEMINI-BASED QUERY CLASSIFICATION
# ============================================================

def classify_query(
    query,
    llm=None,
    has_datasets=False,
    has_documents=False
):

    print("\n===== DATAMIND AI - QUERY ROUTER =====")

    if not query or not query.strip():
        return "general"

    if llm is None:
        llm = initialize_gemini()

    # No uploaded files: general questions always go to Gemini.
    if not has_datasets and not has_documents:
        print("No uploaded files detected.")
        print("Intent: general")
        return "general"

    prompt = f"""
You are the intelligent query router of DataMind AI.

Classify the user's question into exactly ONE category:

1. general
   - General knowledge questions.
   - Programming explanations.
   - Greetings and normal conversation.
   - Questions unrelated to uploaded files.

2. dataset
   - Questions requiring calculations from uploaded datasets.
   - Questions about rows, columns, averages, totals,
     trends, statistics, grouping or filtering.

3. document
   - Questions requiring information from uploaded documents.
   - Questions about policies, reports, notes or document content.

4. hybrid
   - Questions requiring BOTH uploaded dataset information
     AND uploaded document information.

AVAILABLE INFORMATION:
Datasets uploaded: {has_datasets}
Documents uploaded: {has_documents}

IMPORTANT:
- Do not classify a question as dataset merely because it
  contains words such as sales or employees.
- Use dataset only when the question needs uploaded data.
- Use document only when the question needs document content.
- Use hybrid only when both sources are required.
- If the question is unrelated to uploaded files, use general.
- Do not invent information about uploaded files.

USER QUESTION:
{query}

Return ONLY valid JSON:

{{
    "intent": "general"
}}
"""

    try:

        response = llm.invoke(prompt)

        content = _get_response_text(response)

        content = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            content,
            flags=re.IGNORECASE
        )

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("Invalid classification response.")

        result = json.loads(content[start:end + 1])

        intent = result.get("intent", "general").lower()

        if intent not in {
            "general", "dataset", "document", "hybrid"
        }:
            raise ValueError("Unknown intent.")

        # Do not route to a source that is unavailable.
        if intent == "dataset" and not has_datasets:
            intent = "general"

        elif intent == "document" and not has_documents:
            intent = "general"

        elif intent == "hybrid":

            if has_datasets and has_documents:
                pass
            elif has_datasets:
                intent = "dataset"
            elif has_documents:
                intent = "document"
            else:
                intent = "general"

        print("Detected Intent:", intent)

        return intent

    except Exception as error:

        print("Classification fallback:", str(error))

        intent = _fallback_classification(
            query,
            has_datasets,
            has_documents
        )

        print("Fallback Intent:", intent)

        return intent


# ============================================================
# 4. NORMALIZE DATASET INPUT
# ============================================================

def _prepare_datasets(datasets):

    if datasets is None:
        return {}

    if isinstance(datasets, pd.DataFrame):
        return {"Uploaded Dataset": datasets}

    if isinstance(datasets, dict):

        prepared = {}

        for name, value in datasets.items():

            if isinstance(value, dict):
                df = value.get("data")
            else:
                df = value

            if isinstance(df, pd.DataFrame):
                prepared[str(name)] = df

        return prepared

    raise ValueError(
        "Datasets must be a DataFrame or a dictionary "
        "containing DataFrames."
    )


# ============================================================
# 5. EXECUTE DATASET QUESTION
# ============================================================

def _execute_dataset_query(
    query,
    datasets,
    selected_dataset_name=None,
    llm=None
):

    if not datasets:

        return (
            "No dataset is currently available. "
            "Please upload a CSV or Excel file first."
        )

    if selected_dataset_name:

        if selected_dataset_name not in datasets:

            return (
                f"Dataset '{selected_dataset_name}' "
                "was not found."
            )

        dataset_items = [
            (selected_dataset_name, datasets[selected_dataset_name])
        ]

    elif len(datasets) == 1:

        dataset_items = list(datasets.items())

    else:

        available = "\n".join(
            f"- {name}" for name in datasets
        )

        return (
            "Multiple datasets are uploaded. "
            "Please select which dataset you want to analyze.\n\n"
            f"Available datasets:\n{available}"
        )

    answers = []

    for dataset_name, df in dataset_items:

        answer = answer_uploaded_dataset_query(
            query=query,
            df=df,
            dataset_name=dataset_name,
            llm=llm
        )

        answers.append(answer)

    return "\n\n".join(answers)


# ============================================================
# 6. EXECUTE DOCUMENT QUESTION
# ============================================================

def _execute_document_query(
    query,
    session_id="default",
    upload_ids=None
):

    try:

        return answer_document_query(
            query=query,
            session_id=session_id,
            upload_ids=upload_ids
        )

    except Exception as error:

        print("Document query error:", str(error))

        return (
            "I couldn't retrieve a reliable answer from "
            "the uploaded documents. Please try rephrasing "
            "your question."
        )


# ============================================================
# 7. EXECUTE HYBRID QUESTION
# ============================================================

def _execute_hybrid_query(
    query,
    datasets,
    session_id,
    upload_ids,
    selected_dataset_name,
    llm
):

    print("\n===== DATAMIND AI - HYBRID ANALYSIS =====")

    dataset_answer = _execute_dataset_query(
        query=query,
        datasets=datasets,
        selected_dataset_name=selected_dataset_name,
        llm=llm
    )

    document_answer = _execute_document_query(
        query=query,
        session_id=session_id,
        upload_ids=upload_ids
    )

    prompt = f"""
You are DataMind AI, an intelligent data and document assistant.

The user asked a question requiring information from both
an uploaded dataset and uploaded documents.

Combine the two provided results into one clear answer.

RULES:
1. Use only the supplied dataset and document results.
2. Do not invent facts, calculations or figures.
3. Keep dataset findings separate from document findings
   when necessary.
4. Explain when either source does not contain enough information.
5. Mention that the answer combines dataset and document evidence.
6. Give a useful conclusion when supported by the evidence.

USER QUESTION:
{query}

DATASET ANALYSIS RESULT:
{dataset_answer}

DOCUMENT RESEARCH RESULT:
{document_answer}

Provide the combined answer:
"""

    try:

        response = llm.invoke(prompt)

        return _get_response_text(response)

    except Exception as error:

        print("Hybrid synthesis error:", str(error))

        return (
            "Dataset findings:\n\n"
            f"{dataset_answer}\n\n"
            "Document findings:\n\n"
            f"{document_answer}"
        )


# ============================================================
# 8. MAIN UNIVERSAL QUERY EXECUTION
# ============================================================

def execute_query(
    query,
    datasets=None,
    session_id="default",
    upload_ids=None,
    selected_dataset_name=None
):

    print("\n========================================")
    print("       DATAMIND AI - AI ASSISTANT")
    print("========================================")

    if not query or not query.strip():

        return "Please enter a question."

    try:

        # Step 1: Prepare active datasets.
        datasets = _prepare_datasets(datasets)

        # Step 2: Initialize Gemini.
        llm = initialize_gemini()
        # Step 3: Check active document uploads.
        # RAG session stores uploaded document information.
        from src.rag_handler import get_uploaded_documents

        uploaded_documents = get_uploaded_documents(
            session_id=session_id
        )

        has_datasets = len(datasets) > 0
        has_documents = len(uploaded_documents) > 0

        # Step 4: Classify user question.
        intent = classify_query(
            query=query,
            llm=llm,
            has_datasets=has_datasets,
            has_documents=has_documents
        )

        print("Final Intent:", intent)

        # Step 5: Execute the selected engine.

        if intent == "general":

            answer = generate_general_answer(
                query=query,
                llm=llm
            )

        elif intent == "dataset":

            answer = _execute_dataset_query(
                query=query,
                datasets=datasets,
                selected_dataset_name=selected_dataset_name,
                llm=llm
            )

        elif intent == "document":

            answer = _execute_document_query(
                query=query,
                session_id=session_id,
                upload_ids=upload_ids
            )

        elif intent == "hybrid":

            answer = _execute_hybrid_query(
                query=query,
                datasets=datasets,
                session_id=session_id,
                upload_ids=upload_ids,
                selected_dataset_name=selected_dataset_name,
                llm=llm
            )

        else:

            answer = "I could not determine how to process your question."

        print("\n===== FINAL DATAMIND AI RESPONSE =====")
        print(answer)

        return answer

    except Exception as error:

        print("Query execution error:", str(error))

        return (
            "Something went wrong while processing your question. "
            "Please try again.\n\n"
            f"Technical detail: {str(error)}"
        )
