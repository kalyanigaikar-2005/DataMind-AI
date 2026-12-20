
import uuid

from src.document_processor import process_uploaded_document

from src.rag_engine import (
    chunk_documents,
    generate_embeddings_and_store,
    retrieve_relevant_documents,
    get_vector_collection,
    delete_uploaded_documents
)

from src.llm_engine import (
    initialize_gemini,
    generate_rag_answer
)

from src.conversation_memory import (
    initialize_chat_database,
    create_conversation,
    save_message,
    get_conversation_history
)


# ============================================================
# SESSION STORAGE
# ============================================================

# Runtime state is kept separately for each application session.
# Streamlit should provide a unique session_id for each user session.

rag_sessions = {}


# ============================================================
# 1. INITIALIZE RAG SYSTEM
# ============================================================

def initialize_rag_system(
    session_id="default",
    conversation_id=None
):

    print("\n===== INITIALIZING DATAMIND AI RAG SYSTEM =====")

    session_id = str(session_id)

    # Reuse an existing session when already initialized.
    if session_id in rag_sessions:

        print("Existing RAG session found.")

        return rag_sessions[session_id]

    # Initialize vector database.
    collection = get_vector_collection()

    # Initialize Gemini.
    llm = initialize_gemini()

    # Initialize SQLite conversation database.
    initialize_chat_database()

    # Create or reuse conversation.
    if conversation_id is None:

        conversation_id = create_conversation(
            title="DataMind AI Conversation"
        )

    # Store session state.
    session = {
        "session_id": session_id,
        "collection": collection,
        "llm": llm,
        "conversation_id": conversation_id,
        "uploaded_documents": {}
    }

    rag_sessions[session_id] = session

    print("\nRAG system initialized successfully!")
    print("Session ID:", session_id)
    print("Conversation ID:", conversation_id)

    return session


# ============================================================
# 2. GET ACTIVE RAG SESSION
# ============================================================

def get_rag_session(session_id="default"):

    session_id = str(session_id)

    if session_id not in rag_sessions:

        return initialize_rag_system(
            session_id=session_id
        )

    return rag_sessions[session_id]


# ============================================================
# 3. PROCESS USER-UPLOADED DOCUMENTS
# ============================================================

def process_uploaded_documents(
    uploaded_files,
    session_id="default"
):

    print("\n" + "=" * 55)
    print(" DATAMIND AI - UPLOADED DOCUMENT MANAGEMENT")
    print("=" * 55)

    if not uploaded_files:

        raise ValueError("Please upload at least one document.")

    session = get_rag_session(session_id)

    document_results = []

    # Step 1: Extract text from every uploaded document.
    for uploaded_file in uploaded_files:

        print("\nProcessing:", uploaded_file.name)

        result = process_uploaded_document(uploaded_file)

        # Every upload gets a unique identifier.
        upload_id = uuid.uuid4().hex

        result["upload_id"] = upload_id

        document_results.append(result)

    # Step 2: Create chunks.
    all_chunks = chunk_documents(
        document_results=document_results,
        session_id=session["session_id"]
    )

    # Step 3: Generate embeddings and store in ChromaDB.
    collection = generate_embeddings_and_store(
        chunks=all_chunks,
        session_id=session["session_id"]
    )

    # Step 4: Keep upload information for this session.
    for result in document_results:

        upload_id = result["upload_id"]

        session["uploaded_documents"][upload_id] = {
            "upload_id": upload_id,
            "file_name": result["file_name"],
            "file_type": result["file_type"],
            "character_count": result["character_count"],
            "page_count": result.get("page_count")
        }

    print("\nAll uploaded documents processed successfully!")

    print(
        "Total uploaded documents:",
        len(session["uploaded_documents"])
    )

    return document_results


# ============================================================
# 4. ANSWER DOCUMENT QUESTIONS
# ============================================================

def answer_document_query(
    query,
    session_id="default",
    upload_ids=None,
    top_k=4
):

    session = get_rag_session(session_id)

    collection = session["collection"]
    llm = session["llm"]
    conversation_id = session["conversation_id"]

    if not query or not query.strip():

        raise ValueError("Please enter a valid question.")

    if not session["uploaded_documents"]:

        return (
            "No documents have been uploaded yet. "
            "Please upload a PDF, DOCX or TXT file first."
        )

    print("\n===== PROCESSING DOCUMENT QUERY =====")

    # Step 1: Save user question.
    save_message(
        conversation_id,
        "user",
        query
    )

    # Step 2: Retrieve relevant document chunks.
    retrieved_documents = []

    if upload_ids:

        # Search only selected uploaded documents.
        for upload_id in upload_ids:

            results = retrieve_relevant_documents(
                query=query,
                collection=collection,
                top_k=top_k,
                session_id=session["session_id"],
                upload_id=upload_id
            )

            retrieved_documents.extend(results)

        # Keep the closest matches across selected files.
        retrieved_documents.sort(
            key=lambda item: item["distance"]
        )

        retrieved_documents = retrieved_documents[:top_k]

    else:

        # Search across all documents in this session.
        retrieved_documents = retrieve_relevant_documents(
            query=query,
            collection=collection,
            top_k=top_k,
            session_id=session["session_id"]
        )

    print(
        "\nRelevant document chunks retrieved:",
        len(retrieved_documents)
    )

    # Step 3: Retrieve conversation history.
    chat_history = get_conversation_history(
        conversation_id
    )

    # Step 4: Generate grounded answer.
    answer = generate_rag_answer(
        query=query,
        retrieved_documents=retrieved_documents,
        llm=llm,
        chat_history=chat_history
    )

    # Step 5: Save assistant response.
    save_message(
        conversation_id,
        "assistant",
        answer
    )

    print("\nDocument question answered successfully!")

    return answer


# ============================================================
# 5. GET UPLOADED DOCUMENTS
# ============================================================

def get_uploaded_documents(session_id="default"):

    session = get_rag_session(session_id)

    return list(
        session["uploaded_documents"].values()
    )


# ============================================================
# 6. DELETE ONE UPLOADED DOCUMENT
# ============================================================

def remove_uploaded_document(
    upload_id,
    session_id="default"
):

    session = get_rag_session(session_id)

    if upload_id not in session["uploaded_documents"]:

        raise ValueError("Uploaded document was not found.")

    delete_uploaded_documents(
        collection=session["collection"],
        session_id=session["session_id"],
        upload_id=upload_id
    )

    del session["uploaded_documents"][upload_id]

    print("\nUploaded document removed successfully!")


# ============================================================
# 7. CLEAR ALL DOCUMENTS FOR ONE SESSION
# ============================================================

def clear_uploaded_documents(session_id="default"):

    session = get_rag_session(session_id)

    delete_uploaded_documents(
        collection=session["collection"],
        session_id=session["session_id"]
    )

    session["uploaded_documents"].clear()

    print("\nAll uploaded documents cleared successfully!")


# ============================================================
# 8. RESET RAG SESSION
# ============================================================

def reset_rag_session(session_id="default"):

    session_id = str(session_id)

    if session_id not in rag_sessions:
        return

    session = rag_sessions[session_id]

    # Remove this session's stored document vectors.
    delete_uploaded_documents(
        collection=session["collection"],
        session_id=session_id
    )

    del rag_sessions[session_id]

    print("\nRAG session reset successfully!")
