
import os
import uuid

import chromadb

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ============================================================
# CONFIGURATION
# ============================================================

DATABASE_PATH = "data/vector_db"
COLLECTION_NAME = "datamind_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Load the embedding model only once per Python process.
_embedding_model = None

# Reuse the persistent ChromaDB collection.
_vector_collection = None


# ============================================================
# 1. LOAD EMBEDDING MODEL
# ============================================================

def get_embedding_model():

    global _embedding_model

    if _embedding_model is None:

        print("\nLoading embedding model...")

        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        print("Embedding model loaded successfully!")

    return _embedding_model


# ============================================================
# 2. INITIALIZE VECTOR DATABASE
# ============================================================

def get_vector_collection():

    global _vector_collection

    if _vector_collection is None:

        print("\nInitializing ChromaDB...")

        os.makedirs(DATABASE_PATH, exist_ok=True)

        client = chromadb.PersistentClient(
            path=DATABASE_PATH
        )

        _vector_collection = client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        print("ChromaDB initialized successfully!")

    return _vector_collection


# ============================================================
# 3. DOCUMENT CHUNKING
# ============================================================

def chunk_documents(document_results, session_id="default"):

    print("\n" + "=" * 55)
    print("       DATAMIND AI - DOCUMENT CHUNKING")
    print("=" * 55)

    if not document_results:
        raise ValueError("No documents provided for chunking.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    all_chunks = []

    for document in document_results:

        file_name = document["file_name"]
        file_type = document["file_type"]

        # Reuse the ID if the application already assigned one.
        # Otherwise, generate a unique upload ID.
        upload_id = document.get("upload_id") or uuid.uuid4().hex

        text = document.get("text", "").strip()

        if not text:
            print("Skipping empty document:", file_name)
            continue

        # Preserve individual PDF page numbers.
        pages = document.get("pages", [])

        if pages:

            sections = [
                {
                    "text": page["text"],
                    "page_number": page["page_number"]
                }
                for page in pages
                if page.get("text", "").strip()
            ]

        else:

            sections = [
                {
                    "text": text,
                    "page_number": None
                }
            ]

        document_chunk_count = 0

        for section in sections:

            section_text = section["text"]
            page_number = section["page_number"]

            metadata = {
                "file_name": file_name,
                "file_type": file_type,
                "session_id": str(session_id),
                "upload_id": str(upload_id)
            }

            if page_number is not None:
                metadata["page_number"] = int(page_number)

            chunks = text_splitter.create_documents(
                texts=[section_text],
                metadatas=[metadata]
            )

            for index, chunk in enumerate(chunks):

                chunk.metadata["chunk_index"] = index

                all_chunks.append(chunk)

                document_chunk_count += 1

        print("\nFile:", file_name)
        print("Upload ID:", upload_id)
        print("Chunks created:", document_chunk_count)

    if not all_chunks:
        raise ValueError(
            "No readable text chunks could be created."
        )

    print("\nTotal documents:", len(document_results))
    print("Total chunks created:", len(all_chunks))
    print("Session ID:", session_id)

    print("\nDocument chunking completed successfully!")

    return all_chunks


# ============================================================
# 4. GENERATE EMBEDDINGS AND STORE IN CHROMADB
# ============================================================

def generate_embeddings_and_store(
    chunks,
    session_id="default",
    upload_id=None
):

    print("\n" + "=" * 55)
    print("       DATAMIND AI - VECTOR DATABASE")
    print("=" * 55)

    if not chunks:
        raise ValueError("No chunks provided for embedding.")

    model = get_embedding_model()

    collection = get_vector_collection()

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    # Generate vector embeddings.
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("\nEmbeddings generated:", len(embeddings))

    ids = []
    metadatas = []

    for chunk in chunks:

        metadata = dict(chunk.metadata)

        # Ensure all records have an upload identifier.
        if upload_id is not None:
            metadata["upload_id"] = str(upload_id)

        metadata["session_id"] = str(session_id)

        # UUID prevents collisions between files and uploads.
        ids.append(uuid.uuid4().hex)

        metadatas.append(metadata)

    # Store chunks, embeddings and metadata.
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print("\nChunks stored:", len(ids))
    print("Total vectors in database:", collection.count())
    print("Session ID:", session_id)

    print("\nEmbedding and storage completed successfully!")

    return collection


# ============================================================
# 5. RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_relevant_documents(
    query,
    collection,
    top_k=4,
    session_id="default",
    upload_id=None
):

    print("\n" + "=" * 55)
    print("       DATAMIND AI - SEMANTIC SEARCH")
    print("=" * 55)

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if collection.count() == 0:
        return []

    model = get_embedding_model()

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    # Always restrict retrieval to the active session.
    metadata_filter = {
        "session_id": str(session_id)
    }

    # Optionally restrict retrieval to one uploaded file.
    if upload_id is not None:

        metadata_filter = {
            "$and": [
                {"session_id": str(session_id)},
                {"upload_id": str(upload_id)}
            ]
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=metadata_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    if not results["documents"]:
        return retrieved_documents

    for index, content in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][index]

        document = {
            "content": content,
            "metadata": metadata,
            "distance": results["distances"][0][index]
        }

        retrieved_documents.append(document)

        print("\nResult:", index + 1)
        print("File:", metadata.get("file_name"))

        if metadata.get("page_number") is not None:
            print("Page:", metadata["page_number"])

        print("Content:", content)
        print("Distance:", document["distance"])

    print("\nRetrieved documents:", len(retrieved_documents))

    return retrieved_documents


# ============================================================
# 6. DELETE UPLOADED DOCUMENT VECTORS
# ============================================================

def delete_uploaded_documents(
    collection,
    session_id="default",
    upload_id=None
):

    print("\n===== DELETING DOCUMENT VECTORS =====")

    if upload_id is None:

        # Delete all documents belonging to one session.
        collection.delete(
            where={
                "session_id": str(session_id)
            }
        )

        print("All vectors for session deleted.")

    else:

        # Delete only one uploaded document.
        collection.delete(
            where={
                "$and": [
                    {"session_id": str(session_id)},
                    {"upload_id": str(upload_id)}
                ]
            }
        )

        print("Uploaded document vectors deleted.")

    print("Remaining vectors:", collection.count())
