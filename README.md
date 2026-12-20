# DataMind AI – Intelligent Data Analytics & Document Assistant

DataMind AI is an AI-powered application that helps users analyze datasets and understand documents using natural language. Built with Python, Google Gemini, and Retrieval-Augmented Generation (RAG), it allows users to upload their own files, ask questions, and receive meaningful, context-aware insights.

## Key Features

- **Universal Dataset Analysis:** Upload CSV and Excel files and ask questions about your data.
- **Natural Language Queries:** Ask questions in simple English without writing SQL or Python.
- **Document Intelligence:** Upload PDF, DOCX, and TXT documents and retrieve relevant information.
- **AI-Powered Assistant:** Uses Google Gemini to understand user queries and generate responses.
- **RAG-Based Retrieval:** Retrieves relevant document content to provide context-grounded answers.
- **Query Routing:** Automatically identifies general, dataset, document, and hybrid queries.
- **Data Visualization:** Generate charts and visual insights from uploaded datasets.
- **Conversation Memory:** Maintains conversation context for follow-up questions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| AI Model | Google Gemini |
| LLM Framework | LangChain |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly |
| Document Processing | PyPDF, python-docx |
| RAG | ChromaDB, Sentence Transformers |
| Machine Learning | Scikit-learn |

## Project Structure

```text
DataMind-AI/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── conversation_memory.py
│   ├── data_analyzer.py
│   ├── data_preprocessor.py
│   ├── data_profiler.py
│   ├── data_visualizer.py
│   ├── dataset_handler.py
│   ├── document_processor.py
│   ├── llm_engine.py
│   ├── query_router.py
│   ├── rag_engine.py
│   └── rag_handler.py
│
├── notebooks/
│   └── 01_Dataset_Exploration.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https:""
cd DataMind-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Google Gemini API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
streamlit run app/streamlit_app.py
```

## How It Works

1. The user uploads a dataset or document.
2. The query router identifies the type of question.
3. Dataset questions are processed using Pandas-based analytics.
4. Document questions use RAG to retrieve relevant content.
5. Google Gemini generates natural-language responses.
6. Conversation memory helps support follow-up questions.

## Future Enhancements

- AI-generated downloadable analytical reports.
- Advanced interactive dashboards.
- Improved multi-format document and dataset support.
- Persistent cloud storage for uploaded files and conversations.
- Enhanced AI agent capabilities.

## Author

**Kalyani Gaikar**

Data Science & Analytics | Python | SQL | Power BI | Machine Learning | AI

