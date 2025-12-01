# Gemma Model Document Q&A

A Streamlit-based document question-answering application that uses Retrieval Augmented Generation (RAG) to answer questions from PDF documents. The application leverages Groq's LLM (Llama 3.1) for natural language processing and Google's Generative AI embeddings for semantic search.

## Features

- 📄 **PDF Document Processing**: Automatically loads and processes multiple PDF files from a directory
- 🔍 **Semantic Search**: Uses Google's text-embedding-004 model for high-quality document embeddings
- 💬 **Intelligent Q&A**: Leverages Groq's Llama 3.1 8B model for accurate question answering
- ⚡ **FAISS Vector Store**: Fast similarity search using Facebook AI Similarity Search
- 📊 **Source Tracking**: Shows which document sections were used to answer your question
- ⏱️ **Performance Metrics**: Displays response time for each query

## Architecture

The application implements a RAG (Retrieval Augmented Generation) pipeline:

1. **Document Ingestion**: PDF files are loaded from the `pdf/` directory
2. **Text Splitting**: Documents are split into chunks (1000 characters with 200 character overlap)
3. **Embedding Creation**: Text chunks are converted to vector embeddings using Google's embedding model
4. **Vector Storage**: Embeddings are stored in a FAISS vector database
5. **Query Processing**: User questions are embedded and used to retrieve relevant document chunks
6. **Answer Generation**: Groq's LLM generates answers based on retrieved context

## Prerequisites

- Python 3.8+
- Groq API key
- Google API key (for Generative AI embeddings)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd gemma
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirement.txt
```

4. Set up environment variables:
Create a `.env` file in the project root with the following:
```
GROK_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

1. Place your PDF documents in the `pdf/` directory

2. Run the Streamlit application:
```bash
streamlit run app.py
```

3. In the web interface:
   - Click "Creating Vector Embeddings from Documents" to process your PDFs (first time only)
   - Enter your question in the text input field
   - View the answer along with source documents and response time

## Project Structure

```
gemma/
├── app.py              # Main Streamlit application
├── requirement.txt     # Python dependencies
├── pdf/               # Directory for PDF documents
│   ├── 1-s2.0-S259012302400255X-main.pdf
│   └── 1-s2.0-S259012302400269X-main.pdf
├── .env               # Environment variables (not in repo)
└── venv/              # Virtual environment
```

## Dependencies

- **streamlit**: Web UI framework
- **langchain-groq**: Groq LLM integration
- **langchain-google-genai**: Google Generative AI embeddings
- **langchain-community**: Document loaders and vector stores
- **langchain-classic**: Chain components
- **langchain-core**: Core LangChain functionality
- **python-dotenv**: Environment variable management
- **faiss-cpu**: Vector similarity search
- **pypdf**: PDF processing

## API Keys

### Groq API Key
Get your Groq API key from: [https://console.groq.com](https://console.groq.com)

### Google API Key
Get your Google API key from: [https://makersuite.google.com/app/apikey](https://makersuite.google.com/app/apikey)

## How It Works

The application uses a sophisticated RAG pipeline:

1. **Vector Embedding Creation**: When you click the button, all PDFs in the `pdf/` directory are:
   - Loaded using `PyPDFDirectoryLoader`
   - Split into manageable chunks using `RecursiveCharacterTextSplitter`
   - Converted to embeddings using Google's embedding model
   - Stored in a FAISS vector database for fast retrieval

2. **Question Answering**: When you ask a question:
   - Your question is embedded using the same Google embedding model
   - The FAISS vector store finds the most relevant document chunks
   - These chunks are passed as context to Groq's Llama model
   - The model generates an answer based only on the provided context

## Performance

- Response times are tracked and displayed for each query
- FAISS provides fast similarity search even with large document collections
- Vector embeddings are cached in session state for quick subsequent queries

## Limitations

- The model will only answer based on the provided context
- If information isn't in the documents, it will explicitly state it doesn't know
- Document quality and structure affect answer accuracy

## Future Enhancements

- [ ] Support for additional document formats (DOCX, TXT, etc.)
- [ ] Conversation history/memory
- [ ] Advanced filtering and metadata support
- [ ] Multiple vector store options
- [ ] Custom chunk size and overlap configuration
- [ ] Batch query processing

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]

