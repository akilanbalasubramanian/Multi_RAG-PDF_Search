
import os
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

# LangSmith automatic tracing

os.environ["LANGSMITH_TRACING"] = "true"

os.environ["LANGSMITH_PROJECT"] = (
    "Multi-PDF-RAG-Project"
)

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

load_dotenv()

def shutdown_server():

    # Stop the complete Streamlit process
    os._exit(0)



# ==========================================
# 2. INITIALIZE SESSION STATE
# ==========================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "index_signature" not in st.session_state:
    st.session_state.index_signature = None


# ==========================================
# 3. INITIALIZE OPENAI MODELS
# ==========================================

@st.cache_resource
def get_embeddings():

    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )


@st.cache_resource
def get_llm():

    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )


# ==========================================
# 4. PDF PROCESSING FUNCTION
# ==========================================

def process_pdf(uploaded_file):

    documents = []

    # Create a temporary PDF file
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getbuffer())
        temp_path = temp_file.name

    try:

        # Load PDF
        loader = PyPDFLoader(temp_path)

        pages = loader.load()

        # Preserve original filename and page number
        for page in pages:

            page.metadata["source"] = uploaded_file.name

            # PyPDFLoader uses zero-based page numbering
            page.metadata["page"] = (
                page.metadata.get("page", 0) + 1
            )

        documents.extend(pages)

    finally:

        # Delete temporary PDF
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return documents


# ==========================================
# 5. TEXT CHUNKING FUNCTION
# ==========================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ==========================================
# 6. BUILD VECTOR DATABASE
# ==========================================

def build_vector_database(uploaded_files):

    all_documents = []

    progress = st.progress(0)
    status = st.empty()

    total_files = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):

        status.info(
            f"Processing {uploaded_file.name}..."
        )

        documents = process_pdf(uploaded_file)

        all_documents.extend(documents)

        progress.progress(
            int((index + 1) / total_files * 40)
        )

    if not all_documents:
        raise ValueError(
            "No readable text found in uploaded PDFs."
        )

    status.info("Splitting documents into chunks...")

    chunks = split_documents(all_documents)

    if not chunks:
        raise ValueError(
            "No text chunks were generated."
        )

    progress.progress(50)

    status.info("Generating embeddings and building FAISS database...")

    embeddings = get_embeddings()

    # All PDF chunks are stored in one FAISS database
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    progress.progress(100)

    status.success("Vector database created successfully!")

    return vector_store, chunks


# ==========================================
# 7. GENERATE INDEX SIGNATURE
# ==========================================

def get_files_signature(files):

    file_hashes = []

    for file in files:

        content_hash = hashlib.sha256(
            file.getvalue()
        ).hexdigest()

        file_hashes.append(
            f"{file.name}:{content_hash}"
        )

    return hashlib.sha256(
        "|".join(file_hashes).encode()
    ).hexdigest()


# ==========================================
# 8. RAG QUESTION ANSWERING FUNCTION
# ==========================================

def ask_question(question):

    vector_store = st.session_state.vector_store

    # Retrieve relevant document chunks
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "I could not find relevant information "
            "in the uploaded documents."
        ), []

    # Prepare context with source information
    context_parts = []

    for index, doc in enumerate(retrieved_docs, start=1):

        source = doc.metadata.get(
            "source", "Unknown document"
        )

        page = doc.metadata.get(
            "page", "Unknown"
        )

        context_parts.append(
            f"""
            DOCUMENT {index}

            Source: {source}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # Define prompt
    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a professional PDF document assistant.

            Answer the user's question using ONLY the
            information provided in the retrieved context.

            Follow these rules:

            1. Give clear and accurate answers.

            2. Do not invent information.

            3. If the answer is unavailable in the
               documents, clearly say so.

            4. If two or more documents contain
               conflicting information, explain the
               disagreement and identify both sources.

            5. Do not silently choose one conflicting
               answer.

            6. Use a professional and easy-to-understand
               writing style.

            7. Mention relevant source filenames and
               page numbers in your answer.

            Retrieved Context:

            {context}
            """
        ),

        (
            "human",
            "{question}"
        )

    ])

    # Initialize ChatOpenAI
    llm = get_llm()

    # Create LangChain chain
    chain = prompt | llm

    # Generate answer
    response = chain.invoke({

        "context": context,
        "question": question

    })

    return response.content, retrieved_docs


# ==========================================
# 9. APPLICATION HEADER
# ==========================================

st.title("📚 Multi-PDF RAG Assistant")

st.markdown(
    """
    Upload multiple PDF documents and ask questions
    across all your documents using AI.

    **Technology:** LangChain | Streamlit | FAISS |
    OpenAI Embeddings | ChatOpenAI
    """
)

st.divider()


# ==========================================
# 10. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:

    st.header("📂 Document Management")

    uploaded_files = st.file_uploader(
        "Upload multiple PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.write("### Uploaded Documents")

        for file in uploaded_files:

            st.write(f"📄 {file.name}")

        st.divider()

        if st.button(
            "🚀 Build Vector Database",
            use_container_width=True
        ):

            signature = get_files_signature(
                uploaded_files
            )

            try:

                with st.spinner(
                    "Building your document index..."
                ):

                    # Build the combined database
                    store, chunks = build_vector_database(
                        uploaded_files
                    )

                    # Save in session state
                    st.session_state.vector_store = store

                    st.session_state.total_chunks = len(
                        chunks
                    )

                    st.session_state.indexed_files = [
                        file.name for file in uploaded_files
                    ]

                    st.session_state.index_signature = signature

                    # Clear previous chat
                    st.session_state.chat_history = []

                st.success(
                    f"Successfully indexed {len(chunks)} chunks!"
                )

            except Exception as e:

                st.error(
                    f"Error building database: {str(e)}"
                )

    st.divider()

    # Clear database
    if st.button(
        "🗑️ Clear Database & Chat",
        use_container_width=True
    ):

        st.session_state.vector_store = None

        st.session_state.chat_history = []

        st.session_state.indexed_files = []

        st.session_state.total_chunks = 0

        st.session_state.index_signature = None

        st.rerun()
        st.divider()

    # Exit Application
    
    if st.button(
        "Exit Application",
        use_container_width=True,
        type="primary"
    ):

        shutdown_server()


# ==========================================
# 11. DASHBOARD METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "PDF Documents",
        len(st.session_state.indexed_files)
    )

with col2:

    st.metric(
        "Total Chunks",
        st.session_state.total_chunks
    )

with col3:

    status = (
        "Ready"
        if st.session_state.vector_store is not None
        else "Not Built"
    )

    st.metric(
        "Database Status",
        status
    )


# ==========================================
# 12. DISPLAY INDEXED DOCUMENTS
# ==========================================

if st.session_state.indexed_files:

    with st.expander("📁 View Indexed Documents"):

        for filename in st.session_state.indexed_files:

            st.write(f"📄 {filename}")


st.divider()


# ==========================================
# 13. CHAT INTERFACE
# ==========================================

st.subheader("💬 Ask Questions About Your PDFs")

if st.session_state.vector_store is None:

    st.info(
        "Please upload your PDF documents and "
        "click Build Vector Database to get started."
    )

else:

    # Display chat history
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):

            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.markdown(chat["answer"])

            with st.expander("📚 View Sources"):

                for source in chat["sources"]:

                    st.caption(
                        f"📄 {source['file']} | "
                        f"Page {source['page']}"
                    )

    # Accept user question
    question = st.chat_input(
        "Ask something about your PDF documents..."
    )

    if question:

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    answer, source_docs = ask_question(
                        question
                    )

                    # Remove duplicate source references
                    unique_sources = {}

                    for doc in source_docs:

                        filename = doc.metadata.get(
                            "source", "Unknown"
                        )

                        page = doc.metadata.get(
                            "page", "Unknown"
                        )

                        key = (filename, page)

                        unique_sources[key] = {
                            "file": filename,
                            "page": page
                        }

                    sources = list(
                        unique_sources.values()
                    )

                    st.markdown(answer)

                    with st.expander(
                        "📚 View Sources"
                    ):

                        for source in sources:

                            st.caption(
                                f"📄 {source['file']} | "
                                f"Page {source['page']}"
                            )

                    # Save conversation
                    st.session_state.chat_history.append({

                        "question": question,

                        "answer": answer,

                        "sources": sources

                    })

                except Exception as e:

                    st.error(
                        f"Unable to generate answer: {str(e)}"
                    )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Multi-PDF RAG Assistant | "
    "Powered by LangChain, FAISS and OpenAI"
)
