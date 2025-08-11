import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

def create_rag_chain(pdf_path: str):
    """
    Creates a Retrieval-Augmented Generation (RAG) chain from a PDF file.

    Args:
        pdf_path (str): The path to the PDF file.

    Returns:
        RetrievalQA: A LangChain RetrievalQA object ready to answer questions.
    """
    # 1. Load the document
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # 2. Chunk the document
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # 3. Create Google Gemini embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # 4. Create a vector store (FAISS)
    vector_store = FAISS.from_documents(texts, embeddings)

    # 5. Create the prompt template
    prompt_template = """Use the following pieces of context to answer the question at the end. Provide a detailed and conversational answer. If you don't know the answer from the context, just say that you don't know, don't try to make up an answer.

    {context}

    Question: {question}
    Answer:"""
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    # 6. Create the chain
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.7)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
    )

    return qa_chain