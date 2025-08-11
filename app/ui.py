import sys
import os

# Add the project root directory to sys.path as the very first thing
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Now import other modules
import streamlit as st
from dotenv import load_dotenv
from app.core import create_rag_chain

# Load environment variables
load_dotenv()

# Check for Google API Key
if not os.getenv("GOOGLE_API_KEY"):
    st.error("Google API Key not found. Please set it in your .env file.")
    st.stop()

# --- Streamlit App Interface ---

st.set_page_config(page_title="Chat with your PDF 📄", layout="wide")

st.title("Chat with your PDF 📄")
st.write("Upload a PDF document and ask any questions about its content.")

# Initialize session state for the chain
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# Sidebar for PDF upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        if st.button("Process Document"):
            with st.spinner("Processing document... This may take a moment."):
                # Save the uploaded file temporarily
                temp_file_path = os.path.join("C:/Users/Aagam/rag_project", uploaded_file.name)

                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Create and store the RAG chain in session state
                st.session_state.rag_chain = create_rag_chain(temp_file_path)
                
                # Clean up the temporary file
                os.remove(temp_file_path)
                
                st.success("Document processed! You can now ask questions.")

# Main chat interface
st.header("Ask a Question")

if st.session_state.rag_chain is None:
    st.warning("Please upload and process a document first.")
else:
    user_question = st.text_input("What would you like to know?")

    if user_question:
        with st.spinner("Thinking..."):
            result = st.session_state.rag_chain({"query": user_question})
            
            # Display the answer
            st.subheader("Answer")
            st.write(result["result"])
            
            # Display source documents as an expander
            with st.expander("Show Sources"):
                for source in result["source_documents"]:
                    st.write(f"**Page {source.metadata.get('page', 'N/A')}:**")
                    st.write(source.page_content)
                    st.write("---")
