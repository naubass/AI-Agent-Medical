import logging
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# set model embedding
logging.info("Setting up embedding model...")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# function create vector store
def create_vector_store(data_path: str, vector_store_path: str):
    logging.info(f"Loading documents from {data_path}...")
    loader = DirectoryLoader(data_path, glob="**/*.*", loader_cls=PyPDFLoader)
    documents = loader.load()

    logging.info("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    logging.info("Creating vector store...")
    vector_store = FAISS.from_documents(docs, embeddings)

    logging.info(f"Saving vector store to {vector_store_path}...")
    vector_store.save_local(vector_store_path)
    logging.info("Vector store created and saved successfully.")

if __name__ == "__main__":
    # create vector store for triage protocols
    create_vector_store(data_path="data/triage_protocols", vector_store_path="faiss_index_triage")
    create_vector_store(data_path="data/or_procedures", vector_store_path="faiss_index_or_procedures")

    logging.info("Vector has been created for all datasets.")


