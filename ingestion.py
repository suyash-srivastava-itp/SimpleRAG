from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter


def ingest_data(dir):
    documents = SimpleDirectoryReader(dir).load_data(show_progress=True)
    return documents

def doc_splitter():
    text_splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50, separator="\n")
    return text_splitter