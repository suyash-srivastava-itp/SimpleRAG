from llama_index.core import VectorStoreIndex



def create_vector_index(docs, splitter):
    doc_index = VectorStoreIndex.from_documents(documents=docs, transformations= [ splitter ])
    doc_index.storage_context.persist(persist_dir="./vecstore")

