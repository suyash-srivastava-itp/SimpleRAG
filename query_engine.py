from llama_index.core import load_index_from_storage, StorageContext
from llama_index.core.prompts import PromptTemplate
from llama_index.core import get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever

from config import Settings
from ingestion import ingest_data, doc_splitter
from vector_index import create_vector_index

import logging

logging.basicConfig(level=logging.DEBUG, filename="testlogs.log")

docs = ingest_data("./data")
splitter = doc_splitter()
create_vector_index(docs=docs, splitter=splitter)

storage_ctx = StorageContext.from_defaults(persist_dir="./vecstore")
index = load_index_from_storage(storage_context=storage_ctx)

template = """
You are a helpful assistant that helps people find information. You are particularly good at answering questions
about the content of documents. Use the following pieces of context to answer the question at the end. If you
don't know the answer, just say that you don't know, don't try to make up an answer.
\nQuestion: {query}
\nContext: {context}
\nAnswer:"""


prompt_template = PromptTemplate(template=template, template_var_mappings={"query_str" : "query", "context_str" : "context"})
retreiver = VectorIndexRetriever(index=index, similarity_top_k=5)
query_engine = RetrieverQueryEngine(retriever=retreiver, response_synthesizer= get_response_synthesizer())
query_engine.update_prompts({"response_synthesizer:text_qa_template": prompt_template})


user_query = input("Ask Your Question : ").strip().lower()

response = query_engine.query(user_query)

print(response)