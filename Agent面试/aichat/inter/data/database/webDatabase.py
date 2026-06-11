from typing import List, Optional
from docx import Document
import chromadb
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("BAAI/bge-large-zh-v1.5")

def split_docx_into_paragraphs(doc_file: str) -> List[str]:
    """
    读取 docx 文件并按段落切分
    """
    document = Document(doc_file)

    paragraphs = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:  # 去掉空段落
            paragraphs.append(text)

    return paragraphs


def embed_chunk(chunk: str) -> List[float]:
  embedding = model.encode(chunk)
  return embedding.tolist()

client = chromadb.PersistentClient(path="aichat/inter/data/database/chroma_db")
DEFAULT_COLLECTION_NAME = "web_database"


def get_collection(collection_name: str = DEFAULT_COLLECTION_NAME):
  """获取（不存在则创建）指定 collection。"""
  return client.get_or_create_collection(collection_name)


# 兼容历史代码：默认集合对象
collection = get_collection(DEFAULT_COLLECTION_NAME)


def create_collection(collection_name: str):
  """显式创建/获取指定 collection。"""
  return get_collection(collection_name)


def save_embeddings(
  chunks: List[str],
  embeddings: List[List[float]],
  collection_name: str = DEFAULT_COLLECTION_NAME,
  ids: Optional[List[str]] = None
):
  target_collection = get_collection(collection_name)

  # 默认使用当前集合的末尾偏移，避免重复写入时ID冲突
  if ids is None:
    start = target_collection.count()
    ids = [str(start + i) for i in range(len(chunks))]

  target_collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=ids
  )


def create_database(docx_path: str, collection_name: str = DEFAULT_COLLECTION_NAME):
  chunks = split_docx_into_paragraphs(docx_path)
  embeddings = [embed_chunk(chunk) for chunk in chunks]
  save_embeddings(chunks, embeddings, collection_name=collection_name)


def retrieve(query: str, top_k: int = 5, collection_name: str = DEFAULT_COLLECTION_NAME):
  target_collection = get_collection(collection_name)
  query_vector = embed_chunk(query)
  results = target_collection.query(
    query_embeddings=[query_vector],
    n_results=top_k
  )
  return results


def get_by_id(doc_id: str, collection_name: str = DEFAULT_COLLECTION_NAME):
    target_collection = get_collection(collection_name)
    result = target_collection.get(
        ids=[doc_id]
    )
    return result


def list_collections() -> List[str]:
  """列出当前数据库中的所有 collection 名称。"""
  return [c.name for c in client.list_collections()]

if __name__ == "__main__":
  # 使用默认集合
  # create_database("aichat\inter\data\database\webfrontend.docx", collection_name="web_frontend_questions")
  # create_database("aichat\inter\data\database\Javabackend.docx", collection_name="java_backend_questions")

  front_res = retrieve("谈谈你对 HTML5 语义化的理解？", collection_name="web_frontend_questions")
  print(front_res)
