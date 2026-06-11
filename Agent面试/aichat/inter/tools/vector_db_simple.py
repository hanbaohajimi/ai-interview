# tools/vector_db_simple.py
import os
import json
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import faiss
import pickle
from datetime import datetime

class SimpleVectorDatabase:
    """简化的向量数据库，不依赖网络下载模型"""
    
    def __init__(self, db_path: str = "data/vector_db"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # 使用简单的随机向量生成器
        self.model = self._create_simple_model()
        self.dimension = 384
        
        # 初始化FAISS索引
        self.index = faiss.IndexFlatIP(self.dimension)
        
        # 存储文档信息
        self.documents = []
        self.doc_metadata = []
        
        # 加载已存在的数据库
        self._load_database()
    
    def _create_simple_model(self):
        """创建简单的向量生成模型"""
        class SimpleModel:
            def __init__(self):
                self.dimension = 384
                print(f" 简单模型创建成功，维度: {self.dimension}")
            
            def encode(self, texts, **kwargs):
                if isinstance(texts, str):
                    texts = [texts]
                
                # 生成基于文本内容的向量
                vectors = []
                for text in texts:
                    # 使用文本的哈希值作为随机种子，确保相同文本生成相同向量
                    seed = hash(text) % (2**32)
                    np.random.seed(seed)
                    vector = np.random.normal(0, 1, self.dimension)
                    # 归一化
                    vector = vector / np.linalg.norm(vector)
                    vectors.append(vector)
                
                return np.array(vectors)
        
        return SimpleModel()
    
    def _load_database(self):
        """加载已存在的向量数据库"""
        index_path = self.db_path / "index.faiss"
        docs_path = self.db_path / "documents.pkl"
        meta_path = self.db_path / "metadata.pkl"
        
        if index_path.exists() and docs_path.exists() and meta_path.exists():
            try:
                # 加载FAISS索引
                self.index = faiss.read_index(str(index_path))
                
                # 加载文档和元数据
                with open(docs_path, 'rb') as f:
                    self.documents = pickle.load(f)
                with open(meta_path, 'rb') as f:
                    self.doc_metadata = pickle.load(f)
                    
                print(f"加载向量数据库: {len(self.documents)} 个文档")
            except Exception as e:
                print(f"加载数据库失败: {e}")
                self._initialize_empty_db()
        else:
            self._initialize_empty_db()
    
    def _initialize_empty_db(self):
        """初始化空数据库"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        self.doc_metadata = []
    
    def _save_database(self):
        """保存向量数据库"""
        try:
            # 保存FAISS索引
            faiss.write_index(self.index, str(self.db_path / "index.faiss"))
            
            # 保存文档和元数据
            with open(self.db_path / "documents.pkl", 'wb') as f:
                pickle.dump(self.documents, f)
            with open(self.db_path / "metadata.pkl", 'wb') as f:
                pickle.dump(self.doc_metadata, f)
                
            print(f"保存向量数据库: {len(self.documents)} 个文档")
        except Exception as e:
            print(f"保存数据库失败: {e}")
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None) -> str:
        """添加文档到向量数据库"""
        if not text.strip():
            return ""
            
        # 生成文档ID
        doc_id = hashlib.md5(text.encode()).hexdigest()
        
        # 检查是否已存在
        for i, meta in enumerate(self.doc_metadata):
            if meta.get("doc_id") == doc_id:
                print(f"文档已存在: {doc_id[:8]}")
                return doc_id
        
        # 生成向量
        vector = self.model.encode([text])
        vector = vector / np.linalg.norm(vector, axis=1, keepdims=True)  # 归一化
        
        # 添加到索引
        self.index.add(vector.astype('float32'))
        
        # 存储文档和元数据
        self.documents.append(text)
        self.doc_metadata.append({
            "doc_id": doc_id,
            "timestamp": datetime.now().isoformat(),
            **(metadata or {})
        })
        
        # 保存数据库
        self._save_database()
        
        print(f"添加文档: {doc_id[:8]} - {text[:50]}...")
        return doc_id
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """搜索相似文档"""
        if not query.strip() or len(self.documents) == 0:
            return []
        
        # 生成查询向量
        query_vector = self.model.encode([query])
        query_vector = query_vector / np.linalg.norm(query_vector, axis=1, keepdims=True)
        
        # 搜索
        scores, indices = self.index.search(query_vector.astype('float32'), min(top_k, len(self.documents)))
        
        # 构建结果
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.documents):
                results.append({
                    "rank": i + 1,
                    "score": float(score),
                    "text": self.documents[idx],
                    "metadata": self.doc_metadata[idx]
                })
        
        return results
    
    def get_document_count(self) -> int:
        """获取文档数量"""
        return len(self.documents)
    
    def clear_database(self):
        """清空数据库"""
        self._initialize_empty_db()
        self._save_database()
        print("数据库已清空")

# 创建全局实例
vector_db = SimpleVectorDatabase()

