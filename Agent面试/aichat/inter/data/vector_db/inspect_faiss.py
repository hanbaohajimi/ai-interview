#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
查看 index.faiss 向量索引的内容
运行方式: 在项目根目录执行 python aichat/inter/data/vector_db/inspect_faiss.py
或在 vector_db 目录下执行: python inspect_faiss.py (需设置 PYTHONPATH)
"""

import sys
from pathlib import Path

# 添加 inter 目录到路径，以便导入 faiss
inter_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(inter_root))

try:
    import faiss
    import numpy as np
    import pickle
except ImportError as e:
    print(f"缺少依赖: {e}")
    print("请安装: pip install faiss-cpu numpy")
    sys.exit(1)


def inspect_faiss_index():
    """查看 FAISS 索引内容"""
    db_path = Path(__file__).resolve().parent
    index_path = "aichat/inter/data/vector_db/index.faiss"
    docs_path = db_path / "documents.pkl"
    meta_path = db_path / "metadata.pkl"

    print("=" * 60)
    print("FAISS 索引检查工具")
    print("=" * 60)
    print(f"索引路径: {index_path}")
    print()

    # 1. 加载 FAISS 索引
    try:
        index = faiss.read_index(str(index_path))
    except Exception as e:
        print(f"加载 FAISS 索引失败: {e}")
        return

    # 2. 基本信息
    print("【FAISS 索引基本信息】")
    print("-" * 40)
    print(f"  向量数量 (ntotal):     {index.ntotal}")
    print(f"  向量维度 (d):         {index.d}")
    print(f"  索引类型:             {type(index).__name__}")
    print(f"  是否训练:             {index.is_trained}")
    print()

    # 3. 向量内容预览（前几条）
    if index.ntotal > 0:
        print("【向量内容预览】")
        print("-" * 40)
        # 获取所有向量（IndexFlatIP 支持 reconstruct）
        try:
            n_show = min(3, index.ntotal)
            for i in range(n_show):
                vec = index.reconstruct(i)
                print(f"  向量 [{i}]: 维度={len(vec)}, 前5维={vec[:5].tolist()}, 范数≈{np.linalg.norm(vec):.4f}")
        except Exception as e:
            print(f"  无法重建向量: {e}")
        print()

    # 4. 文档与元数据（如果存在）
    if docs_path.exists() and meta_path.exists():
        print("【关联文档内容】")
        print("-" * 40)
        try:
            with open(docs_path, "rb") as f:
                documents = pickle.load(f)
            with open(meta_path, "rb") as f:
                metadata = pickle.load(f)

            print(f"  文档数量: {len(documents)}")
            print(f"  元数据数量: {len(metadata)}")
            print()

            for i in range(min(5, len(documents))):
                doc = documents[i] if i < len(documents) else "(无)"
                meta = metadata[i] if i < len(metadata) else {}
                doc_preview = (doc[:80] + "...") if isinstance(doc, str) and len(doc) > 80 else doc
                print(f"  [{i}] doc_id={meta.get('doc_id', 'N/A')[:12]}...")
                print(f"      内容: {doc_preview}")
                print(f"      元数据: {meta}")
                print()
        except Exception as e:
            print(f"  加载 documents.pkl / metadata.pkl 失败: {e}")
    else:
        print("【关联文档】")
        print("-" * 40)
        print(f"  documents.pkl 存在: {docs_path.exists()}")
        print(f"  metadata.pkl 存在: {meta_path.exists()}")
        print("  (仅 index.faiss 时，无法显示对应文本内容)")

    print("=" * 60)


if __name__ == "__main__":
    inspect_faiss_index()
