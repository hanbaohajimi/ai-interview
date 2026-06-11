# tools/model_cache.py
import os
import json
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)

class ModelCacheManager:
    """模型缓存管理器"""
    
    def __init__(self, cache_dir: str = "data/model_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_info_file = self.cache_dir / "cache_info.json"
        self._load_cache_info()
        
        # 设置环境变量，让sentence_transformers使用我们的缓存目录
        self._setup_cache_environment()
    
    def _setup_cache_environment(self):
        """设置缓存环境变量"""
        # 设置HuggingFace缓存目录
        cache_path = str(self.cache_dir / "huggingface")
        os.environ.setdefault('HF_HOME', cache_path)
        os.environ.setdefault('TRANSFORMERS_CACHE', cache_path)
        
        # 设置Torch缓存目录
        torch_cache_path = str(self.cache_dir / "torch")
        os.environ.setdefault('TORCH_HOME', torch_cache_path)
        
        logger.info(f"设置模型缓存目录: {cache_path}")
    
    def _load_cache_info(self):
        """加载缓存信息"""
        if self.cache_info_file.exists():
            try:
                with open(self.cache_info_file, 'r', encoding='utf-8') as f:
                    self.cache_info = json.load(f)
                logger.info(f"加载模型缓存信息: {len(self.cache_info)} 个模型")
            except Exception as e:
                logger.error(f"加载缓存信息失败: {e}")
                self.cache_info = {}
        else:
            self.cache_info = {}
    
    def _save_cache_info(self):
        """保存缓存信息"""
        try:
            with open(self.cache_info_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache_info, f, ensure_ascii=False, indent=2)
            logger.info("保存模型缓存信息")
        except Exception as e:
            logger.error(f"保存缓存信息失败: {e}")
    
    def get_model_path(self, model_name: str) -> Optional[Path]:
        """获取模型的本地缓存路径"""
        if model_name in self.cache_info:
            model_path = self.cache_dir / self.cache_info[model_name]["local_path"]
            if model_path.exists():
                logger.info(f"找到本地缓存模型: {model_name} -> {model_path}")
                return model_path
            else:
                logger.warning(f"本地缓存模型不存在: {model_path}")
                # 清理无效的缓存信息
                del self.cache_info[model_name]
                self._save_cache_info()
        return None
    
    def set_model_path(self, model_name: str, local_path: str):
        """设置模型的本地缓存路径"""
        self.cache_info[model_name] = {
            "local_path": local_path,
            "cached_at": str(Path(local_path).stat().st_mtime) if Path(local_path).exists() else None
        }
        self._save_cache_info()
        logger.info(f"设置模型缓存路径: {model_name} -> {local_path}")
    
    def is_model_cached(self, model_name: str) -> bool:
        """检查模型是否已缓存"""
        model_path = self.get_model_path(model_name)
        return model_path is not None and model_path.exists()
    
    def get_cache_status(self) -> dict:
        """获取缓存状态信息"""
        return {
            "cache_dir": str(self.cache_dir),
            "cached_models": list(self.cache_info.keys()),
            "cache_info": self.cache_info
        }

# 全局缓存管理器实例
_cache_manager = None

def get_cache_manager() -> ModelCacheManager:
    """获取全局缓存管理器实例"""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = ModelCacheManager()
    return _cache_manager
