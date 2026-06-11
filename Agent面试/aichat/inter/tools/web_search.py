# tools/web_search.py
import requests
import json
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from bs4 import BeautifulSoup
import time
from urllib.parse import quote_plus, urlparse, parse_qs, unquote
# 尝试导入原始向量数据库，如果失败则使用简化版本
try:
    from tools.vector_db import vector_db
    print("使用原始向量数据库")
except Exception as e:
    print(f"原始向量数据库加载失败: {e}")
    print("使用简化向量数据库")
    from tools.vector_db_simple import vector_db

class WebSearcher:
    def __init__(self):
        # 可以配置多个搜索引擎
        self.search_engines = {
            "duckduckgo": "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
            "searx": "https://searx.be/search?q={}&format=json&categories=general"
        }
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    def search_duckduckgo(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """使用DuckDuckGo搜索"""
        try:
            url = self.search_engines["duckduckgo"].format(quote_plus(query))
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results = []
                
                # DuckDuckGo即时答案
                if data.get("Abstract"):
                    results.append({
                        "title": data.get("AbstractText", ""),
                        "url": data.get("AbstractURL", ""),
                        "content": data.get("Abstract", ""),
                        "source": "duckduckgo_instant"
                    })
                
                # 相关主题
                for topic in data.get("RelatedTopics", [])[:max_results]:
                    if isinstance(topic, dict) and topic.get("Text"):
                        results.append({
                            "title": topic.get("Text", "")[:100],
                            "url": topic.get("FirstURL", ""),
                            "content": topic.get("Text", ""),
                            "source": "duckduckgo_related"
                        })
                
                return results[:max_results]
            
        except Exception as e:
            print(f"DuckDuckGo搜索失败: {e}")
        
        return []
    
    def search_web_fallback(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """备用搜索方法"""
        try:
            url = self.search_engines["searx"].format(quote_plus(query))
            response = requests.get(url, headers=self.headers, timeout=10)

            if response.status_code == 200:
                data = response.json()
                results = []
                for item in data.get("results", [])[:max_results]:
                    results.append({
                        "title": item.get("title", "")[:100],
                        "url": item.get("url", ""),
                        "content": item.get("content", "") or item.get("title", ""),
                        "source": "searx"
                    })
                return results
        except Exception as e:
            print(f"备用搜索失败: {e}")

        return []

    def search_duckduckgo_html(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """使用 DuckDuckGo HTML 搜索普通网页结果。"""
        try:
            url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                return []

            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            for item in soup.select(".result")[:max_results]:
                link = item.select_one(".result__title a")
                snippet = item.select_one(".result__snippet")
                if not link:
                    continue

                href = (link.get("href") or "").strip()
                parsed_href = urlparse(href)
                if "duckduckgo.com" in (parsed_href.netloc or "") and parsed_href.path.startswith("/l/"):
                    uddg = parse_qs(parsed_href.query).get("uddg", [])
                    if uddg:
                        href = unquote(uddg[0])

                title = link.get_text(" ", strip=True)
                content = snippet.get_text(" ", strip=True) if snippet else title
                if not href or not title:
                    continue

                results.append({
                    "title": title[:120],
                    "url": href,
                    "content": content,
                    "source": "duckduckgo_html"
                })

            return results
        except Exception as e:
            print(f"DuckDuckGo HTML搜索失败: {e}")

        return []

    def search_bilibili_videos(self, keyword: str, page_size: int = 5) -> List[Dict[str, Any]]:
        """通过 B 站公开搜索接口搜索视频。"""
        try:
            response = requests.get(
                "https://api.bilibili.com/x/web-interface/search/type",
                headers=self.headers,
                params={
                    "search_type": "video",
                    "keyword": keyword,
                    "page": 1,
                    "page_size": page_size,
                    "order": "totalrank",
                },
                timeout=10,
            )
            if response.status_code != 200:
                return []

            data = response.json()
            result_data = ((data or {}).get("data") or {}).get("result") or []
            results = []
            for item in result_data[:page_size]:
                bvid = item.get("bvid", "")
                arcurl = item.get("arcurl") or (f"https://www.bilibili.com/video/{bvid}" if bvid else "")
                title = BeautifulSoup(item.get("title", ""), "html.parser").get_text(" ", strip=True)
                description = BeautifulSoup(item.get("description", ""), "html.parser").get_text(" ", strip=True)
                if not arcurl or not title:
                    continue

                results.append({
                    "title": title,
                    "url": arcurl,
                    "content": description,
                    "source": "bilibili_api",
                    "bvid": bvid,
                })

            return results
        except Exception as e:
            print(f"B站搜索失败: {e}")

        return []
    
    def extract_page_content(self, url: str) -> str:
        """提取网页内容"""
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # 移除脚本和样式
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # 提取文本
                text = soup.get_text()
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                
                return text[:2000]  # 限制长度
        except Exception as e:
            print(f"提取网页内容失败: {e}")
        
        return ""

# 全局搜索实例
web_searcher = WebSearcher()


def _format_search_results(query: str, results: List[Dict[str, Any]]) -> str:
    """格式化搜索结果，显式返回标题、链接和摘要。"""
    if not results:
        return f"未找到关于'{query}'的有用信息。"

    lines = [f"关于“{query}”找到 {len(results)} 条可参考资料："]
    for i, result in enumerate(results, 1):
        metadata = result.get("metadata", {}) if isinstance(result, dict) else {}
        title = metadata.get("title") or result.get("title") or f"参考资料{i}"
        url = metadata.get("url") or result.get("url") or ""
        content = (
            result.get("document")
            or result.get("content")
            or result.get("text")
            or ""
        )

        lines.append(f"{i}. 标题：{title}")
        if url:
            lines.append(f"   链接：{url}")
        if content:
            lines.append(f"   摘要：{content[:180]}...")

    return "\n".join(lines)


def _normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    metadata = result.get("metadata", {}) if isinstance(result, dict) else {}
    return {
        "title": metadata.get("title") or result.get("title") or "",
        "url": metadata.get("url") or result.get("url") or "",
        "content": result.get("document") or result.get("content") or result.get("text") or "",
        "source": metadata.get("search_engine") or result.get("source") or "unknown",
        "bvid": result.get("bvid") or metadata.get("bvid") or "",
    }


def _dedupe_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped = []
    seen = set()
    for result in results:
        normalized = _normalize_result(result)
        key = normalized["url"] or normalized["bvid"] or normalized["title"]
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped


def _is_bilibili_url(url: str) -> bool:
    hostname = (urlparse(url).netloc or "").lower()
    return "bilibili.com" in hostname or "b23.tv" in hostname


def _score_official_doc(topic: str, result: Dict[str, Any]) -> int:
    title = (result.get("title") or "").lower()
    url = (result.get("url") or "").lower()
    content = (result.get("content") or "").lower()
    hostname = (urlparse(url).netloc or "").lower()
    path = urlparse(url).path or ""
    tokens = [token.lower() for token in topic.replace("/", " ").replace("-", " ").split() if len(token) > 1]

    if not url or _is_bilibili_url(url):
        return -100

    score = 0
    if url.startswith("https://"):
        score += 3
    if any(word in hostname for word in ["docs", "developer", "developers", "dev", "reference", "guide", "mozilla", "vuejs", "react", "typescriptlang", "python", "java"]):
        score += 8
    if any(word in title or word in content for word in ["official", "documentation", "docs", "guide", "reference", "handbook", "教程", "文档"]):
        score += 5
    if len(path.strip("/")) > 1:
        score += 2
    score += sum(2 for token in tokens if token in title or token in url or token in content)
    return score


def _pick_best_result(topic: str, candidates: List[Dict[str, Any]], scorer) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None

    scored = sorted(
        ((scorer(topic, item), item) for item in candidates),
        key=lambda pair: pair[0],
        reverse=True,
    )
    best_score, best_item = scored[0]
    if best_score < 0:
        return None
    return best_item

@tool  
def search_and_save_tool(query: str, max_results: int = 3) -> str:
    """
    搜索网络信息并保存到向量数据库
    
    Args:
        query: 搜索查询
        max_results: 最大结果数
    
    Returns:
        搜索结果摘要
    """
    print(f"开始搜索: {query}")
    
    # 先在向量数据库中搜索
    try:
        existing_results = vector_db.search(query, top_k=3, threshold=0.8)
    except TypeError:
        existing_results = vector_db.search(query, top_k=3)
    if existing_results:
        print(f"在数据库中找到 {len(existing_results)} 个相关结果")
        return _format_search_results(query, existing_results[:max_results])
    
    # 数据库中没有找到，进行网络搜索
    print("在网络中搜索...")
    search_results = web_searcher.search_duckduckgo(query, max_results)
    
    if not search_results:
        search_results = web_searcher.search_web_fallback(query, max_results)
    
    # 保存搜索结果到数据库
    saved_results = []
    for result in search_results:
        content = result.get("content", "")
        if content.strip():
            # 添加到向量数据库
            doc_id = vector_db.add_document(
                text=content,
                metadata={
                    "source": "web_search",
                    "query": query,
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "search_engine": result.get("source", "unknown")
                }
            )
            saved_results.append({
                "doc_id": doc_id,
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "content": content,
                "source": result.get("source", "unknown")
            })
    
    if saved_results:
        return _format_search_results(query, saved_results)
    else:
        return f"未找到关于'{query}'的有用信息。"


@tool
def search_bilibili_video_tool(topic: str) -> str:
    """
    搜索与知识点相关的 B 站视频，不写入数据库。

    Args:
        topic: 具体知识点

    Returns:
        JSON 字符串，包含 best_match 和 candidates
    """
    print(f"搜索B站视频: {topic}")
    candidates = _dedupe_results(web_searcher.search_bilibili_videos(topic, page_size=5))
    for index, item in enumerate(candidates[:5], 1):
        print(f"  {index}. {item.get('title', '')}")
        print(f"     {item.get('url', '')}")

    best_match = candidates[0] if candidates else None
    print("B站视频命中:", json.dumps(best_match, ensure_ascii=False) if best_match else "None")
    return json.dumps({
        "topic": topic,
        "best_match": best_match,
        "candidates": candidates[:5],
    }, ensure_ascii=False)


@tool
def search_official_doc_tool(topic: str) -> str:
    """
    搜索与知识点相关的官方文档或权威文档，不写入数据库。

    Args:
        topic: 具体知识点

    Returns:
        JSON 字符串，包含 best_match 和 candidates
    """
    print(f"搜索官方文档: {topic}")
    queries = [
        f"{topic} 官方文档",
        f"{topic} official documentation",
        f"{topic} guide reference",
    ]
    candidates: List[Dict[str, Any]] = []
    for query in queries:
        candidates.extend(web_searcher.search_duckduckgo_html(query, max_results=5))
        candidates.extend(web_searcher.search_web_fallback(query, max_results=5))

    candidates = _dedupe_results(candidates)
    for index, item in enumerate(candidates[:5], 1):
        print(f"  {index}. {item.get('title', '')}")
        print(f"     {item.get('url', '')}")

    best_match = _pick_best_result(topic, candidates, _score_official_doc)
    print("官方文档命中:", json.dumps(best_match, ensure_ascii=False) if best_match else "None")
    return json.dumps({
        "topic": topic,
        "best_match": best_match,
        "candidates": candidates[:2],
    }, ensure_ascii=False)

@tool
def query_knowledge_base_tool(query: str, threshold: float = 0.7) -> str:
    """
    查询向量数据库中的知识
    
    Args:
        query: 查询内容
        threshold: 相似度阈值
    
    Returns:
        查询结果
    """
    print(f"查询知识库: {query}")
    
    try:
        results = vector_db.search(query, top_k=5, threshold=threshold)
    except TypeError:
        results = vector_db.search(query, top_k=5)
    
    if not results:
        return f"在知识库中未找到关于'{query}'的相关信息。"
    
    response = f"在知识库中找到 {len(results)} 个相关结果：\n\n"
    for i, result in enumerate(results, 1):
        response += f"{i}. [相似度: {result['score']:.2f}]\n"
        response += f"   {result['document'][:200]}...\n\n"
    
    return response