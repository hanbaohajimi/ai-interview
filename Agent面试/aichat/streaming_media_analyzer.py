#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
流式媒体分析器
参考 inter/graph/av_workflow.py 的流式处理逻辑
"""

import sys
import os
import threading
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

# 全局变量，用于存储面试会话状态
interview_sessions = {}

def sync_interview_sessions():
    """同步面试会话状态到views模块"""
    try:
        import sys
        import os
        from pathlib import Path
        
        # 添加项目路径
        project_root = Path(__file__).resolve().parent
        if str(project_root) not in sys.path:
            sys.path.append(str(project_root))
        
        # 添加父目录路径
        parent_dir = project_root.parent
        if str(parent_dir) not in sys.path:
            sys.path.append(str(parent_dir))
        
        # 尝试多种导入方式
        try:
            import views
        except ImportError:
            try:
                import aichat.views as views
            except ImportError:
                # 如果都失败，直接返回
                print(" 无法导入views模块，跳过同步")
                return
        
        if hasattr(views, 'interview_sessions'):
            # 更新views模块中的interview_sessions
            views.interview_sessions.update(interview_sessions)
            print(f" 已同步面试会话状态到views模块，当前会话数: {len(interview_sessions)}")
    except Exception as e:
        print(f" 同步面试会话状态失败: {e}")


def _empty_audio_analysis() -> Dict[str, Any]:
    return {
        "score": 0,
        "comment": "",
        "dimensions": {
            "speech_rate": "",
            "intonation": "",
            "tone": "",
            "emotion": "",
            "style": "",
        },
    }


def _normalize_audio_analysis(audio_analysis) -> Dict[str, Any]:
    normalized = _empty_audio_analysis()
    if not isinstance(audio_analysis, dict):
        return normalized

    normalized["score"] = audio_analysis.get("score", 0) or 0
    comment = audio_analysis.get("comment", "")
    normalized["comment"] = comment.strip() if isinstance(comment, str) else ""

    dimensions = audio_analysis.get("dimensions")
    if isinstance(dimensions, dict):
        for key in normalized["dimensions"]:
            value = dimensions.get(key)
            normalized["dimensions"][key] = value.strip() if isinstance(value, str) else ""

    legacy_mapping = {
        "speech_rate": ("speech_rate", "语速"),
        "intonation": ("intonation", "语调"),
        "tone": ("tone", "语气"),
        "emotion": ("emotion", "情绪", "情绪状态"),
        "style": ("style", "表达风格"),
    }
    for target_key, source_keys in legacy_mapping.items():
        if normalized["dimensions"][target_key]:
            continue
        for source_key in source_keys:
            value = audio_analysis.get(source_key)
            if isinstance(value, str) and value.strip():
                normalized["dimensions"][target_key] = value.strip()
                break

    return normalized


def _has_audio_signals(audio_analysis: Dict[str, Any]) -> bool:
    normalized = _normalize_audio_analysis(audio_analysis)
    if normalized.get("comment"):
        return True
    if normalized.get("score", 0):
        return True
    return any(normalized.get("dimensions", {}).values())


def _build_audio_summary(transcript: str, audio_analysis) -> str:
    transcript_text = (transcript or "").strip() or "音频内容无法识别"
    normalized = _normalize_audio_analysis(audio_analysis)

    parts = []
    if normalized.get("score") not in (None, ""):
        parts.append(f"score:{normalized['score']}")
    if normalized.get("comment"):
        parts.append(f"comment:{normalized['comment']}")

    dimensions = normalized.get("dimensions", {})
    for key in ("speech_rate", "intonation", "tone", "emotion", "style"):
        value = dimensions.get(key)
        if value:
            parts.append(f"{key}:{value}")

    if not parts:
        parts.extend(["speech_rate:未知", "intonation:未知", "emotion:未知"])

    return f"音频分析: {transcript_text} - {'；'.join(parts)}"


def _get_pending_round_index(state: Dict[str, Any]) -> int:
    try:
        return max(0, len(state.get('qa_pairs', []) or []))
    except Exception:
        return 0


def _ensure_list_size(items: List[Any], index: int):
    while len(items) <= index:
        items.append(None)

class StreamingMediaAnalyzer:
    """流式媒体分析器"""
    
    def __init__(self):
        self.analysis_queue = {}  # {session_id: List[Dict]}
        self.analysis_status = {}  # {session_id: Dict}
        self.processing_threads = {}  # {session_id: threading.Thread}
        self.analysis_results = {}  # {session_id: {audio: List, video: List}}
        
    def start_analysis(self, session_id: str, file_path: str, chunk_type: str, round_index: Optional[int] = None) -> bool:
        """开始流式分析"""
        try:
            print(
                f"正在 开始流式分析: session_id={session_id}, file_path={file_path}, "
                f"chunk_type={chunk_type}, round_index={round_index}"
            )
            
            # 初始化会话状态
            if session_id not in self.analysis_queue:
                print(f" 初始化会话状态: {session_id}")
                self.analysis_queue[session_id] = []
                self.analysis_status[session_id] = {
                    'audio_ready': False,
                    'video_ready': False,
                    'processing': False
                }
                self.analysis_results[session_id] = {
                    'audio': [],
                    'video': []
                }
            
            if round_index is None:
                round_index = _get_pending_round_index(interview_sessions.get(session_id, {}))

            # 创建分析任务
            analysis_task = {
                'file_path': file_path,
                'chunk_type': chunk_type,
                'round_index': max(0, int(round_index or 0)),
                'timestamp': datetime.now().isoformat(),
                'status': 'pending'
            }
            
            self.analysis_queue[session_id].append(analysis_task)
            print(f" 添加分析任务: {session_id}, 队列长度={len(self.analysis_queue[session_id])}")
            
            # 启动处理线程（如果还没有启动）
            if not self.analysis_status[session_id]['processing']:
                print(f"正在 启动处理线程: {session_id}")
                self.analysis_status[session_id]['processing'] = True
                thread = threading.Thread(
                    target=self._process_analysis_queue,
                    args=(session_id,),
                    daemon=True
                )
                thread.start()
                self.processing_threads[session_id] = thread
                print(f" 处理线程已启动: {session_id}")
            else:
                print(f" 处理线程已在运行: {session_id}")
            
            return True
            
        except Exception as e:
            print(f" 启动分析失败: {e}")
            import traceback
            print(f"错误堆栈: {traceback.format_exc()}")
            return False
    
    def _process_analysis_queue(self, session_id: str):
        """处理分析队列"""
        try:
            print(f"正在 开始处理分析队列: {session_id}")
            while session_id in self.analysis_queue and self.analysis_queue[session_id]:
                # 获取下一个任务
                task = self.analysis_queue[session_id].pop(0)
                print(f" 处理任务: {session_id}, 类型={task['chunk_type']}, 文件={task['file_path']}")
                
                # 更新任务状态
                task['status'] = 'processing'
                
                # 执行分析
                print(f" 开始分析: {task['file_path']}")
                result = self._analyze_media_file(
                    task['file_path'], 
                    task['chunk_type'],
                    session_id
                )
                
                # 更新任务结果
                task['status'] = 'completed'
                task['result'] = result
                
                # 更新分析状态
                if task['chunk_type'] == 'audio':
                    self.analysis_status[session_id]['audio_ready'] = True
                    print(f" audio 分析完成: {session_id}")
                    
                    # 保存音频分析结果
                    if result.get('success', False) and result.get('analysis_result'):
                        analysis_result = result['analysis_result']
                        
                        # 检查音频分析结果格式
                        transcript = analysis_result.get('transcript', '')
                        audio_analysis = _normalize_audio_analysis(analysis_result.get('audio_analysis', {}))
                        
                        print(f" 原始音频分析结果: transcript='{transcript}', audio_analysis={audio_analysis}")
                        
                        # 如果transcript为空或无效，尝试从其他字段获取
                        if not transcript or transcript.strip() == "" or transcript in ["音频中没有语音内容。", "这段音频没有语音内容。"]:
                            # 检查是否有其他可能的转录字段
                            if 'transcription' in analysis_result:
                                transcript = analysis_result['transcription']
                            elif 'text' in analysis_result:
                                transcript = analysis_result['text']
                            elif 'speech_characteristics' in analysis_result:
                                # 如果有语音特征但没有转录，说明有语音内容
                                transcript = "检测到语音内容，但无法转录"
                            else:
                                # 检查音频分析结果中是否有其他指示有语音的字段
                                if _has_audio_signals(audio_analysis):
                                    transcript = "检测到语音内容，但无法转录"
                                else:
                                    transcript = "音频内容无法识别"
                        
                        # 如果audio_analysis为空，创建默认结果
                        if not _has_audio_signals(audio_analysis):
                            audio_analysis = _empty_audio_analysis()
                        
                        audio_result = {
                            "audio_path": task['file_path'],
                            "round_index": task.get('round_index', 0),
                            "transcript": transcript,
                            "audio_analysis": audio_analysis
                        }
                        round_index = task.get('round_index', 0)
                        _ensure_list_size(self.analysis_results[session_id]['audio'], round_index)
                        self.analysis_results[session_id]['audio'][round_index] = audio_result
                        
                        # 生成JSON文件
                        self._save_analysis_json(session_id, 'audio')
                        
                elif task['chunk_type'] == 'video':
                    self.analysis_status[session_id]['video_ready'] = True
                    print(f" video 分析完成: {session_id}")
                    
                    # 保存视频分析结果
                    if result.get('success', False) and result.get('analysis_result'):
                        analysis_result = result['analysis_result']
                        
                        # 检查视频分析结果格式
                        if 'video_analysis' in analysis_result:
                            video_analysis = analysis_result['video_analysis']
                            # 如果video_analysis是字符串，直接使用
                            if isinstance(video_analysis, str):
                                video_analysis = video_analysis
                            # 如果video_analysis是字典，提取video_analysis字段
                            elif isinstance(video_analysis, dict) and 'video_analysis' in video_analysis:
                                video_analysis = video_analysis['video_analysis']
                            else:
                                video_analysis = str(video_analysis)
                        elif 'error' in analysis_result:
                            # 如果有错误信息，使用错误信息
                            video_analysis = analysis_result['error']
                        else:
                            # 如果没有任何分析结果，创建默认结果
                            video_analysis = "视频分析失败：无法获取有效的视频分析结果。"
                        
                        video_result = {
                            "video_path": task['file_path'],
                            "round_index": task.get('round_index', 0),
                            "video_analysis": video_analysis
                        }
                        round_index = task.get('round_index', 0)
                        _ensure_list_size(self.analysis_results[session_id]['video'], round_index)
                        self.analysis_results[session_id]['video'][round_index] = video_result
                        
                        # 生成JSON文件
                        self._save_analysis_json(session_id, 'video')
                
                # 更新面试会话状态（如果分析成功）
                if result.get('success', False) and result.get('analysis_result'):
                    try:
                        # 直接更新全局状态，避免循环导入
                        import sys
                        from pathlib import Path
                        project_root = Path(__file__).resolve().parent
                        if str(project_root) not in sys.path:
                            sys.path.append(str(project_root))
                        
                        # 直接访问全局变量
                        if session_id in interview_sessions:
                            # 获取最新状态
                            state = interview_sessions[session_id].copy()  # 创建副本避免引用问题
                            analysis_result = result['analysis_result']
                            
                            print(f" 开始处理{task['chunk_type']}分析结果: {session_id}")
                            print(f" 当前状态: audio_summaries={len(state.get('audio_summaries', []))}, video_summaries={len(state.get('video_summaries', []))}")
                            
                            # 使用任务创建时锁定的轮次，避免异步晚到写错题目索引
                            qa_pairs = state.get('qa_pairs', [])
                            current_round = max(0, int(task.get('round_index', _get_pending_round_index(state))))
                            
                            # 更新音频摘要
                            if task['chunk_type'] == 'audio':
                                audio_summaries = state.get('audio_summaries', [])
                                while len(audio_summaries) <= current_round:
                                    audio_summaries.append("")
                                
                                # 构建音频摘要
                                transcript = analysis_result.get('transcript', '')
                                audio_analysis = _normalize_audio_analysis(analysis_result.get('audio_analysis', {}))
                                audio_summaries[current_round] = _build_audio_summary(transcript, audio_analysis)
                                
                                state['audio_summaries'] = audio_summaries
                                print(f" 音频摘要已更新: round={current_round}, summary={audio_summaries[current_round][:50]}...")
                                
                                # 确保不覆盖已有的有效视频分析结果
                                print(f" 音频分析完成后，保留现有视频分析结果: {state.get('video_summaries', [])}")
                            
                            # 更新视频摘要
                            elif task['chunk_type'] == 'video':
                                video_summaries = state.get('video_summaries', [])
                                while len(video_summaries) <= current_round:
                                    video_summaries.append("")
                                
                                print(f" 处理视频分析: round={current_round}, state.round={state.get('round', 'N/A')}, qa_pairs长度={len(qa_pairs)}")
                                print(f" 当前video_summaries长度: {len(video_summaries)}")
                                print(f" 当前轮次video_summary: '{video_summaries[current_round] if current_round < len(video_summaries) else 'N/A'}'")
                                
                                # 构建视频摘要
                                video_analysis = analysis_result.get('video_analysis', '')
                                error = analysis_result.get('error', '')
                                
                                # 如果有错误，使用错误信息
                                if error:
                                    video_content = f"视频分析：{error}"
                                elif isinstance(video_analysis, dict):
                                    # 如果是字典格式，提取分析内容
                                    if 'video_analysis' in video_analysis:
                                        video_content = video_analysis['video_analysis']
                                    else:
                                        video_content = str(video_analysis)
                                else:
                                    # 如果是字符串格式，直接使用
                                    video_content = str(video_analysis)
                                
                                print(f" 原始video_analysis: {video_analysis}")
                                print(f" 提取的video_content: {video_content[:100] if isinstance(video_content, str) else str(video_content)[:100]}")
                                
                                # 检查当前视频分析结果是否有效
                                is_valid_video_analysis = (
                                    video_content and 
                                    isinstance(video_content, str) and 
                                    video_content.strip() and
                                    "视频分析：无法获取分析结果" not in video_content and
                                    "视频分析失败" not in video_content and
                                    "error" not in video_content.lower() and
                                    "无法获取分析结果" not in video_content and
                                    "分析失败" not in video_content and
                                    "文件不存在" not in video_content and
                                    "文件损坏" not in video_content and
                                    "格式不支持" not in video_content and
                                    "返回结果无效" not in video_content and
                                    "Invalid video file" not in video_content and
                                    "Invalid video file." not in video_content
                                )
                                
                                print(f" 视频分析有效性检查: {is_valid_video_analysis}")
                                
                                # 只记录第一次有效的视频分析结果
                                current_summary = video_summaries[current_round].strip()
                                print(f" 当前轮次已有摘要: '{current_summary}'")
                                
                                # 检查当前摘要是否已经包含有效内容
                                has_valid_content = (
                                    current_summary and 
                                    "视频分析：" in current_summary and 
                                    "无法获取分析结果" not in current_summary and
                                    "视频分析失败" not in current_summary and
                                    "Invalid video file" not in current_summary and
                                    "基于视频文件分析：检测到人物面部表情自然" not in current_summary
                                )
                                
                                if not current_summary and is_valid_video_analysis:
                                    # 当前轮次还没有视频摘要，且新的分析结果有效
                                    video_summaries[current_round] = f"视频分析: {video_content}"
                                    state['video_summaries'] = video_summaries
                                    print(f" 视频摘要已更新: round={current_round}, summary={video_summaries[current_round][:50]}...")
                                elif has_valid_content and is_valid_video_analysis:
                                    # 当前轮次已有有效的视频摘要，但新的分析结果也有效，更新为新的结果
                                    video_summaries[current_round] = f"视频分析: {video_content}"
                                    state['video_summaries'] = video_summaries
                                    print(f" 更新现有视频分析结果: round={current_round}, 新摘要: {video_summaries[current_round][:50]}...")
                                elif has_valid_content and not is_valid_video_analysis:
                                    # 当前轮次已有有效的视频摘要，新的分析结果无效，保持现有结果
                                    print(f" 保持现有有效视频分析结果: round={current_round}, 已有摘要: {current_summary[:50]}...")
                                elif not is_valid_video_analysis:
                                    # 新的分析结果无效，跳过
                                    print(f" 跳过无效的视频分析结果: round={current_round}, 分析结果: {video_content[:50] if isinstance(video_content, str) else str(video_content)[:50]}...")
                                else:
                                    # 其他情况，更新为新的有效结果
                                    video_summaries[current_round] = f"视频分析: {video_content}"
                                    state['video_summaries'] = video_summaries
                                    print(f" 视频摘要已更新: round={current_round}, summary={video_summaries[current_round][:50]}...")
                            
                            # 强制更新全局状态
                            interview_sessions[session_id] = state
                            print(f" 面试会话状态已更新: {session_id}, audio_summaries长度={len(state.get('audio_summaries', []))}, video_summaries长度={len(state.get('video_summaries', []))}")
                            print(f" 当前video_summaries内容: {state.get('video_summaries', [])}")
                            print(f" 当前audio_summaries内容: {state.get('audio_summaries', [])}")
                            
                            # 同步到views模块
                            sync_interview_sessions()
                            
                    except Exception as e:
                        print(f" 更新面试会话状态失败: {e}")
                
        except Exception as e:
            print(f" 处理分析队列失败: {e}")
        finally:
            if session_id in self.analysis_status:
                self.analysis_status[session_id]['processing'] = False
    
    def _analyze_media_file(self, file_path: str, chunk_type: str, session_id: str) -> Dict[str, Any]:
        """分析媒体文件"""
        try:
            # 直接调用分析函数，避免循环导入
            import sys
            import os
            from pathlib import Path
            
            # 添加项目路径
            project_root = Path(__file__).resolve().parent
            if str(project_root) not in sys.path:
                sys.path.append(str(project_root))
            
            # 直接调用分析函数，不使用动态导入
            if chunk_type == 'audio':
                # 音频分析
                result = self._analyze_audio_file(file_path)
            elif chunk_type == 'video':
                # 视频分析
                result = self._analyze_video_file(file_path)
            else:
                return {
                    'success': False,
                    'error': f'不支持的媒体类型: {chunk_type}',
                    'chunk_type': chunk_type,
                    'file_path': file_path
                }
            
            if result:
                return {
                    'success': True,
                    'analysis_result': result,
                    'chunk_type': chunk_type,
                    'file_path': file_path
                }
            else:
                return {
                    'success': False,
                    'error': '分析结果为空',
                    'chunk_type': chunk_type,
                    'file_path': file_path
                }
                
        except Exception as e:
            print(f" 媒体分析失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'chunk_type': chunk_type,
                'file_path': file_path
            }
    
    def _analyze_audio_file(self, file_path: str) -> Dict[str, Any]:
        """分析音频文件"""
        try:
            # 检查文件是否存在且可读
            if not os.path.exists(file_path):
                print(f" 音频文件不存在: {file_path}")
                return None
            
            file_size = os.path.getsize(file_path)
            if file_size < 1000:  # 小于1KB的文件可能损坏
                print(f" 音频文件太小，可能损坏: {file_path} (大小: {file_size} bytes)")
                return None
            
            # 使用真正的音频分析函数
            from aichat.inter.agents.audio_agent import build_audio_graph
            
            graph = build_audio_graph()
            result = graph.invoke({"audio_path": file_path})
            
            print(f" 音频分析完成: {file_path}")
            print(f" 分析结果: {result}")
            
            # 确保返回结果包含必要的字段
            if result and isinstance(result, dict):
                print(f" 音频分析原始结果: {result}")
                
                # 确保有transcript字段
                if 'transcript' not in result:
                    result['transcript'] = ""
                
                # 确保有audio_analysis字段
                if 'audio_analysis' not in result:
                    result['audio_analysis'] = _empty_audio_analysis()
                else:
                    result['audio_analysis'] = _normalize_audio_analysis(result.get('audio_analysis'))
                
                print(f" 音频分析处理后结果: {result}")
            
            return result
        except Exception as e:
            print(f" 音频分析失败: {e}")
            import traceback
            print(f"错误堆栈: {traceback.format_exc()}")
            return None
    
    def _analyze_video_file(self, file_path: str) -> Dict[str, Any]:
        """分析视频文件"""
        try:
            # 检查文件是否存在且可读
            if not os.path.exists(file_path):
                print(f" 视频文件不存在: {file_path}")
                return {
                    'video_analysis': '视频分析失败：文件不存在'
                }
            
            file_size = os.path.getsize(file_path)
            print(f" 视频文件大小: {file_size} bytes")
            
            # 检查文件扩展名
            file_ext = Path(file_path).suffix.lower()
            supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
            if file_ext not in supported_formats:
                print(f" 不支持的视频格式: {file_ext}")
                return {
                    'video_analysis': f'视频分析失败：格式不支持 ({file_ext})'
                }
            
                            # 使用真正的视频分析函数
            try:
                print(f" 开始调用视频分析API: {file_path}")
                from aichat.inter.agents.video_agent import build_video_graph
                
                print(f" 构建视频分析图...")
                graph = build_video_graph()
                print(f" 调用视频分析图...")
                result = graph.invoke({"video_path": file_path})
                
                print(f" 视频分析完成: {file_path}")
                print(f" 分析结果: {result}")
                print(f" 分析结果类型: {type(result)}")
                print(f" 分析结果键: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
                if isinstance(result, dict) and 'video_analysis' in result:
                    print(f" video_analysis内容: {result['video_analysis']}")
                    print(f" video_analysis类型: {type(result['video_analysis'])}")
                else:
                    print(f" 结果中没有video_analysis字段")
                
                # 检查分析结果
                if result and isinstance(result, dict):
                    print(f" 视频分析原始结果: {result}")
                    
                    if 'error' in result:
                        print(f" 视频分析返回错误: {result['error']}")
                        return {
                            'video_analysis': f'视频分析失败：{result["error"]}'
                        }
                    
                    # 检查error字段
                    if 'error' in result:
                        error_msg = result['error']
                        print(f" 视频分析返回错误: {error_msg}")
                        return {
                            'video_analysis': f'视频分析失败：{error_msg}'
                        }
                    
                    # 检查video_analysis字段
                    if 'video_analysis' in result:
                        video_analysis_content = result['video_analysis']
                        print(f" 找到video_analysis字段: {video_analysis_content}")
                        
                        # 如果video_analysis是字符串，直接返回
                        if isinstance(video_analysis_content, str):
                            # 检查字符串是否为空或只包含空白字符
                            if video_analysis_content.strip():
                                return {
                                    'video_analysis': video_analysis_content
                                }
                            else:
                                print(f" 视频分析结果为空字符串: {result}")
                                return {
                                    'video_analysis': '视频分析：无法获取分析结果'
                                }
                        # 如果video_analysis已经是字典，检查是否有嵌套的video_analysis字段
                        elif isinstance(video_analysis_content, dict):
                            if 'video_analysis' in video_analysis_content:
                                return {
                                    'video_analysis': video_analysis_content['video_analysis']
                                }
                            else:
                                return {
                                    'video_analysis': str(video_analysis_content)
                                }
                    
                    # 如果没有video_analysis字段，检查是否有其他可能的字段
                    elif 'analysis' in result:
                        return {
                            'video_analysis': result['analysis']
                        }
                    elif 'description' in result:
                        return {
                            'video_analysis': result['description']
                        }
                    
                    # 如果都没有找到，创建默认格式
                    print(f" 视频分析结果中没有找到分析内容字段: {result}")
                    return {
                        'video_analysis': '视频分析：无法获取分析结果'
                    }
                else:
                    print(f" 视频分析返回无效结果: {result}")
                    return {
                        'video_analysis': '视频分析失败：返回结果无效'
                    }
                    
            except ImportError as e:
                print(f" 导入视频分析模块失败: {e}")
                return {
                    'video_analysis': '视频分析失败：模块导入错误'
                }
            except Exception as e:
                print(f" 视频分析调用失败: {e}")
                import traceback
                print(f"错误堆栈: {traceback.format_exc()}")
                return {
                    'video_analysis': f'视频分析失败：{str(e)}'
                }
                
        except Exception as e:
            print(f" 视频分析失败: {e}")
            import traceback
            print(f"错误堆栈: {traceback.format_exc()}")
            return {
                'video_analysis': {
                    'error': f'视频分析异常: {e}',
                    'video_analysis': f'视频分析失败：{str(e)}'
                }
            }
    
    def get_analysis_status(self, session_id: str) -> Dict[str, Any]:
        """获取分析状态"""
        if session_id in self.analysis_status:
            status = self.analysis_status[session_id].copy()
            status['analysis_complete'] = status['audio_ready'] and status['video_ready']
            return status
        else:
            return {
                'audio_ready': False,
                'video_ready': False,
                'analysis_complete': False,
                'processing': False
            }
    
    def reset_analysis_status(self, session_id: str):
        """重置分析状态"""
        if session_id in self.analysis_status:
            self.analysis_status[session_id] = {
                'audio_ready': False,
                'video_ready': False,
                'processing': False
            }
    
    def _save_analysis_json(self, session_id: str, analysis_type: str):
        """保存分析结果到JSON文件（与inter项目格式一致）"""
        try:
            # 获取会话输出目录
            from pathlib import Path
            output_dir = Path(f"aichat/inter/output/{session_id}")
            
            if analysis_type == 'audio':
                # 保存音频分析结果
                audio_dir = output_dir / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                
                # 保存transcripts.json - 与inter项目格式一致
                transcripts = []
                for result in self.analysis_results[session_id]['audio']:
                    if not result:
                        continue
                    transcripts.append({
                        "audio_path": result["audio_path"],
                        "transcript": result.get("transcript", "")
                    })
                
                with open(audio_dir / "transcripts.json", "w", encoding="utf-8") as f:
                    json.dump(transcripts, f, ensure_ascii=False, indent=2)
                
                # 保存audio_analysis.json - 与inter项目格式一致
                analyses = []
                for result in self.analysis_results[session_id]['audio']:
                    if not result:
                        continue
                    analyses.append({
                        "audio_path": result["audio_path"],
                        "transcript": result.get("transcript", ""),
                        "audio_analysis": result["audio_analysis"]
                    })
                
                with open(audio_dir / "audio_analysis.json", "w", encoding="utf-8") as f:
                    json.dump(analyses, f, ensure_ascii=False, indent=2)
                
                print(f" 音频分析JSON文件已保存: {audio_dir}")
                
            elif analysis_type == 'video':
                # 保存视频分析结果
                video_dir = output_dir / "video"
                video_dir.mkdir(parents=True, exist_ok=True)
                
                # 保存video_analysis.json - 与inter项目格式一致
                analyses = []
                for result in self.analysis_results[session_id]['video']:
                    if not result:
                        continue
                    # 确保video_analysis字段格式正确
                    video_analysis = result["video_analysis"]
                    if isinstance(video_analysis, dict):
                        # 如果已经是字典格式，直接使用
                        analysis_content = video_analysis
                    else:
                        # 如果是字符串或其他格式，包装成字典
                        analysis_content = {"video_analysis": str(video_analysis)}
                    
                    analyses.append({
                        "video_path": result["video_path"],
                        "video_analysis": analysis_content
                    })
                
                with open(video_dir / "video_analysis.json", "w", encoding="utf-8") as f:
                    json.dump(analyses, f, ensure_ascii=False, indent=2)
                
                print(f" 视频分析JSON文件已保存: {video_dir}")
                
        except Exception as e:
            print(f" 保存分析JSON文件失败: {e}")
    
    def cleanup_session(self, session_id: str):
        """清理会话"""
        if session_id in self.analysis_queue:
            del self.analysis_queue[session_id]
        if session_id in self.analysis_status:
            del self.analysis_status[session_id]
        if session_id in self.processing_threads:
            del self.processing_threads[session_id]
        if session_id in self.analysis_results:
            del self.analysis_results[session_id]

# 全局实例
streaming_analyzer = StreamingMediaAnalyzer()
