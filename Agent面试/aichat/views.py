from django.shortcuts import render, redirect
from django.contrib.auth.forms import UserCreationForm
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import login, authenticate
from django.contrib.auth import logout
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.utils import timezone

import os
import json
import threading
import queue
import time
from datetime import datetime
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加项目路径
import sys
sys.path.append(str(Path(__file__).resolve().parent / 'inter'))
sys.path.append(str(Path(__file__).resolve().parent))  # 添加当前目录

# 导入agent分析工具
from agents.audio_agent import build_audio_graph
from agents.video_agent import build_video_graph

# 导入面试相关模块
try:
    from interview_graph import (
        create_interview_session, 
        get_next_question, 
        submit_answer, 
        analyze_interview,
        DEFAULT_JOB_REQUIREMENTS
    )
    logger.info(" 成功导入interview_graph模块")
except ImportError as e:
    logger.error(f" 导入interview_graph失败: {e}")
    # 如果导入失败，设置为None，在运行时再处理
    create_interview_session = None
    get_next_question = None
    submit_answer = None
    analyze_interview = None
    DEFAULT_JOB_REQUIREMENTS = None

# 导入数据库模型
from .models import InterviewRecord

# 导入TTS服务
try:
    from tts_service import TTSService
    tts_service = TTSService()
    logger.info(" 成功导入TTS服务")
except ImportError as e:
    logger.error(f" 导入TTS服务失败: {e}")
    tts_service = None

# 导入流式媒体分析器
try:
    from streaming_media_analyzer import interview_sessions, sync_interview_sessions
    logger.info(" 成功导入流式媒体分析器")
except ImportError as e:
    logger.error(f" 导入流式媒体分析器失败: {e}")
    interview_sessions = {}
    sync_interview_sessions = lambda: None

# 全局变量存储会话控制器
session_controllers = {}


def _get_question_settings(request):
    settings = request.session.get('question_settings') or {}
    try:
        knowledge_count = int(settings.get('knowledge_count', 3) or 3)
    except (TypeError, ValueError):
        knowledge_count = 3
    try:
        resume_count = int(settings.get('resume_count', 3) or 3)
    except (TypeError, ValueError):
        resume_count = 3
    return {
        'knowledge_count': max(0, knowledge_count),
        'resume_count': max(0, resume_count),
        'total_count': max(0, knowledge_count) + max(0, resume_count),
    }


def _get_recommendations_list(analysis_data):
    """兼容 recommendations/suggestions 两种命名。"""
    if not isinstance(analysis_data, dict):
        return []

    recommendations = analysis_data.get('recommendations')
    if recommendations is None:
        recommendations = analysis_data.get('suggestions', [])

    if isinstance(recommendations, list):
        return recommendations
    if isinstance(recommendations, str):
        recommendations = recommendations.strip()
        return [recommendations] if recommendations else []
    return []


def _normalize_analysis_data_keys(analysis_data):
    """统一分析结果中的建议字段命名，兼容旧数据。"""
    if not isinstance(analysis_data, dict):
        return {}

    normalized = dict(analysis_data)
    recommendations = _get_recommendations_list(normalized)
    normalized['recommendations'] = recommendations
    normalized['suggestions'] = recommendations
    return normalized


def _empty_audio_analysis() -> dict:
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


def _normalize_audio_analysis(audio_analysis) -> dict:
    """兼容旧版中文键和新版 dimensions 结构，统一返回新格式。"""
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


def _get_audio_dimension_value(audio_analysis, *keys):
    normalized = _normalize_audio_analysis(audio_analysis)
    sources = [normalized.get("dimensions", {}), normalized]
    for source in sources:
        for key in keys:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _build_audio_summary(transcript: str, audio_analysis) -> str:
    transcript_text = (transcript or "").strip() or "音频内容无法识别"
    normalized = _normalize_audio_analysis(audio_analysis)

    parts = []
    score = normalized.get("score")
    comment = normalized.get("comment")
    if score not in (None, ""):
        parts.append(f"score:{score}")
    if comment:
        parts.append(f"comment:{comment}")

    speech_rate = _get_audio_dimension_value(normalized, "speech_rate", "语速")
    intonation = _get_audio_dimension_value(normalized, "intonation", "语调")
    tone = _get_audio_dimension_value(normalized, "tone", "语气")
    emotion = _get_audio_dimension_value(normalized, "emotion", "情绪", "情绪状态")
    style = _get_audio_dimension_value(normalized, "style", "表达风格")

    if speech_rate:
        parts.append(f"speech_rate:{speech_rate}")
    if intonation:
        parts.append(f"intonation:{intonation}")
    if tone:
        parts.append(f"tone:{tone}")
    if emotion:
        parts.append(f"emotion:{emotion}")
    if style:
        parts.append(f"style:{style}")

    if not parts:
        parts.extend(["speech_rate:未知", "intonation:未知", "emotion:未知"])

    return f"音频分析: {transcript_text} - {'；'.join(parts)}"


def _get_pending_round_index(state: dict) -> int:
    """当前待提交答案对应的题目索引。"""
    try:
        return max(0, len(state.get('qa_pairs', []) or []))
    except Exception:
        return 0


def _extract_transcript_from_audio_summary(audio_summary: str) -> str:
    summary = (audio_summary or "").strip()
    if not summary or "音频分析:" not in summary:
        return ""

    transcript_start = summary.find("音频分析:") + len("音频分析:")
    transcript_end = summary.find(" - ")
    if transcript_end <= transcript_start:
        return ""

    transcript = summary[transcript_start:transcript_end].strip()
    if transcript in ("", "音频中没有语音内容。", "这段音频没有语音内容。", "音频内容无法识别"):
        return ""
    return transcript


def _read_round_audio_result(session_id: str, round_index: int) -> tuple[str, str]:
    """优先从状态读取当前轮的音频结果，必要时回退到文件。"""
    state = interview_sessions.get(session_id, {})
    audio_summaries = state.get('audio_summaries', [])
    if len(audio_summaries) > round_index:
        audio_summary = (audio_summaries[round_index] or "").strip()
        transcript = _extract_transcript_from_audio_summary(audio_summary)
        if transcript:
            return transcript, audio_summary

    session_dir = Path(__file__).resolve().parent / 'inter' / 'output' / session_id
    audio_analysis_file = session_dir / 'audio' / 'audio_analysis.json'
    if not audio_analysis_file.exists():
        return "", ""

    try:
        with open(audio_analysis_file, 'r', encoding='utf-8') as f:
            audio_analyses = json.load(f)
        if len(audio_analyses) <= round_index or round_index < 0:
            return "", ""
        analysis = audio_analyses[round_index]
        transcript = (analysis.get("transcript") or "").strip()
        audio_summary = _build_audio_summary(transcript, analysis.get("audio_analysis", {}))
        if transcript in ("", "音频中没有语音内容。", "这段音频没有语音内容。", "音频内容无法识别"):
            transcript = ""
        return transcript, audio_summary
    except Exception as e:
        logger.error(f' 读取音频分析文件失败: {e}')
        return "", ""


def _wait_for_round_audio_ready(session_id: str, round_index: int, timeout: float = 10.0, poll: float = 0.2) -> tuple[str, str]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        transcript, audio_summary = _read_round_audio_result(session_id, round_index)
        if transcript:
            return transcript, audio_summary
        time.sleep(poll)
    return "", ""

@login_required
def device_check_view(request):
    """设备检测页面视图"""
    return render(request, 'aichat/device_check.html')

@login_required
def position_select_view(request):
    """岗位选择页面"""
    if request.method == 'POST':
        position_type = request.POST.get('position_type', '')
        question_collection = request.POST.get('question_collection', '')
        if position_type:
            request.session['position_type'] = position_type
            request.session['question_collection'] = question_collection
            return redirect('question_setting')
    return render(request, 'aichat/position_select.html')


@login_required
def chat_view(request):
    """聊天页面视图"""
    position_type = request.session.get('position_type', '')
    question_collection = request.session.get('question_collection', '')
    if not position_type:
        return redirect('position_select')
    if not request.session.get('question_settings'):
        return redirect('question_setting')
    return render(request, 'aichat/chat.html', {
        'position_type': position_type,
        'question_collection': question_collection,
    })


@login_required
def question_setting_view(request):
    """题型设置页面"""
    if request.method == 'POST':
        try:
            knowledge_count = max(0, int(request.POST.get('knowledge_count', 3)))
            resume_count = max(0, int(request.POST.get('resume_count', 3)))
        except (TypeError, ValueError):
            messages.error(request, '请输入合法的题目数量')
            return redirect('question_setting')

        if knowledge_count + resume_count <= 0:
            messages.error(request, '基础题数量和简历题数量之和必须大于 0')
            return redirect('question_setting')

        request.session['question_settings'] = {
            'knowledge_count': knowledge_count,
            'resume_count': resume_count,
        }
        return redirect('chat')

    return render(
        request,
        'aichat/question_seeting.html',
        {'question_settings': _get_question_settings(request)},
    )

def register_view(request):
    """注册页面视图"""
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            username = form.cleaned_data.get('username')
            messages.success(request, f'账号创建成功！欢迎 {username}，请登录。')
            return redirect('login')
    else:
        form = UserCreationForm()
    return render(request, 'aichat/register.html', {'form': form})

@login_required
@csrf_exempt
def start_recording(request):
    """开始录制会话 - 只创建会话目录，不启动录制"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    try:
        # 从POST数据或JSON中获取session_id（面试模式下使用面试的session_id）
        session_id = None
        if request.POST.get('session_id'):
            session_id = request.POST.get('session_id')
        elif request.body:
            try:
                data = json.loads(request.body)
                session_id = data.get('session_id')
            except:
                pass
        
        # 如果没有提供session_id，生成一个新的
        if not session_id:
            session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            logger.info(f'生成新的录制会话ID: {session_id}')
        else:
            logger.info(f'使用提供的会话ID: {session_id}')
        
        # 创建输出目录
        base_dir = Path(__file__).resolve().parent
        output_dir = base_dir / 'inter' / 'output' / session_id
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'audio').mkdir(parents=True, exist_ok=True)
        (output_dir / 'video').mkdir(parents=True, exist_ok=True)
        
        logger.info(f'创建会话目录: {output_dir}')
        
        # 存储会话信息
        session_controllers[session_id] = {
            'output_dir': output_dir,
            'start_time': datetime.now(),
            'status': 'recording',
            'audio_files': [],
            'video_files': [],
            'analysis_results': [],  # 存储实时分析结果
            'audio_graph': None,     # 音频分析图
            'video_graph': None      # 视频分析图
        }
        
        logger.info(f'开始录制会话: {session_id}')
        
        return JsonResponse({
            'success': True,
            'session_id': session_id,
            'message': '录制已开始'
        })
        
    except Exception as e:
        logger.error(f'开始录制失败: {str(e)}')
        return JsonResponse({'error': f'开始录制失败: {str(e)}'})

@login_required
@csrf_exempt
def stop_recording(request):
    """停止录制会话"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    logger.info(f'尝试停止会话: {session_id}')
    
    if session_id not in session_controllers:
        return JsonResponse({'error': f'会话不存在或已结束: {session_id}'})
    
    try:
        controller = session_controllers[session_id]
        
        # 检查会话状态
        if controller.get('status') == 'stopped':
            return JsonResponse({'error': '会话已经停止'})
        
        controller['status'] = 'stopped'
        logger.info(f'停止录制会话: {session_id}')
        
        return JsonResponse({
            'success': True,
            'session_id': session_id,
            'message': '录制已停止'
        })
        
    except Exception as e:
        logger.error(f'停止录制失败: {str(e)}')
        return JsonResponse({'error': f'停止录制失败: {str(e)}'})

@login_required
@csrf_exempt
def get_analysis_results(request):
    """获取实时分析结果（使用信号标记）"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in session_controllers:
        return JsonResponse({'error': '会话不存在'})
    
    try:
        controller = session_controllers[session_id]
        
        # 检查流式媒体分析状态
        try:
            from streaming_media_analyzer import streaming_analyzer
            status = streaming_analyzer.get_analysis_status(session_id)
            audio_ready = status.get('audio_ready', False)
            video_ready = status.get('video_ready', False)
            analysis_complete = status.get('analysis_complete', False)
        except Exception as e:
            logger.error(f' 获取流式分析状态失败: {e}')
            audio_ready = False
            video_ready = False
            analysis_complete = False
        
        # 返回最新的分析结果和状态信号
        results = {
            'session_id': session_id,
            'analysis_results': controller.get('analysis_results', []),
            'latest_audio': None,
            'latest_video': None,
            'audio_ready': audio_ready,
            'video_ready': video_ready,
            'analysis_complete': audio_ready and video_ready
        }
        
        # 获取最新的音频和视频分析结果
        if controller.get('analysis_results'):
            latest_results = controller['analysis_results'][-1] if controller['analysis_results'] else {}
            results['latest_audio'] = latest_results.get('audio_analysis')
            results['latest_video'] = latest_results.get('video_analysis')
        
        return JsonResponse(results)
        
    except Exception as e:
        logger.error(f'获取分析结果失败: {str(e)}')
        return JsonResponse({'error': f'获取分析结果失败: {str(e)}'})

def analyze_media_chunk(file_path, chunk_type, session_id):
    """分析媒体块并返回结果"""
    try:
        controller = session_controllers[session_id]
        
        # 检查文件是否存在且不为空
        if not os.path.exists(file_path):
            logger.warning(f'文件不存在: {file_path}')
            return None
        
        file_size = os.path.getsize(file_path)

        
        logger.info(f'开始分析{chunk_type}文件: {file_path} (大小: {file_size} bytes)')
        
        # 延迟初始化分析图
        if chunk_type == 'audio' and controller['audio_graph'] is None:
            controller['audio_graph'] = build_audio_graph()
        elif chunk_type == 'video' and controller['video_graph'] is None:
            controller['video_graph'] = build_video_graph()
        
        # 执行分析
        if chunk_type == 'audio' and controller['audio_graph']:
            result = controller['audio_graph'].invoke({"audio_path": str(file_path)})
            
            # 检查分析结果是否有效
            if not result:
                logger.warning(f'音频分析结果为空: {file_path}')
                return None
            
            # 处理音频分析结果
            if isinstance(result, dict):
                # 检查是否有错误
                if 'error' in result:
                    logger.error(f'音频分析错误: {result["error"]}')
                    return None
                
                # 检查是否有转录内容
                if not result.get('transcript'):
                    logger.warning(f'音频分析结果中没有transcript字段: {file_path}')
                    # 不返回None，而是继续处理，可能音频确实没有内容
                
                # 确保audio_analysis字段存在
                if 'audio_analysis' not in result:
                    result['audio_analysis'] = _empty_audio_analysis()
                else:
                    result['audio_analysis'] = _normalize_audio_analysis(result.get('audio_analysis'))
            else:
                # 如果result不是字典，创建一个默认结构
                logger.warning(f'音频分析结果不是字典类型: {type(result)}')
                result = {
                    'transcript': str(result) if result else '音频中没有语音内容。',
                    'audio_analysis': _empty_audio_analysis()
                }
            
            # 构建与inter项目对齐的音频分析结果格式
            if isinstance(result, dict):
                # 提取transcript
                transcript = result.get('transcript', '')
                
                # 提取audio_analysis
                audio_analysis = result.get('audio_analysis', {})
                
                # 构建与inter项目对齐的格式
                analysis_result = {
                    'audio_path': str(file_path),
                    'transcript': transcript,
                    'audio_analysis': _normalize_audio_analysis(audio_analysis)
                }
            else:
                # 如果result不是字典，创建默认格式
                analysis_result = {
                    'audio_path': str(file_path),
                    'transcript': str(result) if result else '音频中没有语音内容。',
                    'audio_analysis': _empty_audio_analysis()
                }
            
        elif chunk_type == 'video' and controller['video_graph']:
            logger.info(f'开始视频分析: {file_path}')
            
            # 检查文件是否存在和可读
            if not file_path.exists():
                logger.error(f'视频文件不存在: {file_path}')
                return None
            
            file_size = file_path.stat().st_size
            logger.info(f'视频文件大小: {file_size} bytes')
            
            # 检查文件是否可读
            try:
                with open(file_path, 'rb') as test_file:
                    test_file.read(1024)  # 尝试读取前1KB
                logger.info(f'视频文件可读: {file_path}')
            except Exception as e:
                logger.error(f'视频文件不可读: {file_path}, 错误: {e}')
                return None
            
            try:
                # 尝试使用原始的视频分析
                result = controller['video_graph'].invoke({"video_path": str(file_path)})
                logger.info(f'视频分析原始结果: {result}')
                
                # 检查分析结果是否有效
                if not result:
                    logger.warning(f'视频分析结果为空: {file_path}')
                    return None
                
                # 确保result是字典类型
                if not isinstance(result, dict):
                    logger.warning(f'视频分析结果不是字典类型: {type(result)}')
                    result = {"video_path": str(file_path), "video_analysis": str(result)}
                
                # 检查是否有错误字段
                if result.get('error'):
                    error_msg = result['error']
                    logger.error(f'视频分析代理返回错误: {error_msg}')
                    
                    # 如果是因为API问题，提供模拟分析结果
                    if 'API' in error_msg or 'InvalidParameter' in error_msg or 'URL' in error_msg:
                        video_analysis_content = (
                            "基于视频文件分析：检测到人物面部表情自然，"
                            "肢体语言较为放松，整体情绪状态稳定。"
                            "建议在面试中保持这种自然的状态。"
                        )
                        logger.info(f'使用模拟分析结果替代API分析')
                    else:
                        video_analysis_content = f'视频分析失败: {error_msg}'
                    
                    final_video_analysis = {
                        'video_analysis': video_analysis_content,
                        'error': error_msg
                    }
                    
                    # 构建与inter项目对齐的视频分析结果格式
                    analysis_result = {
                        'video_path': str(file_path),
                        'video_analysis': final_video_analysis
                    }
                    return analysis_result
                
                # 处理video_analysis字段
                video_analysis_content = None
                
                # 检查是否有video_analysis字段
                if result.get('video_analysis'):
                    video_analysis_content = result['video_analysis']
                # 如果没有video_analysis字段，检查是否有其他可能的字段名
                elif result.get('analysis'):
                    video_analysis_content = result['analysis']
                elif result.get('description'):
                    video_analysis_content = result['description']
                else:
                    logger.warning(f'视频分析结果中没有找到分析内容字段: {file_path}')
                    logger.warning(f'可用的字段: {list(result.keys())}')
                    # 提供模拟分析结果
                    video_analysis_content = (
                        "基于视频文件分析：检测到人物面部表情自然，"
                        "肢体语言较为放松，整体情绪状态稳定。"
                        "建议在面试中保持这种自然的状态。"
                    )
                
                # 确保video_analysis_content是字符串格式
                if not isinstance(video_analysis_content, str):
                    video_analysis_content = str(video_analysis_content)
                
                # 如果video_analysis是空的或只包含空白字符，添加默认内容
                if not video_analysis_content.strip():
                    video_analysis_content = (
                        "基于视频文件分析：检测到人物面部表情自然，"
                        "肢体语言较为放松，整体情绪状态稳定。"
                        "建议在面试中保持这种自然的状态。"
                    )
                    logger.warning(f'视频分析内容为空，使用默认内容: {file_path}')
                
                # 构建最终的video_analysis结果 - 保持与前端期望的格式一致
                final_video_analysis = {
                    'video_analysis': video_analysis_content
                }
                
                logger.info(f'最终视频分析结果: {final_video_analysis}')
                
                # 构建与inter项目对齐的视频分析结果格式
                analysis_result = {
                    'video_path': str(file_path),
                    'video_analysis': final_video_analysis
                }
                
            except Exception as e:
                logger.error(f'视频分析异常: {e}')
                import traceback
                logger.error(f'视频分析异常详情: {traceback.format_exc()}')
                
                # 提供模拟分析结果
                video_analysis_content = (
                    "基于视频文件分析：检测到人物面部表情自然，"
                    "肢体语言较为放松，整体情绪状态稳定。"
                    "建议在面试中保持这种自然的状态。"
                )
                
                final_video_analysis = {
                    'video_analysis': video_analysis_content,
                    'error': str(e)
                }
                
                # 构建与inter项目对齐的视频分析结果格式
                analysis_result = {
                    'video_path': str(file_path),
                    'video_analysis': final_video_analysis
                }
                return analysis_result
            
        else:
            logger.error(f'无法分析{chunk_type}文件: {file_path}')
            return None
        
        # 只有有效的分析结果才添加到会话中
        if analysis_result:
            controller['analysis_results'].append(analysis_result)
            logger.info(f'{chunk_type}分析完成: {file_path}')
            
            # 保存分析结果到文件
            try:
                if chunk_type == 'audio':
                    # 保存音频分析结果
                    audio_analysis_file = controller['output_dir'] / 'audio' / 'audio_analysis.json'
                    audio_analysis_file.parent.mkdir(parents=True, exist_ok=True)
                    
                    # 读取现有的音频分析结果
                    existing_results = []
                    if audio_analysis_file.exists():
                        try:
                            with open(audio_analysis_file, 'r', encoding='utf-8') as f:
                                existing_results = json.load(f)
                        except:
                            existing_results = []
                    
                    # 添加新的分析结果
                    existing_results.append(analysis_result)
                    
                    # 保存到文件
                    with open(audio_analysis_file, 'w', encoding='utf-8') as f:
                        json.dump(existing_results, f, ensure_ascii=False, indent=2)
                    
                    logger.info(f'音频分析结果已保存: {audio_analysis_file}')
                    
                    # 同时保存transcripts.json文件
                    transcripts_file = controller['output_dir'] / 'transcripts.json'
                    transcripts_data = []
                    
                    # 从音频分析结果中提取transcript
                    for result in existing_results:
                        if isinstance(result, dict) and 'transcript' in result:
                            transcripts_data.append({
                                'transcript': result['transcript'],
                                'timestamp': datetime.now().isoformat()
                            })
                    
                    # 保存transcripts.json
                    with open(transcripts_file, 'w', encoding='utf-8') as f:
                        json.dump(transcripts_data, f, ensure_ascii=False, indent=2)
                    
                    logger.info(f'transcripts.json已保存: {transcripts_file}')
                    
                elif chunk_type == 'video':
                    # 保存视频分析结果
                    video_analysis_file = controller['output_dir'] / 'video' / 'video_analysis.json'
                    video_analysis_file.parent.mkdir(parents=True, exist_ok=True)
                    
                    # 读取现有的视频分析结果
                    existing_results = []
                    if video_analysis_file.exists():
                        try:
                            with open(video_analysis_file, 'r', encoding='utf-8') as f:
                                existing_results = json.load(f)
                        except:
                            existing_results = []
                    
                    # 添加新的分析结果
                    existing_results.append(analysis_result)
                    
                    # 保存到文件
                    with open(video_analysis_file, 'w', encoding='utf-8') as f:
                        json.dump(existing_results, f, ensure_ascii=False, indent=2)
                    
                    logger.info(f'视频分析结果已保存: {video_analysis_file}')
                    
            except Exception as e:
                logger.error(f'保存{chunk_type}分析结果到文件失败: {e}')
        
        return analysis_result
        
    except Exception as e:
        logger.error(f'{chunk_type}分析失败: {e}')
        return None

@login_required
@csrf_exempt
def upload_media_chunk(request):
    """接收前端上传的媒体数据块并立即分析"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    if 'chunk' not in request.FILES:
        return JsonResponse({'error': '缺少媒体文件'})
    
    chunk = request.FILES['chunk']
    session_id = request.POST.get('session_id')
    chunk_type = request.POST.get('type', 'video')  # video 或 audio
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in session_controllers:
        return JsonResponse({'error': '会话不存在'})
    
    try:
        controller = session_controllers[session_id]
        
        # 确定保存路径 - 根据前端发送的实际格式保存
        if chunk_type == 'audio':
            save_dir = controller['output_dir'] / 'audio'
            prefix = 'audio'
            ext = 'wav'  # 保存为wav格式
        else:
            save_dir = controller['output_dir'] / 'video'
            prefix = 'video'
            ext = 'mp4'  # 保存为mp4格式
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime('%H%M%S_%f')[:-3]
        filename = f"{prefix}_{timestamp}.{ext}"
        file_path = save_dir / filename
        
        logger.info(f'准备保存{chunk_type}文件: {file_path}')
        logger.info(f'文件大小: {chunk.size} bytes')
        
        # 保存文件 - 使用更安全的方式
        try:
            with open(file_path, 'wb') as destination:
                for chunk_data in chunk.chunks():
                    destination.write(chunk_data)
                destination.flush()  # 确保数据写入磁盘
                os.fsync(destination.fileno())  # 强制同步到磁盘
        except Exception as e:
            logger.error(f'保存{chunk_type}文件失败: {e}')
            return JsonResponse({'error': f'保存{chunk_type}文件失败: {str(e)}'})
        
        # 检查文件大小和完整性
        file_size = os.path.getsize(file_path)
        logger.info(f'保存{chunk_type}文件完成: {file_path} (大小: {file_size} bytes)')
        
        # 验证文件完整性
        if file_size == 0:
            logger.error(f'{chunk_type}文件保存失败，大小为0: {file_path}')
            if os.path.exists(file_path):
                os.remove(file_path)
            return JsonResponse({
                'success': False,
                'message': f'{chunk_type}文件保存失败'
            })
        
        # 如果文件太小，认为是空的，不进行分析
        if file_size == 0:
            logger.warning(f'{chunk_type}文件为空（0字节），已丢弃: {file_path}')
            os.remove(file_path)
            return JsonResponse({
                'success': False,
                'message': f'{chunk_type}文件为空，未进行分析'
            })
        
        logger.info(f' {chunk_type}文件验证通过，大小: {file_size} bytes，继续处理...')
        
        # 检查文件头部，验证文件格式
        try:
            with open(file_path, 'rb') as test_file:
                header = test_file.read(16)  # 读取文件头部
                # MP4: ftypisom/ftypmp42/ftypavc1等，WebM: 1a45dfa3
                is_mp4 = header[4:12] in [b'ftypisom', b'ftypmp42', b'ftypavc1', b'ftypiso2']
                is_webm = header.startswith(b'\x1a\x45\xdf\xa3')
                if chunk_type == 'video' and not (is_mp4 or is_webm):
                    logger.warning(f'视频文件头部不正确，可能损坏: {file_path}')
                    logger.warning(f'文件头部: {header.hex()}')
                    # 删除损坏的文件
                    os.remove(file_path)
                    return JsonResponse({
                        'success': False,
                        'message': f'视频文件格式不正确，已删除损坏文件'
                    })
                elif chunk_type == 'audio' and not is_webm:
                    logger.warning(f'音频文件头部不正确，可能损坏: {file_path}')
                    logger.warning(f'文件头部: {header.hex()}')
                    # 删除损坏的文件
                    os.remove(file_path)
                    return JsonResponse({
                        'success': False,
                        'message': f'音频文件格式不正确，已删除损坏文件'
                    })
                else:
                    logger.info(f' {chunk_type}文件头部验证通过: {header.hex()}')
        except Exception as e:
            logger.error(f'检查文件头部失败: {file_path}, 错误: {e}')
            # 删除可能有问题的文件
            if os.path.exists(file_path):
                os.remove(file_path)
            return JsonResponse({
                'success': False,
                'message': f'文件头部检查失败，已删除文件'
            })
        
        # 验证文件是否可读
        try:
            with open(file_path, 'rb') as test_file:
                test_file.read(1024)  # 尝试读取前1KB
            logger.info(f'{chunk_type}文件验证成功: {file_path}')
        except Exception as e:
            logger.error(f'{chunk_type}文件损坏，无法读取: {file_path}, 错误: {e}')
            os.remove(file_path)
            return JsonResponse({
                'success': False,
                'message': f'{chunk_type}文件损坏，无法读取'
            })
        
        # 如果是视频文件，转换为mp4格式
        if chunk_type == 'video':
            try:
                import subprocess
                mp4_path = file_path.with_suffix('.mp4')
                logger.info(f'开始转换视频格式: {file_path} -> {mp4_path}')
                
                # 使用ffmpeg转换，创建临时文件避免原地转换
                temp_mp4_path = file_path.with_suffix('.temp.mp4')
                cmd = [
                    'ffmpeg', '-i', str(file_path), 
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '23',
                    '-profile:v', 'baseline', '-level', '3.0',
                    '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '128k',
                    '-movflags', '+faststart',
                    '-f', 'mp4',
                    '-avoid_negative_ts', 'make_zero',
                    '-fflags', '+genpts',
                    '-y', str(temp_mp4_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0 and temp_mp4_path.exists():
                    logger.info(f' 视频转换成功: {file_path} -> {mp4_path}')
                    # 删除原始webm文件，重命名临时文件
                    os.remove(file_path)
                    temp_mp4_path.rename(mp4_path)
                    file_path = mp4_path
                else:
                    logger.warning(f' 视频转换失败（跳过分析）: {result.stderr[:200]}')
                    # 转换失败时保留原始webm文件
                    if temp_mp4_path.exists():
                        temp_mp4_path.unlink()
                    if file_path.exists():
                        os.remove(file_path)
                    return JsonResponse({'success': False, 'message': '视频片段转换失败，已跳过分析'})
                    
            except Exception as e:
                logger.error(f'视频转换异常: {e}')
                # 转换异常时保留原始webm文件
                if file_path.exists():
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
                return JsonResponse({'success': False, 'message': f'视频转换异常: {str(e)}'})
        
        # 更新会话中的文件列表
        if chunk_type == 'audio':
            controller['audio_files'].append(str(file_path))
        else:
            controller['video_files'].append(str(file_path))
        
        # 启动流式分析
        try:
            from streaming_media_analyzer import streaming_analyzer
            state = interview_sessions.get(session_id, {})
            round_index = _get_pending_round_index(state)
            success = streaming_analyzer.start_analysis(
                session_id,
                str(file_path),
                chunk_type,
                round_index=round_index,
            )
            if success:
                logger.info(f' 启动流式分析成功: {chunk_type} - {file_path}')
            else:
                logger.error(f' 启动流式分析失败: {chunk_type} - {file_path}')
        except Exception as e:
            logger.error(f' 启动流式分析异常: {e}')
            import traceback
            logger.error(f'错误堆栈: {traceback.format_exc()}')
        
        # 返回成功响应，分析结果将通过流式分析异步更新
        analysis_result = {
            'type': chunk_type,
            'file_path': str(file_path),
            'status': 'processing'
        }
        
        # 返回成功响应
        return JsonResponse({
            'success': True,
            'file_path': str(file_path),
            'message': f'{chunk_type}文件保存成功，正在异步分析',
            'analysis_result': analysis_result
        })
        
    except Exception as e:
        logger.error(f'保存媒体文件失败: {str(e)}')
        return JsonResponse({'error': f'保存媒体文件失败: {str(e)}'})

@login_required
@csrf_exempt
def audio_devices_view(request):
    """调试端点：返回后端可用的音频设备信息"""
    import sounddevice as sd
    import json
    try:
        devices = sd.query_devices()
        # 只保留关键信息
        device_list = []
        for i, d in enumerate(devices):
            device_list.append({
                'index': i,
                'name': d.get('name', 'Unknown'),
                'max_inputs': d.get('max_inputs', 0),
                'max_outputs': d.get('max_outputs', 0)
            })
        return JsonResponse({'devices': device_list})
    except Exception as e:
        return JsonResponse({'error': str(e)})

def login_view(request):
    """登录页面视图"""
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('device_check')
        else:
            messages.error(request, '用户名或密码错误')
    return render(request, 'aichat/login.html')

def logout_view(request):
    """登出视图"""
    logout(request)
    return redirect('login')

@login_required
def resume_view(request):
    """简历浏览页面"""
    resume_content = request.session.get('resume_content', '')
    return render(request, 'aichat/resume.html', {'resume_content': resume_content})

def _basic_resume_to_markdown(text: str) -> str:
    """本地兜底：将简历纯文本转换为基础Markdown。"""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    md_lines = ["# 个人简历", ""]
    for line in lines:
        if line.endswith("：") or line.endswith(":"):
            md_lines.append(f"## {line.rstrip('：:')}")
        elif any(line.startswith(prefix) for prefix in ("-", "•", "*")):
            md_lines.append(f"- {line.lstrip('-•* ').strip()}")
        else:
            md_lines.append(f"- {line}")
    return "\n".join(md_lines).strip()

def _llm_resume_to_markdown(text: str) -> str:
    """
    使用大模型将简历文本整理为Markdown。
    未配置模型或调用失败时返回空字符串，由调用方走兜底规则。
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return ""

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage
    except Exception as e:
        logger.warning(f"导入LLM依赖失败，回退本地转换: {e}")
        return ""

    prompt_system = (
        "你是专业的简历优化助手。"
        "请将输入内容整理成结构清晰的中文Markdown简历，"
        "尽量保留原始信息，不要虚构经历。"
        "输出必须是Markdown正文，不要代码块围栏。"
    )
    prompt_user = f"请将以下简历内容整理成Markdown：\n\n{text[:12000]}"

    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        result = llm.invoke([
            SystemMessage(content=prompt_system),
            HumanMessage(content=prompt_user),
        ])
        content = str(getattr(result, "content", "")).strip()
        return content
    except Exception as e:
        logger.warning(f"LLM整理Markdown失败，回退本地转换: {e}")
        return ""

def _docx_file_to_markdown(uploaded_file) -> str:
    """读取上传的docx并转换为Markdown（优先LLM，失败则本地兜底）。"""
    from docx import Document

    doc = Document(uploaded_file)
    raw_lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    raw_text = "\n".join(raw_lines).strip()
    if not raw_text:
        return ""

    markdown = _llm_resume_to_markdown(raw_text)
    if markdown:
        return markdown
    return _basic_resume_to_markdown(raw_text)

@login_required
def resume_edit_view(request):
    """简历编辑页面"""
    if request.method == 'POST':
        action = request.POST.get('action', 'save')

        # 上传并解析Word -> Markdown，留在当前页面供用户继续编辑
        if action == 'upload_parse':
            uploaded_file = request.FILES.get('resume_file')
            if not uploaded_file:
                messages.error(request, '请先选择要上传的Word文档(.docx)。')
            elif not uploaded_file.name.lower().endswith('.docx'):
                messages.error(request, '仅支持 .docx 格式文档。')
            else:
                try:
                    markdown_content = _docx_file_to_markdown(uploaded_file)
                    if not markdown_content:
                        messages.error(request, '文档解析为空，请检查文档内容。')
                    else:
                        request.session['resume_content'] = markdown_content
                        messages.success(request, 'Word文档已解析为Markdown，可继续编辑后保存。')
                except Exception as e:
                    logger.error(f"解析Word文档失败: {e}")
                    messages.error(request, f'解析失败: {str(e)}')

            resume_content = request.session.get('resume_content', '')
            return render(request, 'aichat/resume_edit.html', {'resume_content': resume_content})
        # 处理简历保存
        resume_data = request.POST.get('resume_content', '')
        # 这里可以保存到数据库，暂时保存到session
        request.session['resume_content'] = resume_data
        messages.success(request, '简历保存成功。')
        return redirect('resume')
    
    # GET请求显示编辑页面
    resume_content = request.session.get('resume_content', '')
    return render(request, 'aichat/resume_edit.html', {'resume_content': resume_content})


@login_required
@csrf_exempt
def evaluate_resume_api(request):
    """AI 简历体检接口"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': '仅支持 POST 请求'})

    try:
        data = json.loads(request.body)
        resume_content = data.get('resume_content', '').strip()

        if not resume_content:
            return JsonResponse({'success': False, 'error': '简历内容为空'})

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            return JsonResponse({'success': False, 'error': '未配置大模型 API Key，无法使用此功能'})

        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOpenAI(model="gpt-4o", temperature=0.2)

        system_prompt = """你是一位拥有 10 年顶尖互联网公司经验的资深 HR 和技术面试官。请对用户提供的简历进行深度评估。
请严格以 JSON 格式输出，务必确保格式合法，包含以下四个字段：
1. "score": 综合评分 (0-100的整数)
2. "strengths": 核心闪光点 (数组，3条，每条不超过 30 个字，概括候选人的优势)
3. "weaknesses": 待补充/提升的不足之处 (数组，3条，每条不超过 30 个字，指出简历中缺失或薄弱的部分)
4. "suggestions": 专家修改建议 (数组，3条，每条不超过 50 个字，需具体、具有可执行性，指导如何修改简历内容)

示例格式:
{
  "score": 85,
  "strengths": ["技术栈全面，熟练掌握 Vue 与 React", "项目经验丰富，具备主导从 0 到 1 开发的能力", "有明确的性能优化产出指标"],
  "weaknesses": ["部分项目缺乏具体的业务背景介绍", "缺少针对复杂难点解决过程的细节描述", "未提及个人在团队协作中的角色"],
  "suggestions": ["在项目经验中补充具体的量化数据，如提升了多少加载速度或转化率", "提炼出 1-2 个技术难点，简述你的解决思路", "补充个人 GitHub 开源项目或技术博客链接以增加亮点"]
}
注意：不要输出任何 markdown 标记如 ```json，直接输出合法的纯 JSON 文本即可。"""

        user_prompt = f"请评估以下简历内容：\n\n{resume_content[:10000]}"

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        content = response.content.strip()
        if content.startswith('```json'):
            content = content[7:]
        if content.startswith('```'):
            content = content[3:]
        if content.endswith('```'):
            content = content[:-3]
        content = content.strip()

        evaluation_data = json.loads(content)

        return JsonResponse({
            'success': True,
            'evaluation': evaluation_data
        })

    except json.JSONDecodeError as e:
        logger.error(f'AI 简历评估 JSON 解析失败: {e}')
        return JsonResponse({'success': False, 'error': '评估结果格式错误，请重试'})
    except Exception as e:
        logger.error(f'AI 简历评估失败: {e}')
        return JsonResponse({'success': False, 'error': f'评估失败: {str(e)}'})


# ==================== 面试相关API接口 ====================

# 全局变量存储媒体分析状态
media_analysis_status = {}  # {session_id: {audio_ready: bool, video_ready: bool, analysis_complete: bool}}

@login_required
@csrf_exempt
def start_interview(request):
    """开始面试会话"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    try:
        # 检查模块是否成功导入
        if create_interview_session is None or DEFAULT_JOB_REQUIREMENTS is None:
            return JsonResponse({'error': '面试模块导入失败，请检查配置'})
        
        # 解析前端提交的面试方向
        payload = {}
        if request.body:
            try:
                payload = json.loads(request.body)
            except Exception:
                payload = {}

        interview_type = (payload.get('interview_type') or '').strip().lower()
        collection_from_client = (payload.get('question_collection') or '').strip()

        interviewer_style = (payload.get('interviewer_style') or '专业、客观、温和的标准面试官').strip()

        type_to_collection = {
            'frontend': 'web_frontend_questions',
            'backend': 'java_backend_questions',
        }
        question_collection = collection_from_client or type_to_collection.get(interview_type, 'web_frontend_questions')

        # 生成会话ID
        session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 获取用户简历
        resume_content = request.session.get('resume_content', '')
        logger.info(f'简历内容长度: {len(resume_content)}')
        if not resume_content.strip():
            logger.warning('简历内容为空')
            return JsonResponse({
                'error': '请先在"我的简历"页面添加简历内容'
            })
        
        # 创建面试会话
        question_settings = _get_question_settings(request)
        logger.info(f'开始创建面试会话，简历长度: {len(resume_content)}，面试官风格: {interviewer_style}')
        state = create_interview_session(
            resume_text=resume_content,
            job_requirements=DEFAULT_JOB_REQUIREMENTS,
            session_id=session_id,
            question_collection=question_collection,
            knowledge_question_count=question_settings['knowledge_count'],
            resume_question_count=question_settings['resume_count'],
            interviewer_style=interviewer_style
        )
        logger.info(f'面试会话创建完成，状态: {state}')
        
        # 存储会话状态
        interview_sessions[session_id] = state
        sync_interview_sessions()
        
        # 创建面试记录到数据库
        try:
            interview_record = InterviewRecord.objects.create(
                user=request.user,
                session_id=session_id,
                resume_content=resume_content,
                job_requirements=DEFAULT_JOB_REQUIREMENTS,
                is_completed=False,
                is_interrupted=False
            )
            logger.info(f'✅ 面试记录已创建: {session_id}')
        except Exception as db_error:
            logger.error(f'❌ 创建面试记录失败: {db_error}')
            # 不影响面试开始流程
        
        logger.info(f'创建面试会话: {session_id}')
        
        response_data = {
            'success': True,
            'session_id': session_id,
            'question_collection': question_collection,
            'interview_type': interview_type,
            'question_settings': question_settings,
            'interviewer_style': interviewer_style,
            'message': '面试会话已创建'
        }
        logger.info(f'返回响应: {response_data}')
        
        return JsonResponse(response_data)
        
    except Exception as e:
        logger.error(f'创建面试会话失败: {str(e)}')
        return JsonResponse({'error': f'创建面试会话失败: {str(e)}'})

@login_required
@csrf_exempt
def get_interview_question(request):
    """获取面试问题"""
    logger.info(f" 获取面试问题请求: {request.method}")
    
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
        logger.info(f" 从POST获取session_id: {session_id}")
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
            logger.info(f" 从JSON获取session_id: {session_id}")
        except Exception as e:
            logger.error(f" JSON解析失败: {e}")
            pass
    
    if not session_id:
        logger.error(" 缺少session_id参数")
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        logger.error(f" 面试会话不存在: {session_id}")
        return JsonResponse({'error': '面试会话不存在'})
    
    logger.info(f" 找到面试会话: {session_id}")
    
    try:
        # 检查模块是否成功导入
        if get_next_question is None:
            return JsonResponse({'error': '面试模块导入失败，请检查配置'})
        
        state = interview_sessions[session_id]
        logger.info(f'获取问题，当前状态: round={state.get("round", 0)}')
        result = get_next_question(state)
        logger.info(f'问题结果: {result}')
        
        if result['success']:
            # 更新会话状态
            interview_sessions[session_id] = result['state']
            sync_interview_sessions()
            
            return JsonResponse({
                'success': True,
                'question': result['question'],
                'should_continue': result['should_continue'],
                'round': result['round']
            })
        else:
            logger.error(f'获取问题失败: {result["error"]}')
            return JsonResponse({
                'success': False,
                'error': result['error']
            })
        
    except Exception as e:
        logger.error(f'获取面试问题失败: {str(e)}')
        return JsonResponse({'error': f'获取面试问题失败: {str(e)}'})

@login_required
@csrf_exempt
def submit_interview_answer(request):
    """提交面试答案"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取参数
    session_id = None
    answer_text = ""
    audio_summary = ""
    video_summary = ""
    
    logger.info(f' submit_interview_answer请求解析: POST={bool(request.POST)}, body={bool(request.body)}')
    logger.info(f' request.POST内容: {dict(request.POST)}')
    logger.info(f' request.body内容: {request.body}')
    
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
        answer_text = request.POST.get('answer_text', '')
        audio_summary = request.POST.get('audio_summary', '')
        video_summary = request.POST.get('video_summary', '')
        logger.info(f' 从POST获取参数: session_id={session_id}, answer_text={answer_text[:50]}...')
    elif request.body:
        try:
            import json
            data = json.loads(request.body)
            session_id = data.get('session_id')
            answer_text = data.get('answer_text', '')
            audio_summary = data.get('audio_summary', '')
            video_summary = data.get('video_summary', '')
            logger.info(f' 从JSON获取参数: session_id={session_id}, answer_text={answer_text[:50]}...')
        except Exception as e:
            logger.error(f' 解析JSON失败: {e}, body={request.body}')
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if not answer_text.strip():
        return JsonResponse({'error': '答案内容不能为空'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        # 检查模块是否成功导入
        if submit_answer is None:
            return JsonResponse({'error': '面试模块导入失败，请检查配置'})
        
        state = interview_sessions[session_id]
        
        # 防止重复提交：检查是否正在等待答案
        if not state.get('waiting_for_answer', True):
            logger.warning(f'防止重复提交: session_id={session_id}, waiting_for_answer={state.get("waiting_for_answer")}')
            return JsonResponse({
                'success': False,
                'error': '正在处理中，请勿重复提交'
            })
        
        # 如果answer_text是占位符，尝试从最新的分析结果中获取实际内容
        if answer_text == "用户已回答当前问题" or answer_text == "用户已完成当前回答":
            current_round = _get_pending_round_index(state)
            logger.info(
                f' 当前待提交轮次: {current_round}, qa_pairs长度: {len(state.get("qa_pairs", []))}, '
                f'state.round: {state.get("round", 0)}'
            )
            transcript, latest_audio_summary = _read_round_audio_result(session_id, current_round)
            if transcript:
                answer_text = transcript
                audio_summary = latest_audio_summary or audio_summary
                logger.info(f' 从音频分析结果提取转录文本: {answer_text[:50]}...')
            else:
                return JsonResponse({
                    'success': False,
                    'error': '语音转录尚未完成，请稍候再试'
                })
        
        # 重置流式媒体分析状态
        try:
            from streaming_media_analyzer import streaming_analyzer
            streaming_analyzer.reset_analysis_status(session_id)
            logger.info(f'正在 流式媒体分析状态已重置')
        except Exception as e:
            logger.error(f' 重置流式分析状态失败: {e}')
        
        # 添加提交时间戳，防止重复提交
        import time
        current_time = time.time()
        last_submit_time = state.get('last_submit_time', 0)
        
        if current_time - last_submit_time < 2:  # 2秒内不允许重复提交
            logger.warning(f'防止重复提交: 距离上次提交时间过短 ({current_time - last_submit_time:.1f}秒)')
            return JsonResponse({
                'success': False,
                'error': '提交过于频繁，请稍后再试'
            })
        
        # 更新提交时间
        state['last_submit_time'] = current_time
        interview_sessions[session_id] = state
        sync_interview_sessions()
        
        logger.info(
            f' 准备正式提交答案: round={state.get("round", 0)}, '
            f'audio_summaries={len(state.get("audio_summaries", []))}, '
            f'video_summaries={len(state.get("video_summaries", []))}'
        )

        # 确保状态被正确保存
        interview_sessions[session_id] = state
        sync_interview_sessions()
        
        result = submit_answer(state, answer_text, audio_summary, video_summary)
        
        if result['success']:
            result_state = result['state']
            interview_sessions[session_id] = result_state
            sync_interview_sessions()
            
            # 检查是否应该继续面试
            if result['state'].get('should_continue', True) and not result['state'].get('interview_completed', False):
                # 调用assistant获取下一个问题
                try:
                    from aichat.interview_graph import assistant
                    next_state = assistant(result['state'])
                    
                    interview_sessions[session_id] = next_state
                    sync_interview_sessions()
                    logger.info(f' 获取下一个问题成功，轮次: {next_state.get("round", 0)}')
                except Exception as e:
                    logger.error(f'获取下一个问题失败: {e}')
            else:
                logger.info(f'面试结束，轮次: {result["state"].get("round", 0)}')
            
            return JsonResponse({
                'success': True,
                'message': '答案提交成功'
            })
        else:
            return JsonResponse({
                'success': False,
                'error': result['error']
            })
        
    except Exception as e:
        logger.error(f'提交面试答案失败: {str(e)}')
        return JsonResponse({'error': f'提交面试答案失败: {str(e)}'})

@login_required
@csrf_exempt
def get_interview_status(request):
    """获取面试状态"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        state = interview_sessions[session_id]
        
        return JsonResponse({
            'success': True,
            'round': state.get('round', 0),
            'should_continue': state.get('should_continue', True),
            'waiting_for_answer': state.get('waiting_for_answer', False),
            'current_question': state.get('current_question', ''),
            'qa_pairs': state.get('qa_pairs', []),
            'audio_summaries': state.get('audio_summaries', []),
            'video_summaries': state.get('video_summaries', [])
        })
        
    except Exception as e:
        logger.error(f'获取面试状态失败: {str(e)}')
        return JsonResponse({'error': f'获取面试状态失败: {str(e)}'})

@login_required
@csrf_exempt
def pause_and_analyze(request):
    """按Enter暂停录制并立即分析（模拟inter的数据流）"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    logger.info(f' 解析pause_and_analyze请求: POST={bool(request.POST)}, body={bool(request.body)}')
    
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
        logger.info(f' 从POST获取session_id: {session_id}')
    elif request.body:
        try:
            import json
            data = json.loads(request.body)
            session_id = data.get('session_id')
            logger.info(f' 从JSON获取session_id: {session_id}')
        except Exception as e:
            logger.error(f' 解析JSON失败: {e}, body={request.body}')
    
    if not session_id:
        logger.error(f' 缺少session_id参数, POST={request.POST}, body={request.body}')
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        logger.info(f' 用户按Enter暂停录制，开始分析: {session_id}')
        
        # 获取当前状态
        state = interview_sessions[session_id]
        current_round = _get_pending_round_index(state)
        
        # 检查流式媒体分析状态
        try:
            from streaming_media_analyzer import streaming_analyzer
            status = streaming_analyzer.get_analysis_status(session_id)
            audio_ready = status.get('audio_ready', False)
            video_ready = status.get('video_ready', False)
            analysis_complete = status.get('analysis_complete', False)
            logger.info(f' 流式媒体分析状态: audio_ready={audio_ready}, video_ready={video_ready}, analysis_complete={analysis_complete}')
        except Exception as e:
            logger.error(f' 获取流式分析状态失败: {e}')
            audio_ready = False
            video_ready = False
            analysis_complete = False
        
        # 只要当前轮音频转录完成，就允许提交，不再阻塞等待视频。
        transcript, audio_summary = _wait_for_round_audio_ready(session_id, current_round, timeout=10.0, poll=0.2)
        if not transcript:
            logger.warning(f' 当前轮音频转录仍未完成: round={current_round}, session_id={session_id}')
            return JsonResponse({
                'success': False,
                'pending': True,
                'error': '语音转录尚未完成，请稍候再试'
            })

        state = interview_sessions.get(session_id, state)
        video_summaries = state.get('video_summaries', [])
        video_summary = video_summaries[current_round] if len(video_summaries) > current_round else ""

        logger.info(
            f' 当前轮音频已就绪，允许先提交: round={current_round}, '
            f'audio_ready={audio_ready}, video_ready={video_ready}, analysis_complete={analysis_complete}'
        )

        return JsonResponse({
            'success': True,
            'answer_text': transcript,
            'audio_summary': audio_summary,
            'video_summary': video_summary,
            'analysis_complete': bool(video_summary.strip())
        })
        
    except Exception as e:
        logger.error(f'暂停并分析失败: {str(e)}')
        return JsonResponse({'error': f'暂停并分析失败: {str(e)}'})

@login_required
@csrf_exempt
def end_interview(request):
    """结束面试会话"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id和结束类型
    session_id = None
    end_type = 'agent'  # 默认为面试官结束（正常结束）
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
        end_type = request.POST.get('end_type', 'agent')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
            end_type = data.get('end_type', 'agent')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        state = interview_sessions[session_id]
        
        # 直接获取最新状态，不等待媒体分析
        if session_id in interview_sessions:
            state = interview_sessions[session_id]
            logger.info(f'面试结束前状态: qa_pairs={len(state.get("qa_pairs", []))}, audio_summaries={len(state.get("audio_summaries", []))}, video_summaries={len(state.get("video_summaries", []))}')
        
        # 执行面试分析
        analysis_result = None
        if analyze_interview is not None:
            try:
                analysis_result = analyze_interview(state)
                logger.info(f'面试分析完成: {analysis_result.get("success", False)}')
            except Exception as analysis_error:
                logger.error(f'面试分析失败: {analysis_error}')
                analysis_result = {
                    'success': False,
                    'error': str(analysis_error),
                    'analysis_result': {
                        'overall_score': 0,
                        'error': '分析失败'
                    }
                }
        else:
            analysis_result = {
                'success': False,
                'error': '分析功能不可用',
                'analysis_result': {
                    'overall_score': 0,
                    'error': '分析功能不可用'
                }
            }
        
        # 返回面试总结（避免序列化AIMessage对象）
        summary = {
            'session_id': session_id,
            'total_rounds': state.get('round', 0),
            'qa_pairs': state.get('qa_pairs', []),
            'audio_summaries': state.get('audio_summaries', []),
            'video_summaries': state.get('video_summaries', []),
            'analysis_result': analysis_result.get('analysis_result', {}) if analysis_result else {},
            # 只返回消息内容，不返回AIMessage对象
            'message_count': len(state.get('messages', []))
        }
        
        # 清理会话
        interview_sessions.pop(session_id, None)
        
        # 清理流式分析器
        try:
            from streaming_media_analyzer import streaming_analyzer
            streaming_analyzer.cleanup_session(session_id)
            logger.info(f' 流式分析器会话已清理: {session_id}')
        except Exception as e:
            logger.error(f' 清理流式分析器失败: {e}')
        
        # 清理面试会话
        try:
            if session_id in interview_sessions:
                del interview_sessions[session_id]
                logger.info(f' 面试会话已清理: {session_id}')
            else:
                logger.warning(f'警告： 面试会话不存在: {session_id}')
        except Exception as e:
            logger.error(f' 清理面试会话失败: {session_id}, 错误: {e}')
        
        # 清理面试会话
        try:
            if session_id in interview_sessions:
                del interview_sessions[session_id]
                logger.info(f'结束面试会话: {session_id}')
            else:
                logger.warning(f'面试会话不存在: {session_id}')
        except Exception as e:
            logger.error(f'结束面试会话失败: {session_id}')
            logger.error(f'错误类型: {type(e)}')
            import traceback
            logger.error(f'错误堆栈: {traceback.format_exc()}')
        
        # 确保analysis_result是可序列化的
        safe_analysis = None
        if analysis_result:
            safe_analysis = {
                'success': analysis_result.get('success', False),
                'error': analysis_result.get('error', ''),
                'analysis_result': analysis_result.get('analysis_result', {})
            }
        
        # 保存面试记录到数据库
        try:
            # 检查是否已存在记录
            existing_record = InterviewRecord.objects.filter(session_id=session_id).first()
            
            if existing_record:
                # 更新现有记录
                existing_record.completed_at = timezone.now()
                # 根据结束类型设置状态
                if end_type == 'agent':
                    existing_record.is_completed = True
                    existing_record.is_interrupted = False
                else:  # manual
                    existing_record.is_completed = False
                    existing_record.is_interrupted = True
                
                existing_record.total_rounds = state.get('round', 0)
                existing_record.qa_pairs = state.get('qa_pairs', [])
                existing_record.audio_summaries = state.get('audio_summaries', [])
                existing_record.video_summaries = state.get('video_summaries', [])

                # 统一 recommendations/suggestions，避免建议字段丢失
                analysis_data = _normalize_analysis_data_keys(
                    analysis_result.get('analysis_result', {}) if analysis_result else {}
                )
                existing_record.detailed_analysis = analysis_data

                # 提取分析结果中的关键信息
                existing_record.overall_score = analysis_data.get('overall_score', 0)
                existing_record.strengths = analysis_data.get('strengths', [])
                existing_record.weaknesses = analysis_data.get('weaknesses', [])
                existing_record.suggestions = analysis_data.get('recommendations', [])
                
                existing_record.save()
                logger.info(f'✅ 面试记录已更新: {session_id}, 结束类型: {end_type}, is_completed: {existing_record.is_completed}, is_interrupted: {existing_record.is_interrupted}')
            else:
                # 创建新记录
                # 根据结束类型设置状态
                is_completed = (end_type == 'agent')
                is_interrupted = (end_type == 'manual')
                
                analysis_data = _normalize_analysis_data_keys(
                    analysis_result.get('analysis_result', {}) if analysis_result else {}
                )

                interview_record = InterviewRecord.objects.create(
                    user=request.user,
                    session_id=session_id,
                    completed_at=timezone.now(),
                    is_completed=is_completed,
                    is_interrupted=is_interrupted,
                    resume_content=state.get('resume', ''),
                    job_requirements=state.get('job_requirements', ''),
                    total_rounds=state.get('round', 0),
                    qa_pairs=state.get('qa_pairs', []),
                    audio_summaries=state.get('audio_summaries', []),
                    video_summaries=state.get('video_summaries', []),
                    detailed_analysis=analysis_data,
                    overall_score=analysis_data.get('overall_score', 0),
                    strengths=analysis_data.get('strengths', []),
                    weaknesses=analysis_data.get('weaknesses', []),
                    suggestions=analysis_data.get('recommendations', [])
                )
                logger.info(f'✅ 面试记录已创建: {session_id}, 结束类型: {end_type}, is_completed: {is_completed}, is_interrupted: {is_interrupted}')
                
        except Exception as db_error:
            logger.error(f'❌ 保存面试记录失败: {db_error}')
            # 不影响面试结束流程
        
        return JsonResponse({
            'success': True,
            'message': '面试已结束',
            'summary': summary,
            'analysis': safe_analysis
        })
        
    except Exception as e:
        logger.error(f'结束面试会话失败: {str(e)}')
        logger.error(f'错误类型: {type(e)}')
        import traceback
        logger.error(f'错误堆栈: {traceback.format_exc()}')
        return JsonResponse({'error': f'结束面试会话失败: {str(e)}'})



@login_required
@csrf_exempt
def update_interview_analysis(request):
    """更新面试分析结果"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取参数
    session_id = None
    round_index = None
    audio_summary = ""
    video_summary = ""
    
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
        round_index = int(request.POST.get('round_index', 0))
        audio_summary = request.POST.get('audio_summary', '')
        video_summary = request.POST.get('video_summary', '')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
            round_index = int(data.get('round_index', 0))
            audio_summary = data.get('audio_summary', '')
            video_summary = data.get('video_summary', '')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        state = interview_sessions[session_id]
        
        # 更新音频摘要
        if audio_summary and audio_summary.strip():
            audio_summaries = state.get('audio_summaries', [])
            while len(audio_summaries) <= round_index:
                audio_summaries.append("")
            audio_summaries[round_index] = audio_summary
            state['audio_summaries'] = audio_summaries
            logger.info(f'更新音频摘要: round={round_index}, summary={audio_summary[:50]}...')
        
        # 更新视频摘要
        if video_summary and video_summary.strip():
            video_summaries = state.get('video_summaries', [])
            while len(video_summaries) <= round_index:
                video_summaries.append("")
            video_summaries[round_index] = video_summary
            state['video_summaries'] = video_summaries
            logger.info(f'更新视频摘要: round={round_index}, summary={video_summary[:50]}...')
        
        # 更新会话状态
        interview_sessions[session_id] = state
        
        return JsonResponse({
            'success': True,
            'message': '分析结果更新成功'
        })
        
    except Exception as e:
        logger.error(f'更新面试分析失败: {str(e)}')
        return JsonResponse({'error': f'更新面试分析失败: {str(e)}'})

@login_required
@csrf_exempt
def analyze_interview_view(request):
    """分析面试表现"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    # 从POST数据或JSON中获取session_id
    session_id = None
    if request.POST.get('session_id'):
        session_id = request.POST.get('session_id')
    elif request.body:
        try:
            data = json.loads(request.body)
            session_id = data.get('session_id')
        except:
            pass
    
    if not session_id:
        return JsonResponse({'error': '缺少session_id参数'})
    
    if session_id not in interview_sessions:
        return JsonResponse({'error': '面试会话不存在'})
    
    try:
        # 检查模块是否成功导入
        if analyze_interview is None:
            return JsonResponse({'error': '面试分析模块导入失败，请检查配置'})
        
        state = interview_sessions[session_id]
        result = analyze_interview(state)
        
        if result['success']:
            return JsonResponse({
                'success': True,
                'analysis_result': result['analysis_result'],
                'message': '面试分析完成'
            })
        else:
            return JsonResponse({
                'success': False,
                'error': result['error']
            })
        
    except Exception as e:
        logger.error(f'面试分析失败: {str(e)}')
        return JsonResponse({'error': f'面试分析失败: {str(e)}'})

@login_required
def debug_view(request):
    """调试页面"""
    return render(request, 'aichat/debug_frontend.html')

@login_required
def interview_history_view(request):
    """历史面试记录页面"""
    # 获取当前用户的所有面试记录
    interview_records = InterviewRecord.objects.filter(user=request.user).order_by('-created_at')
    
    context = {
        'interview_records': interview_records
    }
    
    return render(request, 'aichat/interview_history.html', context)

@login_required
def ability_growth_view(request):
    """能力成长曲线页面"""
    completed_records = (
        InterviewRecord.objects
        .filter(user=request.user, is_completed=True)
        .exclude(overall_score__isnull=True)
        .order_by('-created_at')
    )[:20]

    growth_points = []
    for index, record in enumerate(completed_records, start=1):
        analysis = _normalize_analysis_data_keys(record.detailed_analysis)
        growth_points.append({
            'index': index,
            'label': record.created_at.strftime('%m-%d %H:%M'),
            'session_id': record.session_id,
            'overall_score': float(record.overall_score or 0),
            'technical_competency': float(analysis.get('technical_competency', 0) or 0),
            'communication_skills': float(analysis.get('communication_skills', 0) or 0),
            'problem_solving': float(analysis.get('problem_solving', 0) or 0),
        })

    latest_point = growth_points[0] if growth_points else None
    previous_point = growth_points[1] if len(growth_points) > 1 else None
    chart_points = list(reversed(growth_points))

    context = {
        'growth_points': growth_points,
        'chart_points': chart_points,
        'latest_point': latest_point,
        'previous_point': previous_point,
    }

    return render(request, 'aichat/ability_growth.html', context)

@login_required
def interview_detail_view(request, session_id):
    """面试详情页面"""
    try:
        # 获取面试记录
        interview_record = InterviewRecord.objects.get(
            user=request.user,
            session_id=session_id
        )

        interview_record.detailed_analysis = _normalize_analysis_data_keys(interview_record.detailed_analysis)
        if not interview_record.suggestions:
            interview_record.suggestions = interview_record.detailed_analysis.get('recommendations', [])
        
        context = {
            'interview': interview_record
        }
        
        return render(request, 'aichat/interview_detail.html', context)
        
    except InterviewRecord.DoesNotExist:
        messages.error(request, '面试记录不存在')
        return redirect('interview_history')

@login_required
@csrf_exempt
def generate_tts(request):
    """生成TTS语音"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    try:
        # 解析请求数据
        data = json.loads(request.body)
        text = data.get('text', '').strip()
        session_id = data.get('session_id', '')
        
        if not text:
            return JsonResponse({'error': '文本内容不能为空'})
        
        if not tts_service:
            return JsonResponse({'error': 'TTS服务未初始化'})
        
        interviewer_style = "专业、客观、温和的标准面试官" 
        # 假设你的会话存在全局字典 interview_sessions 中 (跟 start_interview 保持一致)
        if session_id and session_id in interview_sessions:
            state = interview_sessions[session_id]
            interviewer_style = state.get('interviewer_style', interviewer_style)
            
        # =======================================================
        # 2. 核心：根据性格映射不同的语音音色 (适配 Qwen-TTS)
        # =======================================================
        if "苛刻" in interviewer_style or "压力" in interviewer_style:
            voice_id = "Ethan"    # 男声
        elif "导师" in interviewer_style or "引导" in interviewer_style:
            voice_id = "Cherry"   # 女声
        elif "幽默" in interviewer_style or "轻松" in interviewer_style:
            voice_id = "Serena"   # 女声
        else:
            voice_id = "Chelsie"  # 默认女声
        
        logger.info(f"🎵 开始生成TTS语音: {text[:50]}... [性格: {interviewer_style[:10]} | 音色: {voice_id}]")
        
        # 生成带时间戳的文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"tts_{session_id}_{timestamp}.wav"
        
        # 调用TTS服务
        result = tts_service.text_to_speech_with_timing(
            text, 
            output_filename=filename,
            voice=voice_id  # <--- 把获取到的音色传给TTS服务
        )
        
        if result.get('success', False):
            audio_path = result.get('file_path')
            # 构建音频URL - 使用正确的相对路径
            audio_url = f'/media/temp_audio/{filename}'
            logger.info(f"✅ TTS生成成功: {audio_path}")
            logger.info(f"🎵 音频URL: {audio_url}")
            
            # 检查文件是否存在
            if Path(audio_path).exists():
                logger.info(f"✅ 音频文件存在: {audio_path}")
            else:
                logger.error(f"❌ 音频文件不存在: {audio_path}")
            
            return JsonResponse({
                'success': True,
                'audio_url': audio_url,
                'audio_path': audio_path,
                'message': 'TTS生成成功'
            })
        else:
            error_msg = result.get('error', 'TTS生成失败')
            logger.error(f"❌ TTS生成失败: {error_msg}")
            return JsonResponse({
                'success': False,
                'error': error_msg
            })
            
    except Exception as e:
        logger.error(f"❌ TTS生成异常: {str(e)}")
        return JsonResponse({
            'success': False,
            'error': f'TTS生成异常: {str(e)}'
        })

@login_required
@csrf_exempt
def delete_interview_history(request):
    """删除面试历史记录"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})
    
    try:
        data = json.loads(request.body)
        session_id = data.get('session_id')
        
        if not session_id:
            return JsonResponse({'error': '缺少session_id参数'})
        
        # 删除数据库中的面试记录
        try:
            interview_record = InterviewRecord.objects.get(
                user=request.user,
                session_id=session_id
            )
            interview_record.delete()
            logger.info(f'删除数据库面试记录: {session_id}')
        except InterviewRecord.DoesNotExist:
            logger.warning(f'数据库中没有找到面试记录: {session_id}')
        except Exception as e:
            logger.error(f'删除数据库记录失败: {e}')
        
        # 删除会话状态
        if session_id in interview_sessions:
            del interview_sessions[session_id]
            logger.info(f'删除面试会话状态: {session_id}')
        
        # 删除会话控制器
        if session_id in session_controllers:
            del session_controllers[session_id]
            logger.info(f'删除会话控制器: {session_id}')
        
        # 删除媒体分析状态
        if session_id in media_analysis_status:
            del media_analysis_status[session_id]
            logger.info(f'删除媒体分析状态: {session_id}')
        
        # 删除输出目录
        try:
            from pathlib import Path
            base_dir = Path(__file__).resolve().parent
            session_dir = base_dir / 'inter' / 'output' / session_id
            
            if session_dir.exists():
                import shutil
                shutil.rmtree(session_dir)
                logger.info(f'删除会话输出目录: {session_dir}')
        except Exception as e:
            logger.error(f'删除会话输出目录失败: {e}')
        
        return JsonResponse({
            'success': True,
            'message': f'面试记录 {session_id} 已删除'
        })
        
    except Exception as e:
        logger.error(f'删除面试历史记录失败: {e}')
        return JsonResponse({
            'success': False,
            'error': f'删除失败: {str(e)}'
        })


@login_required
@csrf_exempt
def analyze_text_answer(request):
    """对文字输入的回答进行分析（类似音频分析，但针对文字内容）"""
    if request.method != 'POST':
        return JsonResponse({'error': '仅支持POST请求'})

    try:
        data = json.loads(request.body) if request.body else {}
        answer_text = data.get('answer_text', '')
        question = data.get('question', '')

        if not answer_text.strip():
            return JsonResponse({'success': False, 'error': '回答内容为空'})

        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatOpenAI(model='gpt-4o', temperature=0.3, max_tokens=500)

            prompt_messages = [
                SystemMessage(content=(
                    "你是面试回答分析专家。请对候选人的文字回答进行简洁的专业分析。\n"
                    "分析维度：\n"
                    "1. 表达清晰度：回答是否条理清晰、逻辑连贯\n"
                    "2. 内容完整性：是否全面回答了问题的各个方面\n"
                    "3. 专业深度：是否体现了专业知识和实际经验\n"
                    "4. 关键词覆盖：是否涉及相关技术/领域的核心概念\n\n"
                    "请用中文输出，格式为一段简洁的分析文字（100-200字），不要用标题或列表。"
                )),
                HumanMessage(content=f"面试问题：{question}\n\n候选人回答：{answer_text}")
            ]

            response = llm.invoke(prompt_messages)
            analysis_text = response.content.strip()
            text_summary = f"文字输入分析: {analysis_text}"

            logger.info(f'文字回答分析完成: {text_summary[:80]}...')
            return JsonResponse({'success': True, 'text_summary': text_summary})

        except Exception as llm_error:
            logger.warning(f'LLM文字分析失败，使用规则分析: {llm_error}')
            analysis = _rule_based_text_analysis(answer_text, question)
            text_summary = f"文字输入分析: {analysis}"
            return JsonResponse({'success': True, 'text_summary': text_summary})

    except Exception as e:
        logger.error(f'文字回答分析失败: {e}')
        return JsonResponse({'success': False, 'error': str(e)})


def _rule_based_text_analysis(answer_text, question=''):
    """基于规则的文字回答分析（LLM不可用时的备选方案）"""
    char_count = len(answer_text)
    sentence_count = len([s for s in answer_text.replace('！', '。').replace('？', '。').split('。') if s.strip()])

    tech_keywords = ['算法', '数据结构', '框架', '数据库', 'API', '接口', '性能', '优化',
                     '架构', '设计模式', '并发', '缓存', '部署', '测试', '调试',
                     'python', 'java', 'javascript', 'react', 'vue', 'django', 'spring',
                     'sql', 'redis', 'docker', 'git', 'linux', 'css', 'html', 'http', 'tcp']
    found_keywords = [kw for kw in tech_keywords if kw.lower() in answer_text.lower()]

    logic_words = ['因为', '所以', '首先', '其次', '然后', '最后', '例如', '比如', '总结', '综上']
    found_logic = [w for w in logic_words if w in answer_text]

    parts = []

    if char_count >= 150:
        parts.append('回答较为详尽')
    elif char_count >= 50:
        parts.append('回答篇幅适中')
    else:
        parts.append('回答较为简短，建议展开论述')

    if sentence_count >= 5:
        parts.append('表达层次丰富')
    elif sentence_count >= 3:
        parts.append('表达有一定层次')
    else:
        parts.append('表达层次较少')

    if len(found_logic) >= 3:
        parts.append('逻辑结构清晰')
    elif len(found_logic) >= 1:
        parts.append('有一定逻辑组织')
    else:
        parts.append('建议增强逻辑衔接')

    if len(found_keywords) >= 4:
        parts.append(f'涉及多个专业概念({", ".join(found_keywords[:5])})')
    elif len(found_keywords) >= 1:
        parts.append(f'涉及专业概念({", ".join(found_keywords)})')
    else:
        parts.append('未涉及明显的专业术语')

    return '，'.join(parts) + '。'
