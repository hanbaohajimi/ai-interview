# aichat/interview_graph.py
from __future__ import annotations

import mimetypes
import os
import sys
import logging
import random
import re
from pathlib import Path
from typing import TypedDict, List, Optional, Dict, Any
import json

# 设置日志
logger = logging.getLogger(__name__)

# 项目根路径
inter_path = Path(__file__).resolve().parent / 'inter'
sys.path.append(str(inter_path))

from langchain_core.messages import AIMessage, HumanMessage, AnyMessage, ToolMessage
from inter.data.database.webDatabase import retrieve, get_by_id
from inter.data.database.webDatabase import (
    retrieve,
    get_by_id,
    get_collection,
    DEFAULT_COLLECTION_NAME,
)
# 直接导入inter中的agent
try:
    from agents.question_agent import create_question_agent
    from agents.analysis_agent import InterviewAnalysisInput
    print(" 成功导入inter中的question_agent")
    analysis_agent = None  # 延迟导入，避免初始化vector_db
except ImportError as e:
    print(f" 导入inter中的agent失败: {e}")
    create_question_agent = None
    analysis_agent = None
    InterviewAnalysisInput = None

# ==== 状态定义 ====
class InterviewState(TypedDict):
    resume: str
    round: int
    should_continue: bool
    messages: List[AnyMessage]
    qa_pairs: List[tuple[str, str]]
    audio_summaries: List[str]
    video_summaries: List[str]
    max_rounds: int
    # 新增字段
    interview_completed: bool
    analysis_result: dict
    structured_results: List[dict]
    
    # Web环境特有
    session_id: str
    current_question: str
    waiting_for_answer: bool
    question_collection: str
    knowledge_question_count: int
    resume_question_count: int

    interviewer_style: str


def _resolve_question_type(
    state: InterviewState,
    current_round: int,
    has_last_answer: bool,
    has_knowledge: bool,
) -> tuple[str, str]:
    """按题型设置决定本轮出题类型。"""
    knowledge_count = max(0, int(state.get("knowledge_question_count", 3) or 0))
    resume_count = max(0, int(state.get("resume_question_count", 3) or 0))

    if current_round < knowledge_count:
        if has_knowledge:
            return "knowledge", "题库（从题库候选中选取）"
        print("\033[33m[题型设置] 当前应出基础题，但题库候选为空，回退为简历题\033[0m")
        return "resume", "简历（基于候选人简历提问）"

    adaptive_round_end = knowledge_count + resume_count
    if current_round < adaptive_round_end:
        adaptive_pool = []
        if has_last_answer:
            adaptive_pool.append(("followup", "追问（基于候选人上一轮回答）"))
        adaptive_pool.append(("resume", "简历（基于候选人简历提问）"))
        return random.choice(adaptive_pool)

    return "end", "结束"

# 使用导入的question_agent
if create_question_agent is None:
    print(" question_agent不可用，使用简化版本")
    def create_question_agent():
        """创建简化的面试问题生成器"""
        def question_generator(state):
            current_round = state.get("round", 0)
            resume = state.get("resume", "")
            messages = state.get("messages", [])
            
            # 第一轮：自我介绍
            if current_round == 0:
                return {
                    "next_question": "请先自我介绍一下。1",
                    "should_round": True
                }
            
            # 检查是否超过最大轮次
            if current_round >= 10:
                return {
                    "next_question": None,
                    "should_round": False
                }
            
            # 根据简历内容生成问题
            questions = [
                "请详细介绍一下您的工作经验。",
                "您最擅长的技术栈是什么？",
                "请分享一个您解决过的技术难题。",
                "您如何看待团队协作？",
                "您对新技术的学习态度是怎样的？",
                "请描述一下您的项目经验。",
                "您认为自己的优势是什么？",
                "您对未来的职业规划是什么？",
                "您如何处理工作中的压力？",
                "您对加入我们团队有什么期待？"
            ]
            
            # 选择问题（简单轮询）
            question_index = (current_round - 1) % len(questions)
            question = questions[question_index]
            
            # 判断是否继续（修改逻辑：前9轮继续，第10轮结束）
            should_continue = current_round < 9
            
            return {
                "next_question": question,
                "should_round": should_continue
            }
        
        return question_generator
else:
    print(" 使用inter中的question_agent")

def _get_database_length(collection_name: str = DEFAULT_COLLECTION_NAME) -> int:
    """获取题库长度。"""
    try:
        return int(get_collection(collection_name).count())
    except Exception as e:
        print(f" 获取题库长度失败(collection={collection_name}): {e}")
        return 0

def _extract_question_only(text: str) -> str:
    """
    从类似“题目1. xxx 答案：yyy”中提取问题部分：
    - 取“题目”后面的内容
    - 截到“答案”前面
    """
    content = str(text or "").strip()
    if not content:
        return ""

    # 优先严格匹配“题目...答案...”
    match = re.search(r"题目\s*\d*\.?\s*(.*?)\s*答案[:：]", content, flags=re.S)
    if match:
        return match.group(1).strip()

    # 兜底：只要有“答案”，取答案前
    if "答案：" in content:
        content = content.split("答案：", 1)[0].strip()
    elif "答案:" in content:
        content = content.split("答案:", 1)[0].strip()

    # 去掉题目前缀
    content = re.sub(r"^题目\s*\d*\.?\s*", "", content).strip()
    return content

def _get_question_by_doc_id(doc_id: str, collection_name: str = DEFAULT_COLLECTION_NAME) -> str:
    """根据题库文档ID获取原始题库文本。"""
    try:
        result = get_by_id(doc_id, collection_name=collection_name)
        documents = result.get("documents", []) if isinstance(result, dict) else []
        if documents and documents[0]:
            return _extract_question_only(documents[0])
    except Exception as e:
        print(f" 通过ID获取题库问题失败(collection={collection_name}, doc_id={doc_id}): {e}")
    return ""

def _collect_knowledge_questions(state: InterviewState, current_round: int) -> list[str]:
    """收集题库候选内容（随机ID + 语义检索）。"""
    candidates: list[str] = []
    collection_name = state.get("question_collection", DEFAULT_COLLECTION_NAME)

    # 每轮随机取一个题库ID
    db_len = _get_database_length(collection_name=collection_name)
    random_id = str(random.randint(0, db_len - 1)) if db_len > 0 else str(current_round)
    by_id_question = _get_question_by_doc_id(random_id, collection_name=collection_name)
    if by_id_question:
        candidates.append(by_id_question)

    # 再做一次语义检索，给模型更多题库候选
    try:
        resume = state.get("resume", "")
        last_human_answer = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                last_human_answer = str(msg.content)
                break
        query_text = f"{resume}\n{last_human_answer}".strip() or "前端 面试 题"
        retrieved = retrieve(query_text, top_k=3, collection_name=collection_name)
        docs = retrieved.get("documents", []) if isinstance(retrieved, dict) else []
        for doc in (docs[0] if docs else []):
            q = _extract_question_only(doc)
            if q:
                candidates.append(q)
    except Exception as e:
        print(f" 题库语义检索失败(collection={collection_name}): {e}")

    # 去重保序
    uniq = []
    seen = set()
    for item in candidates:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(key)
    return uniq

# ==== 节点函数 ====
def assistant(state: InterviewState) -> InterviewState:
    """面试官助手函数 - 提问并决定是否继续（与inter项目逻辑一致）"""
    current_round = state.get("round", 0)
    max_rounds = state.get("max_rounds", 10)
    
    # 检查是否超过最大轮次
    if current_round >= max_rounds:
        print(f" 已达到最大轮次 {max_rounds}，结束面试")
        return {
            **state,  # 保留所有原有字段
            "messages": state.get("messages", []) + [AIMessage(content="感谢您的时间，面试结束。")],
            "round": current_round,
            "should_continue": False,
            "interview_completed": True,
            "waiting_for_answer": False
        }
    
    # 每一轮都调用LLM决策
    try:
        print(f" 开始第 {current_round + 1} 轮面试")
        question_agent = create_question_agent()
        knowledge_questions = _collect_knowledge_questions(state, current_round)
        knowledge_questions_text = "\n".join(
            [f"{idx + 1}. {q}" for idx, q in enumerate(knowledge_questions)]
        ) if knowledge_questions else "（无可用题库候选）"

        # 构建历史已问问题（供 AI 去重）
        asked_questions = [
            str(q).strip()
            for q, _ in state.get("qa_pairs", [])
            if str(q).strip()
        ]
        asked_questions_text = "\n".join(
            [f"{i + 1}. {q}" for i, q in enumerate(asked_questions)]
        ) if asked_questions else "（暂无历史问题）"

        # 上一轮问答（供 AI 判断是否追问）
        qa_pairs = state.get("qa_pairs", [])
        if qa_pairs:
            last_q, last_a = qa_pairs[-1]
            last_qa_text = f"上一题：{last_q}\n候选人回答：{last_a}"
        else:
            last_qa_text = "（暂无，这是第一轮）"

        has_last_answer = bool(qa_pairs and str(qa_pairs[-1][1]).strip())
        has_knowledge = knowledge_questions_text != "（无可用题库候选）"
        _type_key, question_type_label = _resolve_question_type(
            state,
            current_round,
            has_last_answer,
            has_knowledge,
        )
        print(f"\033[33m[题型设置] 本轮出题类型: {question_type_label}\033[0m")

        if _type_key == "end":
            return {
                **state,
                "messages": state.get("messages", []) + [AIMessage(content="感谢您的时间，面试结束。")],
                "round": current_round,
                "should_continue": False,
                "interview_completed": True,
                "waiting_for_answer": False,
            }
        
        # 检查是否是LangChain对象还是函数
        if hasattr(question_agent, 'invoke'):
            # 如果是LangChain对象，使用invoke
            # 确保state包含所有必要字段
            complete_state = {
                "resume": state.get("resume", ""),
                "job_requirements": state.get("job_requirements", ""),
                "round": state.get("round", 0),
                "messages": state.get("messages", []),
                "qa_pairs": state.get("qa_pairs", []),
                "audio_summaries": state.get("audio_summaries", []),
                "video_summaries": state.get("video_summaries", []),
                "should_continue": state.get("should_continue", True),
                "current_question": state.get("current_question", ""),
                "waiting_for_answer": state.get("waiting_for_answer", False),
                "interview_completed": state.get("interview_completed", False),
                "analysis_result": state.get("analysis_result", {}),
                "structured_results": state.get("structured_results", []),
                "session_id": state.get("session_id", ""),
                "max_rounds": state.get("max_rounds", 10),
                "knowledge_questions": knowledge_questions_text,
                "asked_questions": asked_questions_text,
                "asked_count": str(len(asked_questions)),
                "last_qa": last_qa_text,
                "question_type": question_type_label,
                "interviewer_style": state.get("interviewer_style", "专业、客观、温和的标准面试官"),
            }
            print(f"\033[31m已问 {len(asked_questions)} 题 | 题库候选: {knowledge_questions_text}\033[0m")
            
            decision = question_agent.invoke(complete_state)
            print(f" 决策结果: {decision}")
            
            messages = []

            force_continue = current_round < max_rounds - 1

            # 在未达到配置题数前，优先保证继续提问，避免被模型提前结束
            if force_continue and not decision.next_question:
                if _type_key == "knowledge" and knowledge_questions:
                    decision.next_question = knowledge_questions[0]
                elif _type_key == "followup":
                    decision.next_question = "请结合你刚才的回答，进一步展开说明具体实现细节。"
                else:
                    decision.next_question = "请结合你的简历，详细介绍一个你深度参与的项目和你的具体职责。"
                decision.should_round = True

            # 如果有下一个问题，则继续
            if decision.next_question and (decision.should_round or force_continue):
                question = str(decision.next_question).strip()
                messages.append(AIMessage(content=question))
                should_continue = current_round < max_rounds - 1
            else:
                # 没有下一个问题，结束面试
                question = "感谢您的时间，面试结束。"
                messages.append(AIMessage(content=question))
                should_continue = False
            
            return {
                **state,  # 保留所有原有字段
                "messages": state.get("messages", []) + messages,
                "round": current_round + 1,  # 增加轮次
                "should_continue": should_continue,
                "interview_completed": not should_continue,
                "current_question": question,
                "waiting_for_answer": should_continue  # 总是等待回答，除非明确结束
            }
        else:
            # 如果是函数，直接调用
            decision = question_agent(state)
            print(f" 决策结果: {decision}")
            
            should_continue = False
            question = ""
            
            # 如果有下一个问题，则继续
            if decision.get("next_question"):
                question = str(decision["next_question"]).strip()
                should_continue = decision.get("should_round", False)
            else:
                # 没有下一个问题，结束面试
                question = "感谢您的时间，面试结束。"
                should_continue = False
            
            return {
                **state,  # 保留所有原有字段
                "messages": state.get("messages", []) + [AIMessage(content=question)],
                "round": current_round + 1,  # 增加轮次
                "should_continue": should_continue,
                "interview_completed": not should_continue,
                "current_question": question,
                "waiting_for_answer": True  # 总是等待回答，除非明确结束
            }
        
    except Exception as e:
        print(f" assistant函数错误: {e}")
        # 异常情况下的兜底处理
        question = "请继续介绍您的经验。"
        return {
            **state,  # 保留所有原有字段
            "messages": state.get("messages", []) + [AIMessage(content=question)],
            "round": current_round + 1,  # 增加轮次
            "should_continue": True,
            "current_question": question,
            "waiting_for_answer": True
        }

def process_tool_results(state: InterviewState) -> InterviewState:
    """处理工具执行结果（与inter项目逻辑一致）"""
    messages = state.get("messages", [])
    qa_pairs = list(state.get("qa_pairs", []))
    audio_summaries = list(state.get("audio_summaries", []))
    video_summaries = list(state.get("video_summaries", []))
    
    # 查找最新的问题和工具结果
    question = None
    tool_result = None
    
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            question = msg.content
        elif isinstance(msg, ToolMessage):
            tool_result = msg.content
            break
    
    if question and tool_result:
        try:
            import json
            result_data = json.loads(tool_result)
            
            # 提取音频摘要和视频摘要
            audio_summary = result_data.get("audio_summary", "")
            video_summary = result_data.get("video_summary", "")
            
            if audio_summary:
                audio_summaries.append(audio_summary)
            if video_summary:
                video_summaries.append(video_summary)
            
            # 将问答对加入记录
            qa_pairs.append((question, audio_summary))
            
            print(f" 本轮问答: Q: {question[:50]}... A: {audio_summary[:50]}...")
            
        except json.JSONDecodeError as e:
            print(f" 解析工具结果失败: {e}")
    
    return {
        **state,  # 保留所有原有字段
        "qa_pairs": qa_pairs,
        "audio_summaries": audio_summaries,
        "video_summaries": video_summaries,
    }



def analyze_interview_performance(state: InterviewState) -> InterviewState:
    """分析面试表现的节点"""
    print("开始面试分析...")
    
    try:
        # 准备分析输入数据
        if InterviewAnalysisInput is not None:
            analysis_input: InterviewAnalysisInput = {
                "resume": state.get("resume", ""),
                "qa_pairs": state.get("qa_pairs", []),
                "audio_summaries": state.get("audio_summaries", []),
                "video_summaries": state.get("video_summaries", []),
                "structured_results": state.get("structured_results", []),
                "question_collection": state.get("question_collection", DEFAULT_COLLECTION_NAME),
            }
        else:
            # 如果InterviewAnalysisInput不可用，使用简化版本
            analysis_input = {
                "resume": state.get("resume", ""),
                "qa_pairs": state.get("qa_pairs", []),
                "audio_summaries": state.get("audio_summaries", []),
                "video_summaries": state.get("video_summaries", []),
                "structured_results": state.get("structured_results", []),
                "question_collection": state.get("question_collection", DEFAULT_COLLECTION_NAME),
            }
        
        # 延迟导入analysis_agent（避免初始化时加载vector_db）
        try:
            from agents.analysis_agent import InterviewAnalysisAgent
            _analysis_agent = InterviewAnalysisAgent()
            print(" 延迟导入 InterviewAnalysisAgent 成功")
        except Exception as e:
            print(f" 延迟导入 InterviewAnalysisAgent 失败: {e}")
            _analysis_agent = None
        
        # 如果analysis_agent可用，使用它进行分析
        if _analysis_agent is not None:
            analysis_result = _analysis_agent.analyze_interview(analysis_input)
            
            # 构建结果字典
            result_dict = {
                "overall_score": analysis_result.overall_score,
                "technical_competency": analysis_result.technical_competency,
                "communication_skills": analysis_result.communication_skills,
                "problem_solving": analysis_result.problem_solving,
                "strengths": analysis_result.strengths,
                "weaknesses": analysis_result.weaknesses,
                "recommendations": analysis_result.recommendations,
                "key_insights": analysis_result.key_insights,
                "behavioral_analysis": analysis_result.behavioral_analysis,
                "detailed_analysis": analysis_result.detailed_analysis
            }
            
            print(f"总体评分: {analysis_result.overall_score}/100")
            print(f"主要优势: {', '.join(analysis_result.strengths[:2])}")
            
            return {
                "analysis_result": result_dict,
                "messages": state.get("messages", []) + [AIMessage(content=f"面试分析已完成。候选人总体评分：{analysis_result.overall_score}/100")]
            }
        else:
            # 如果analysis_agent不可用，返回简化结果
            print(" analysis_agent不可用，使用简化分析")
            qa_pairs = state.get("qa_pairs", [])
            audio_summaries = state.get("audio_summaries", [])
            video_summaries = state.get("video_summaries", [])
            
            # 调试信息
            print(f" 分析数据: qa_pairs={len(qa_pairs)}, audio_summaries={len(audio_summaries)}, video_summaries={len(video_summaries)}")
            
            # 计算简单的评分
            total_rounds = len(qa_pairs)
            if total_rounds == 0:
                overall_score = 0
            else:
                # 简单的评分逻辑：基于轮次数量
                overall_score = min(100, total_rounds * 10)
            
            analysis_result = {
                "overall_score": overall_score,
                "technical_competency": overall_score,
                "communication_skills": overall_score,
                "problem_solving": overall_score,
                "strengths": ["完成了面试流程"],
                "weaknesses": ["需要更详细的分析"],
                "recommendations": ["建议进行更深入的评估"],
                "key_insights": [f"完成了{total_rounds}轮面试"],
                "behavioral_analysis": "面试流程正常完成",
                "detailed_analysis": {
                    "total_rounds": total_rounds,
                    "audio_analysis_count": len(audio_summaries),
                    "video_analysis_count": len(video_summaries)
                }
            }
            
            print("面试分析完成")
            print(f"总体评分: {overall_score}/100")
            
            return {
                "analysis_result": analysis_result,
                "messages": state.get("messages", []) + [AIMessage(content=f"面试分析已完成。候选人总体评分：{overall_score}/100")]
            }
            
    except Exception as e:
        print(f" 面试分析失败: {e}")
        return {
            "analysis_result": {
                "overall_score": 0,
                "error": str(e)
            },
            "messages": state.get("messages", []) + [AIMessage(content=f"面试分析失败: {str(e)}")]
        }

def route_after_tools(state: InterviewState) -> str:
    """工具执行后的路由决策"""
    should_continue = state.get("should_continue", False)
    interview_completed = state.get("interview_completed", False)
    
    if should_continue:
        route = "process_results"
    elif interview_completed:
        route = "analyze_performance"
    else:
        route = "__end__"
        
    print(f"工具后路由: should_continue={should_continue}, completed={interview_completed} -> {route}")
    return route

def route_after_analysis(state: InterviewState) -> str:
    """面试分析后的路由决策"""
    print("分析完成，结束流程")
    return "__end__"

# ==== 构建图 ====
from langgraph.graph import StateGraph, START, END

g = StateGraph(InterviewState)

# 添加节点
g.add_node("assistant", assistant)
g.add_node("process_results", process_tool_results)
g.add_node("analyze_performance", analyze_interview_performance)

# 添加边
g.add_edge(START, "assistant")

# 条件路由
g.add_conditional_edges("assistant", route_after_tools, {
    "process_results": "process_results",
    "analyze_performance": "analyze_performance",
    "__end__": END
})

# 处理完结果后回到assistant继续下一轮
g.add_edge("process_results", "assistant")

# 分析完成后结束
g.add_edge("analyze_performance", END)

print("图结构验证:")
print(f"节点: {list(g.nodes.keys())}")

interview_graph = g.compile()

print("图编译成功!")

# ==== Web环境接口函数 ====
def create_interview_session(
    resume_text: str,
    job_requirements: str,
    session_id: str,
    question_collection: str = DEFAULT_COLLECTION_NAME,
    knowledge_question_count: int = 3,
    resume_question_count: int = 3,
    interviewer_style: str = "专业、客观、温和的标准面试官" 
) -> Dict[str, Any]:
    """创建新的面试会话"""
    total_rounds = max(1, int(knowledge_question_count or 0) + int(resume_question_count or 0))

    init_state: InterviewState = {
        "resume": resume_text,
        "round": 0,
        "max_rounds": total_rounds,
        "messages": [],
        "should_continue": True,
        "job_requirements": job_requirements,
        "qa_pairs": [],
        "audio_summaries": [],
        "video_summaries": [],
        "session_id": session_id,
        "question_collection": question_collection,
        "knowledge_question_count": max(0, int(knowledge_question_count or 0)),
        "resume_question_count": max(0, int(resume_question_count or 0)),
        "current_question": "",
        "waiting_for_answer": False,
        # 新增字段
        "interview_completed": False,
        "analysis_result": {},
        "structured_results": [],
        "interviewer_style": interviewer_style
    }
    
    return init_state

def get_next_question(state: InterviewState) -> Dict[str, Any]:
    """获取下一个面试问题（与inter项目逻辑一致）"""
    try:
        # 检查当前状态
        current_round = state.get("round", 0)
        current_question = state.get("current_question", "")
        waiting_for_answer = state.get("waiting_for_answer", False)
        
        # 如果正在等待答案，返回当前问题
        if waiting_for_answer and current_question:
            return {
                "success": True,
                "question": current_question,
                "should_continue": state.get("should_continue", True),
                "round": current_round,
                "state": state
            }
        
        # 如果不在等待答案，说明需要获取下一个问题
        # 调用assistant函数获取问题
        result = assistant(state)
        
        # 获取最新的AI消息（最后一个AIMessage）
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            question_text = ai_messages[-1].content
        else:
            question_text = "请先自我介绍一下2。"
        
        return {
            "success": True,
            "question": question_text,
            "should_continue": result.get("should_continue", True),
            "round": result.get("round", 1),
            "state": result
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "state": state
        }

def submit_answer(state: InterviewState, answer_text: str, audio_summary: str = "", video_summary: str = "") -> Dict[str, Any]:
    """提交面试者答案 - 与inter项目的process_tool_results逻辑一致"""
    try:
        # 添加人类消息
        new_messages = state["messages"] + [HumanMessage(content=answer_text)]
        
        # 获取当前问题（最后一个AIMessage）
        ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            question_text = ai_messages[-1].content
        else:
            question_text = "(问题丢失)"
        
        # 更新状态 - 与process_tool_results逻辑一致
        qa_pairs = list(state.get("qa_pairs", []))
        audio_summaries = list(state.get("audio_summaries", []))
        video_summaries = list(state.get("video_summaries", []))
        
        # 直接添加新的问答对（与inter项目一致）
        if question_text and (answer_text or audio_summary):
            # 提取音频转录文本
            transcript = answer_text
            if audio_summary.strip():
                # 尝试从音频摘要中提取转录文本
                if "音频分析:" in audio_summary:
                    transcript_start = audio_summary.find("音频分析:") + 5
                    transcript_end = audio_summary.find(" - 语速:")
                    if transcript_end > transcript_start:
                        transcript = audio_summary[transcript_start:transcript_end].strip()
                
                # 检查转录文本是否有效
                if not transcript or transcript == "音频中没有语音内容。":
                    transcript = answer_text
            
            # 添加问答对（与inter项目一致）
            qa_pairs.append((question_text, transcript))
            
            # 添加或更新音频和视频摘要（按索引对齐 qa_pairs）
            # 若流式分析器已写入当前轮次，则更新而非追加，避免重复
            target_idx = len(qa_pairs) - 1
            while len(audio_summaries) <= target_idx:
                audio_summaries.append("")
            audio_summaries[target_idx] = audio_summary.strip() or ""
                
            while len(video_summaries) <= target_idx:
                video_summaries.append("")
            video_summaries[target_idx] = video_summary.strip() or ""
            
            logger.info(f' 本轮问答: Q: {question_text[:50]}... A: {transcript[:50]}...')
        
        updated_state = {
            **state,
            "messages": new_messages,
            "qa_pairs": qa_pairs,
            "audio_summaries": audio_summaries,
            "video_summaries": video_summaries,
            "waiting_for_answer": False  # 答案已提交，不再等待
            # 注意：这里不增加轮次，轮次增加由assistant函数负责
        }
        
        # 不在这里调用assistant函数，由views.py中的submit_interview_answer负责调用
        return {
            "success": True,
            "state": updated_state
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "state": state
        }

def analyze_interview(state: InterviewState) -> Dict[str, Any]:
    """分析面试表现"""
    try:
        result = analyze_interview_performance(state)
        return {
            "success": True,
            "analysis_result": result.get("analysis_result", {}),
            "state": result
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "state": state
        }

# ==== 默认岗位需求 ====
DEFAULT_JOB_REQUIREMENTS = """
1. 核心技能：熟练掌握Python/JavaScript，具备良好的编程基础和算法思维；
2. 经验要求：有实际项目开发经验，熟悉Web开发技术栈；
3. 岗位职责：负责系统功能开发，参与技术方案设计，与团队协作完成项目目标；
4. 软技能：具备良好的沟通能力、学习能力和团队合作精神；
5. 加分项：有AI/机器学习相关经验，熟悉Django/React等框架。
"""

# ==== 测试函数 ====
if __name__ == "__main__":
    # 测试面试流程
    session_id = "test_session_001"
    sample_resume = "张三，25岁，计算机科学专业，有2年Web开发经验，熟悉Python、JavaScript等技术。"
    
    # 创建会话
    state = create_interview_session(sample_resume, DEFAULT_JOB_REQUIREMENTS, session_id)
    
    # 获取第一个问题
    result = get_next_question(state)
    if result["success"]:
        print(f"第一个问题: {result['question']}")
        state = result["state"]
    else:
        print(f"获取问题失败: {result['error']}")
        exit(1)
    
    # 模拟多轮面试
    answers = [
        "你好，我是张三，今年25岁，计算机科学专业毕业，有2年的Web开发经验。",
        "我有2年的Web开发经验，主要在阿里巴巴做前端开发，使用React和TypeScript技术栈。",
        "我遇到的最大技术挑战是在线教育平台的实时视频流处理，通过WebRTC技术解决了跨浏览器兼容性问题。",
        "我认为团队协作非常重要，我经常与后端、产品、设计团队密切配合，确保项目按时交付。",
        "我对新技术很感兴趣，经常学习新技术并尝试应用到项目中，比如最近在学习AI相关技术。",
        "我参与过电商推荐系统的前端优化，使用React+TypeScript提升了用户体验和转化率15%。",
        "我认为我的优势是学习能力强，技术基础扎实，有良好的团队协作精神。",
        "我希望能在技术深度和广度上都有所提升，成为一名全栈工程师。",
        "我会通过合理的时间管理和优先级排序来处理工作压力，保持高效的工作状态。",
        "我希望加入一个技术氛围浓厚、有挑战性的团队，与优秀的同事一起成长。"
    ]
    
    for i, answer in enumerate(answers, 1):
        print(f"\n--- 第{i}轮回答 ---")
        print(f"回答: {answer}")
        
        result = submit_answer(state, answer)
        if result["success"]:
            print(f" 第{i}轮答案提交成功")
            state = result["state"]
            
            # 获取下一个问题
            ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
            if ai_messages:
                next_question = ai_messages[-1].content
                print(f"下一个问题: {next_question}")
                
                # 检查是否结束
                if "面试结束" in next_question or not state.get("should_continue", True):
                    print(" 面试已结束")
                    break
            else:
                print("未找到下一个问题")
                break
        else:
            print(f" 第{i}轮答案提交失败: {result['error']}")
            break
    
    # 测试分析功能
    print("\n=== 测试分析功能 ===")
    analysis_result = analyze_interview(state)
    if analysis_result["success"]:
        print("分析成功")
        print(f"分析结果: {analysis_result['analysis_result']}")
    else:
        print(f"分析失败: {analysis_result['error']}")
