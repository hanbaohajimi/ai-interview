# agents/analysis_agent.py
from typing import TypedDict, List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from tools.web_search import (
    search_and_save_tool,
    query_knowledge_base_tool,
    search_bilibili_video_tool,
    search_official_doc_tool,
)
from data.database.webDatabase import retrieve, DEFAULT_COLLECTION_NAME
from tools.vector_db import vector_db
import json
import re

class InterviewAnalysisInput(TypedDict):
    """面试分析输入"""
    resume: str
    qa_pairs: List[tuple[str, str]]
    audio_summaries: List[str] 
    video_summaries: List[str]
    structured_results: Optional[List[Dict[str, Any]]]
    question_collection: Optional[str]

class AnalysisResult(BaseModel):
    """分析结果结构"""
    overall_score: float = Field(description="总体评分 (0-100)")
    technical_competency: float = Field(description="技术能力评分 (0-100)")
    communication_skills: float = Field(description="沟通能力评分 (0-100)")
    problem_solving: float = Field(description="问题解决能力评分 (0-100)")
    
    strengths: List[str] = Field(description="候选人优势")
    weaknesses: List[str] = Field(description="需要改进的方面")
    recommendations: List[str] = Field(description="招聘建议")
    
    key_insights: List[str] = Field(description="关键洞察")
    behavioral_analysis: str = Field(description="行为分析总结")
    
    detailed_analysis: Dict[str, Any] = Field(description="详细分析数据")

class InterviewAnalysisAgent:
    def __init__(self):
        try:
            self.llm = ChatOpenAI(
                model="gpt-4o",
                temperature=0.1,
                max_tokens=4000
            )
            self.llm_available = True
        except Exception as e:
            print(f"LLM初始化失败: {e}")
            print("请设置OPENAI_API_KEY环境变量")
            self.llm = None
            self.llm_available = False
        
        # 工具列表
        self.tools = [query_knowledge_base_tool, retrieve]
        self.tool_registry = {
            "query_knowledge_base_tool": query_knowledge_base_tool,
            "search_and_save_tool": search_and_save_tool,
            "search_bilibili_video_tool": search_bilibili_video_tool,
            "search_official_doc_tool": search_official_doc_tool,
            "retrieve": retrieve,
        }
        
        # 绑定工具到LLM
        if self.llm_available:
            self.llm_with_tools = self.llm.bind_tools(self.tools)
        else:
            self.llm_with_tools = None
        self.current_question_collection = DEFAULT_COLLECTION_NAME
        
        # self.analysis_prompt = ChatPromptTemplate.from_messages([
        #     ("system", """你是一位资深的人力资源专家和技术面试官。你的任务是分析候选人的面试表现，提供专业的评估报告。

        #         分析维度包括：
        #         1. 技术能力：专业知识、问题解决、代码质量等
        #         2. 沟通能力：表达清晰度、逻辑性、互动质量等  
        #         3. 行为表现：自信度、情绪状态、非语言表现等
        #         4. 综合素质：学习能力、适应性、团队合作等

        #         你可以使用以下工具来增强分析：
        #         - query_knowledge_base_tool: 查询已有的面试评估知识库
        #         - search_and_save_tool: 搜索相关的面试评估标准和行业基准

        #         请基于提供的面试数据进行全面分析，并给出专业建议。"""),
                            
        #                     ("human", """请分析以下面试数据：

        #         候选人简历：
        #         {resume}

        #         问答对话分析：
        #         {qa_conversation}

        #         音频分析摘要：
        #         {audio_analysis}

        #         视频分析摘要：  
        #         {video_analysis}

        #         请进行全面的面试分析，包括：
        #         1. 各维度评分 (0-100分)
        #         2. 优势和不足
        #         3. 招聘建议
        #         4. 行为分析
        #         5. 关键洞察

        #         先查询知识库中的相关评估标准，如果没有找到相关信息，请搜索最新的面试评估方法。""")
        #                 ])
    
    def _format_qa_conversation(self, qa_pairs: List[tuple[str, str]]) -> str:
        """格式化问答对话"""
        conversation = ""
        for i, (question, answer) in enumerate(qa_pairs, 1):
            conversation += f"第{i}轮：\n"
            conversation += f"问题：{question}\n"
            conversation += f"回答：{answer}\n\n"
        
        print(f"\033[33m{conversation}\033[0m")
        return conversation
    
    def _extract_behavioral_insights(self, audio_summaries: List[str], video_summaries: List[str]) -> str:
        """提取行为洞察"""
        insights = []
        
        # 音频分析洞察
        if audio_summaries:
            audio_text = " ".join(audio_summaries)
            insights.append(f"语音表现：{audio_text}")
        
        # 视频分析洞察  
        if video_summaries:
            video_text = " ".join(video_summaries)
            insights.append(f"视觉表现：{video_text}")
            
        return " | ".join(insights) if insights else "暂无行为分析数据"
    
    def analyze_interview(self, input_data: InterviewAnalysisInput) -> AnalysisResult:
        """执行面试分析"""
        print(f"\033[35m开始面试分析... \033[0m")
        self.current_question_collection = (
            input_data.get("question_collection") or DEFAULT_COLLECTION_NAME
        )
        print(f"\033[36m[analysis_agent] 当前题库集合: {self.current_question_collection}\033[0m")
        
        # 检查LLM是否可用
        if not self.llm_available:
            print("LLM不可用，使用基础分析模式")
            try:
                return self._create_basic_analysis(input_data)
            except Exception as e:
                print(f"基础分析模式失败: {e}")
                return self._create_fallback_analysis(input_data)
        
        # 格式化输入数据
        qa_conversation = self._format_qa_conversation(input_data["qa_pairs"])
        audio_analysis = " | ".join(input_data["audio_summaries"])
        video_analysis = " | ".join(input_data["video_summaries"])

        
        # ===== DEBUG 蓝色：打印 analysis_agent 接收到的原始输入 =====
        BLUE = "\033[34m"
        RESET = "\033[0m"
        print(f"{BLUE}{'='*60}{RESET}")
        print(f"{BLUE}[analysis_agent] 接收到的原始输入数据:{RESET}")
        print(f"{BLUE}  resume 长度     : {len(input_data.get('resume', ''))} 字符{RESET}")
        print(f"{BLUE}  resume 前300字  :\n{input_data.get('resume', '')[:300]}{RESET}")
        print(f"{BLUE}  qa_pairs 数量   : {len(input_data.get('qa_pairs', []))}{RESET}")
        for i, (q, a) in enumerate(input_data.get("qa_pairs", []), 1):
            print(f"{BLUE}  [{i}] 问: {q}{RESET}")
            print(f"{BLUE}      答: {str(a)[:150]}{RESET}")
        print(f"{BLUE}  audio_summaries : {input_data.get('audio_summaries', [])}{RESET}")
        print(f"{BLUE}  video_summaries : {input_data.get('video_summaries', [])}{RESET}")
        print(f"{BLUE}  structured_results 数量: {len(input_data.get('structured_results') or [])}{RESET}")
        print(f"{BLUE}{'='*60}{RESET}")

        
        # # 准备分析提示
        # formatted_prompt = self.analysis_prompt.format_messages(
        #     resume=input_data["resume"],
        #     qa_conversation=qa_conversation,
        #     audio_analysis=audio_analysis,
        #     video_analysis=video_analysis
        # )
        # # ===== DEBUG 蓝色：打印最终发给 LLM 的提示词 =====
        # print(f"{BLUE}[analysis_agent] 最终提示词:{RESET}")
        # for idx, msg in enumerate(formatted_prompt, 1):
        #     role = getattr(msg, "type", "unknown")
        #     content = getattr(msg, "content", "")
        #     print(f"{BLUE}[{idx}] {role}:\n{content}{RESET}")
        # print(f"{BLUE}{'='*60}{RESET}")
        # # =========================================================
        try:
            # 第一步：各维度初步分析（分数+理由）
            analysis_result = self._parse_analysis_result(input_data)
            # 第二步：洞察（优势、不足、建议、关键洞察）直接使用，不再用AI分析
            insights = self._extract_insights_from_content(input_data, "")

            # 第三步：AI 仅根据 analysis_result 推断四个最终分数
            scores = self._infer_final_scores_from_analysis(analysis_result)

            final_result = AnalysisResult(
                overall_score=scores["overall"],
                technical_competency=scores["technical"],
                communication_skills=scores["communication"],
                problem_solving=scores["problem_solving"],
                strengths=insights["strengths"],
                weaknesses=insights["weaknesses"],
                recommendations=insights["recommendations"],
                key_insights=insights["key_insights"],
                behavioral_analysis=self._extract_behavioral_insights(
                    input_data["audio_summaries"],
                    input_data["video_summaries"]
                ),
                detailed_analysis={
                    "timestamp": input_data.get("timestamp", ""),
                    "interview_duration": len(input_data["qa_pairs"]) * 5,
                    "scoring_method": "dynamic_analysis",
                    "initial_analysis": analysis_result,
                }
            )

            self._save_analysis_to_db(final_result, input_data)
            return final_result
            
            
        except Exception as e:
            print(f"面试分析失败: {e}")
            return self._create_fallback_analysis(input_data)
    
    def _handle_tool_calls(self, response, input_data: InterviewAnalysisInput):
        """处理工具调用"""
        if hasattr(response, 'tool_calls') and response.tool_calls:
            print(f"处理 {len(response.tool_calls)} 个工具调用")
            
            tool_results = []
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                print(f"调用工具: {tool_name} - {tool_args}")
                result = self._invoke_tool(tool_name, tool_args)
                
                tool_results.append(f"{tool_name}: {result}")
            
            # 使用工具结果重新生成分析
            # enhanced_prompt = f"""基于以下工具查询结果，请提供详细的面试分析：

            #         工具查询结果：
            #         {chr(10).join(tool_results)}

            #         原始面试数据：
            #         简历：{input_data['resume']}
            #         问答：{self._format_qa_conversation(input_data['qa_pairs'])}
            #         音频分析：{' | '.join(input_data['audio_summaries'])}
            #         视频分析：{' | '.join(input_data['video_summaries'])}

            #         请给出综合评估，包括各维度评分、优势劣势、招聘建议等。"""

            # enhanced_response = self.llm.invoke([HumanMessage(content=enhanced_prompt)])
            # return enhanced_response
            return tool_results
        
        return response

    def _invoke_tool(self, tool_name: str, tool_args: dict) -> str:
        """统一调用已绑定工具，兼容 LangChain Tool 和普通函数。"""
        tool = self.tool_registry.get(tool_name)
        if tool is None:
            return f"未知工具: {tool_name}"

        try:
            if hasattr(tool, "invoke"):
                result = tool.invoke(tool_args)
            elif isinstance(tool_args, dict):
                result = tool(**tool_args)
            else:
                result = tool(tool_args)
        except Exception as e:
            return f"工具 {tool_name} 调用失败: {e}"

        if isinstance(result, (dict, list)):
            return json.dumps(result, ensure_ascii=False)
        return str(result)

    def _extract_first_url(self, text: str) -> Optional[str]:
        """从文本中提取首个 URL。"""
        if not isinstance(text, str):
            return None
        match = re.search(r"https?://[^\s)\]>\"']+", text)
        return match.group(0) if match else None

    def _strip_recommendation_links(self, text: str) -> str:
        """移除模型建议中可能夹带的旧链接。"""
        if not isinstance(text, str):
            return ""

        cleaned = text
        cleaned = re.sub(r"^\s*文档链接[:：].*$", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"^\s*B站视频[:：].*$", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", "", cleaned)
        cleaned = re.sub(r"https?://[^\s)\]>\"']+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip(" ，。；;、\n")

    def _search_resource_tool(self, tool_name: str, topic: str) -> dict:
        """调用结构化搜索工具并返回完整结果。"""
        result = self._invoke_tool(tool_name, {"topic": topic})
        try:
            parsed = json.loads(result)
        except Exception:
            return {}

        if not isinstance(parsed, dict):
            return {}
        return parsed

    def _format_recommendation_entry(self, advice: str, doc_items: List[dict], video_item: Optional[dict]) -> str:
        """将建议统一格式化为多行结构。"""
        lines = [advice]
        for index, doc_item in enumerate(doc_items[:2], 1):
            if doc_item and doc_item.get("url"):
                lines.append(f"文档链接{index}：[{doc_item.get('title') or f'参考文档{index}'}]({doc_item['url']})")
        if video_item and video_item.get("url"):
            lines.append(f"B站视频：[{video_item.get('title') or 'B站视频'}]({video_item['url']})")
        return "\n".join(lines)

    def _ensure_recommendation_links(self, recommendations: List[str]) -> List[str]:
        """为建议补充 2 个官方文档链接和 1 个 B 站视频链接。"""
        enriched = []

        for recommendation in recommendations or []:
            advice = self._strip_recommendation_links(recommendation) or str(recommendation).strip()
            doc_result = self._search_resource_tool("search_official_doc_tool", advice)
            video_result = self._search_resource_tool("search_bilibili_video_tool", advice)

            doc_items = doc_result.get("candidates") if isinstance(doc_result.get("candidates"), list) else []
            video_item = video_result.get("best_match") if isinstance(video_result.get("best_match"), dict) else None

            enriched.append(self._format_recommendation_entry(advice, doc_items, video_item))

        return enriched
    
    def _infer_final_scores_from_analysis(self, analysis_result: dict) -> dict:
        """仅根据四维度分析结果推断最终分数，不再分析其他内容"""
        qa = analysis_result.get("qa_adjustment") or {}
        comm = analysis_result.get("comm_adjustment") or {}
        depth = analysis_result.get("depth_adjustment") or {}
        overall_adj = analysis_result.get("overall_adjustment") or {}

        def _score(v):
            return float(v["score"]) if isinstance(v, dict) and "score" in v else 75.0

        content = (
            f"问答质量：{_score(qa)}分，理由：{qa.get('reason', '无')}\n"
            f"沟通表现：{_score(comm)}分，理由：{comm.get('reason', '无')}\n"
            f"内容深度：{_score(depth)}分，理由：{depth.get('reason', '无')}\n"
            f"整体表现：{_score(overall_adj)}分，理由：{overall_adj.get('reason', '无')}\n\n"
            "请仅根据以上四个维度的分数和理由，推断并返回以下四个最终分数（0-100）：\n"
            "overall_score（总体评分）、technical_competency（技术能力）、communication_skills（沟通能力）、problem_solving（问题解决能力）。\n"
            "请严格返回如下JSON格式（不要包含其他内容）：\n"
            '{"overall_score": 分数, "technical_competency": 分数, "communication_skills": 分数, "problem_solving": 分数}'
        )
        prompt = "你是一位资深面试官。根据各维度的评分和理由，综合推断候选人的最终四项分数。"
        result = self._ai_evaluate(prompt, content)
        if result and all(k in result for k in ["overall_score", "technical_competency", "communication_skills", "problem_solving"]):
            return {
                "overall": max(0, min(100, float(result["overall_score"]))),
                "technical": max(0, min(100, float(result["technical_competency"]))),
                "communication": max(0, min(100, float(result["communication_skills"]))),
                "problem_solving": max(0, min(100, float(result["problem_solving"]))),
            }
        return {
            "overall": _score(overall_adj),
            "technical": _score(qa),
            "communication": _score(comm),
            "problem_solving": _score(depth),
        }

    def _parse_analysis_result(self, input_data: InterviewAnalysisInput) -> dict:
        """解析分析结果"""
        try:
            # content = response.content if hasattr(response, 'content') else str(response)
            
            # 动态评分系统
            scores = self._calculate_dynamic_scores(input_data)

            return {
                "qa_adjustment": scores["qa_adjustment"],
                "comm_adjustment": scores["comm_adjustment"],
                "depth_adjustment": scores["depth_adjustment"],
                "overall_adjustment": scores["overall_adjustment"]
            }
            # return AnalysisResult(
            #     overall_score=scores["overall"],
            #     technical_competency=scores["technical"],
            #     communication_skills=scores["communication"],
            #     problem_solving=scores["problem_solving"],
                
            #     strengths=insights["strengths"],
            #     weaknesses=insights["weaknesses"],
            #     recommendations=insights["recommendations"],
                
            #     key_insights=insights["key_insights"],
            #     behavioral_analysis=self._extract_behavioral_insights(
            #         input_data["audio_summaries"], 
            #         input_data["video_summaries"]
            #     ),
                
            #     detailed_analysis={
            #         "timestamp": input_data.get("timestamp", ""),
            #         "interview_duration": len(input_data["qa_pairs"]) * 5,
            #         "scoring_method": "dynamic_analysis"
            #     }
            # )
            
        except Exception as e:
            print(f"解析分析结果失败: {e}")
            return {
                "qa_adjustment": {"score": 75.0, "reason": "解析失败"},
                "comm_adjustment": {"score": 75.0, "reason": "解析失败"},
                "depth_adjustment": {"score": 75.0, "reason": "解析失败"},
                "overall_adjustment": {"score": 75.0, "reason": "解析失败"},
            }
    
    def _create_basic_analysis(self, input_data: InterviewAnalysisInput) -> AnalysisResult:
        """创建基础分析结果（无LLM模式）- 使用动态评分"""
        analysis_result = self._calculate_dynamic_scores(input_data)
        insights = self._extract_insights_from_content(input_data, "")
        scores = self._infer_final_scores_from_analysis(analysis_result)

        def _s(v):
            return v["score"] if isinstance(v, dict) and "score" in v else 75.0

        return AnalysisResult(
            overall_score=scores["overall"],
            technical_competency=scores["technical"],
            communication_skills=scores["communication"],
            problem_solving=scores["problem_solving"],
            strengths=insights["strengths"],
            weaknesses=insights["weaknesses"],
            recommendations=insights["recommendations"],
            key_insights=insights["key_insights"],
            behavioral_analysis=self._extract_behavioral_insights(
                input_data["audio_summaries"],
                input_data["video_summaries"]
            ),
            detailed_analysis={
                "mode": "basic_dynamic_analysis",
                "qa_count": len(input_data["qa_pairs"]),
                "audio_segments": len(input_data["audio_summaries"]),
                "video_segments": len(input_data["video_summaries"]),
                "note": "使用动态评分系统（基础模式）",
                "scoring_breakdown": {
                    "qa_score": _s(analysis_result.get("qa_adjustment")),
                    "comm_score": _s(analysis_result.get("comm_adjustment")),
                    "depth_score": _s(analysis_result.get("depth_adjustment")),
                    "overall_score": _s(analysis_result.get("overall_adjustment")),
                }
            }
        )
    
    def _create_fallback_analysis(self, input_data: InterviewAnalysisInput) -> AnalysisResult:
        """创建备用分析结果"""
        return AnalysisResult(
            overall_score=75.0,
            technical_competency=75.0,
            communication_skills=75.0,
            problem_solving=75.0,
            
            strengths=["基础表现良好"],
            weaknesses=["需要进一步评估"],
            recommendations=["建议安排技术复试"],
            
            key_insights=["面试数据分析中遇到技术问题"],
            behavioral_analysis="分析系统暂时不可用",
            
            detailed_analysis={
                "error": "分析过程遇到问题，使用备用评估",
                "qa_count": len(input_data["qa_pairs"])
            }
        )
    
    def _save_analysis_to_db(self, analysis: AnalysisResult, input_data: InterviewAnalysisInput):
        """保存分析结果到向量数据库"""
        try:
            analysis_text = f"""
            面试分析报告：
            总体评分：{analysis.overall_score}
            技术能力：{analysis.technical_competency}
            沟通能力：{analysis.communication_skills}
            问题解决能力：{analysis.problem_solving}

            优势：{', '.join(analysis.strengths)}
            不足：{', '.join(analysis.weaknesses)}
            建议：{', '.join(analysis.recommendations)}

            关键洞察：{', '.join(analysis.key_insights)}
            行为分析：{analysis.behavioral_analysis}
            """
            
            vector_db.add_document(
                text=analysis_text,
                metadata={
                    "source": "interview_analysis",
                    "type": "analysis_report",
                    "overall_score": analysis.overall_score,
                    "candidate_summary": (input_data.get("resume") or "")[:100]
                }
            )
            
            print("✅ 分析结果已保存到知识库")
            
        except Exception as e:
            print(f"保存分析结果失败: {e}")
    
    def _ai_evaluate(self, prompt: str, content: str) -> dict:
        """调用AI进行评估。
        
        Args:
            prompt: 系统提示词，描述评分规则和返回格式要求。
            content: 需要评估的具体内容。
            tools: 使用的工具列表。
        Returns:
            AI返回的解析后的dict，失败时返回空dict。
        """
        if not self.llm_available:
            print("\033[33m[AI评估] LLM不可用，跳过AI评分\033[0m")
            return {}
        
        try:
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content=content),
            ]
            response = self.llm_with_tools.invoke(messages)

            tool_rounds = 0
            while hasattr(response, "tool_calls") and response.tool_calls and tool_rounds < 4:
                tool_rounds += 1
                print(f"\033[36m[AI评估] 检测到 {len(response.tool_calls)} 个工具调用\033[0m")
                messages.append(response)

                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call.get("args", {})
                    result = self._invoke_tool(tool_name, tool_args)
                    messages.append(
                        ToolMessage(
                            content=result,
                            tool_call_id=tool_call["id"]
                        )
                    )

                response = self.llm_with_tools.invoke(messages)

            resp_text = (response.content or "").strip()
            if not resp_text:
                print("\033[33m[AI评估] 模型未返回可解析内容\033[0m")
                return {}
            if resp_text.startswith("```"):
                resp_text = resp_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return json.loads(resp_text)
        except json.JSONDecodeError as e:
            print(f"\033[33m[AI评估] JSON解析失败: {e}\033[0m")
            return {}
        except Exception as e:
            print(f"\033[33m[AI评估] 调用失败: {e}\033[0m")
            return {}

    def _calculate_dynamic_scores(self, input_data: InterviewAnalysisInput) -> dict:
        """动态计算评分 - 调用四个维度评分函数"""
        qa_pairs = input_data.get("qa_pairs", [])
        audio_summaries = input_data.get("audio_summaries", [])
        video_summaries = input_data.get("video_summaries", [])
        resume = input_data.get("resume", "")

        qa_adjustment = self._evaluate_qa_quality(qa_pairs, resume)
        comm_adjustment = self._evaluate_communication(audio_summaries, video_summaries)
        depth_adjustment = self._evaluate_content_depth(qa_pairs)
        overall_adjustment = self._evaluate_overall_performance(input_data)
        
        
        return {
            "qa_adjustment": qa_adjustment,
            "comm_adjustment": comm_adjustment,
            "depth_adjustment": depth_adjustment,
            "overall_adjustment": overall_adjustment
        }

    def _evaluate_qa_quality(self, qa_pairs: list, resume: str) -> dict:
        """评估问答质量 (0-100分) - AI评分，失败回退公式，返回 {score, reason}"""
        if not qa_pairs:
            return {"score": 0.0, "reason": "无问答数据"}
        qa_text = "\n".join([f"问：{q}\n答：{a}" for q, a in qa_pairs])
        print(f"\033[35m{qa_text}\033[0m")

        distance_threshold = 1.1
        qa_pairs_standard_answer_parts = []
        for idx, (question, _) in enumerate(qa_pairs, 1):
            try:
                retrieve_result = retrieve(
                    question,
                    top_k=3,
                    collection_name=self.current_question_collection,
                )
                documents = (retrieve_result.get("documents") or [[]])[0]
                distances = (retrieve_result.get("distances") or [[]])[0]

                matched_documents = []
                for doc_idx, document in enumerate(documents):
                    distance = distances[doc_idx] if doc_idx < len(distances) else None
                    if not document:
                        continue
                    if distance is None or distance <= distance_threshold:
                        matched_documents.append((document, distance))

                if matched_documents:
                    best_document, best_distance = matched_documents[0]
                    qa_pairs_standard_answer_parts.append(
                        f"第{idx}题：\n"
                        f"问题：{question}\n"
                        f"标准答案：{best_document}\n"
                        f"匹配距离：{best_distance if best_distance is not None else '未知'}\n"
                    )
                else:
                    qa_pairs_standard_answer_parts.append(
                        f"第{idx}题：\n"
                        f"问题：{question}\n"
                        f"标准答案：未匹配到阈值内结果（阈值={distance_threshold}）\n"
                        f"题库集合：{self.current_question_collection}\n"
                    )
            except Exception as e:
                qa_pairs_standard_answer_parts.append(
                    f"第{idx}题：\n"
                    f"问题：{question}\n"
                    f"标准答案检索失败：{e}\n"
                    f"题库集合：{self.current_question_collection}\n"
                )

        qa_pairs_standard_answer = "\n".join(qa_pairs_standard_answer_parts)
        print(f"\033[35m{qa_pairs_standard_answer}\033[0m")
        
        prompt = """你是一位资深面试官，请评估候选人的问答质量。
            接下来你将会收到：候选人简历、问答记录、问题及标准答案。
            注意，问答记录是面试者的回答，问题及标准答案后面的内容是你要参考的答案。请参考标准答案，按以下评分标准给面试者答案打分，最后返回一个分数和简要的评分理由。
            绝对不能将标准答案当做面试者的答案而给了高分，回答记录的才是面试者的回答
            评分范围：0-100分。评分标准：

            核心聚焦： 技术深度、广度、工程落地能力及代码质量。
            1.考核内容：
                1.对核心技术栈（语言、框架、工具）的熟练掌握程度。
                2.底层原理的理解深度（如内存模型、并发机制）。
                3.代码编写质量（规范性、性能、安全性）及工程化思维。
            2.评分依据：
                1.技术细节回答是否准确？
                2.能否结合实际业务场景灵活运用技术？
                3.手写代码或口述方案时，逻辑是否严谨，是否考虑了边界条件或约束条件等？
            3.参考分值详情：
                1.90-100 (专家级)：不仅深谙底层实现机制（如阅读过核心源码或参与开源贡献），更能精准剖析技术的适用边界与性能瓶颈；在复杂业务场景下，能权衡利弊给出兼顾高性能、高并发与高可用的最优系统设计方案；代码具备极高的工程素养，安全性与可扩展性兼备。
                2.75-89 (熟练级)：对核心技术栈非常熟悉，能独立完成大部分开发任务；对常见问题有成熟的解决方案；代码规范良好，逻辑无明显漏洞。
                3.60-74 (入门级)：掌握基本概念和用法，但在遇到稍微复杂或非标准的问题时需要查阅资料或求助；代码能跑通，但可能存在冗余或性能隐患。
                4.<60 (不合格)：基础薄弱，核心概念混淆（如搞不清进程和线程的区别）；无法独立完成简单的代码任务；完全没有技术热情。

            请严格返回如下JSON格式（不要包含其他内容）：
            {"score": 分数, "reason": "简要评分理由"}"""
        
        eval_content = f"候选人简历：\n{resume}\n\n问答记录：\n{qa_text}\n\n问题及标准答案：\n{qa_pairs_standard_answer}"
        
        ai_result = self._ai_evaluate(prompt, eval_content)
        if ai_result and "score" in ai_result:
            score = max(0, min(100, float(ai_result["score"])))
            print(f"\033[32m[问答质量] AI评分: {score}/100 - {ai_result.get('reason', '')}\033[0m")
            return {"score": score, "reason": ai_result.get("reason", "")}
        
        s = self._evaluate_qa_quality_formula(qa_pairs, resume)
        return {"score": min(100, s * 100 / 30), "reason": "公式回退"}
    
    def _evaluate_communication(self, audio_summaries: list, video_summaries: list) -> dict:
        """评估沟通表现 (0-100分) - AI评分，失败回退公式，返回 {score, reason}"""
        if not audio_summaries and not video_summaries:
            return {"score": 0.0, "reason": "无音频视频数据"}
        
        prompt = """你是一位资深面试官，请评估候选人的沟通表现。
        评分范围：0-100分。评分标准：
        沟通与影响力 (含非语言表现)
        核心聚焦：表达清晰准确、互动精确有效、非语言表现自然自信
        1.考核内容：
            1.信息传递的准确性、倾听的耐心。
            2.非语言信号（眼神、声音、肢体）的感染力。
            3.对他人的影响力及确认需求的意识。
        2.评分依据：
            1.语言层面：是否答非所问？逻辑是否清晰？是否会确认需求？
            2.非语言层面：声音是否洪亮自信？眼神是否专注？肢体语言是否大方？
        3.参考分值详情：
            1.90-100 (极具感染力)：精准捕捉意图（包括潜台词），表达简练有力且逻辑闭环；声音抑扬顿挫，眼神专注自信，肢体语言大方得体；能通过沟通建立信任并影响他人。
            2.75-89 (顺畅得体)：语言清楚明白，能进行有效的双向对话；偶尔啰嗦但不影响理解；坐姿端正，无明显不良习惯，声音清晰。
            3.60-74 (低效拘谨)：经常答非所问，需反复追问；眼神游离闪躲，声音细小或含糊，伴有抓耳挠腮等紧张表现；容易打断别人。
            4.<60 (障碍/消极)：词不达意，无法沟通；全程低头或看别处，精神萎靡，甚至出现情绪化争辩。

        请严格返回如下JSON格式（不要包含其他内容）：
        {"score": 分数, "reason": "简要评分理由"}"""
        
        eval_content = f"音频分析摘要：\n{' | '.join(audio_summaries) if audio_summaries else '无数据'}\n\n视频分析摘要：\n{' | '.join(video_summaries) if video_summaries else '无数据'}"
        
        ai_result = self._ai_evaluate(prompt, eval_content)
        if ai_result and "score" in ai_result:
            score = max(0, min(100, float(ai_result["score"])))
            print(f"\033[32m[沟通表现] AI评分: {score}/100 - {ai_result.get('reason', '')}\033[0m")
            return {"score": score, "reason": ai_result.get("reason", "")}
        
        s = self._evaluate_communication_formula(audio_summaries, video_summaries)
        return {"score": min(100, s * 100 / 25), "reason": "公式回退"}
    
    def _evaluate_content_depth(self, qa_pairs: list) -> dict:
        """评估内容深度 (0-100分) - AI评分，失败回退公式，返回 {score, reason}"""
        if not qa_pairs:
            return {"score": 0.0, "reason": "无问答数据"}
        
        total_answers = "\n".join([f"问：{q}\n答：{a}" for q, a in qa_pairs])
        
        prompt = """你是一位资深技术面试官，请评估候选人回答的内容深度。
                评分范围：0-100分。评分维度：
                - 技术深度：是否涉及架构、性能优化、并发、分布式等高级话题
                - 问题解决思路：是否展现分析、思考、方案设计能力
                - 实际经验：是否有具体的项目经验、实践案例

                请严格返回如下JSON格式（不要包含其他内容）：
                {"score": 分数, "reason": "简要评分理由"}"""
        
        eval_content = f"问答记录：\n{total_answers}"
        
        ai_result = self._ai_evaluate(prompt, eval_content)
        if ai_result and "score" in ai_result:
            score = max(0, min(100, float(ai_result["score"])))
            print(f"\033[32m[内容深度] AI评分: {score}/100 - {ai_result.get('reason', '')}\033[0m")
            return {"score": score, "reason": ai_result.get("reason", "")}
        
        s = self._evaluate_content_depth_formula(qa_pairs, eval_content)
        return {"score": min(100, s * 100 / 20), "reason": "公式回退"}
    
    def _evaluate_overall_performance(self, input_data: dict) -> dict:
        """评估整体表现 (0-100分) - AI评分，失败回退公式，返回 {score, reason}"""
        qa_pairs = input_data.get("qa_pairs", [])
        audio_summaries = input_data.get("audio_summaries", [])
        video_summaries = input_data.get("video_summaries", [])
        
        prompt = """你是一位资深面试官，请评估候选人的整体表现。
            评分范围：0-100分。评分维度：
            - 面试完整性：问答轮次是否充分
            - 数据质量：音频、视频数据是否齐全
            - 回答总量：回答内容是否充实

            请严格返回如下JSON格式（不要包含其他内容）：
            {"score": 分数, "reason": "简要评分理由"}"""
        
        qa_text = "\n".join([f"问：{q}\n答：{a}" for q, a in qa_pairs]) if qa_pairs else "无问答数据"
        eval_content = (
            f"问答记录（共{len(qa_pairs)}轮）：\n{qa_text}\n\n"
            f"音频分析（共{len(audio_summaries)}段）：{' | '.join(audio_summaries) if audio_summaries else '无'}\n"
            f"视频分析（共{len(video_summaries)}段）：{' | '.join(video_summaries) if video_summaries else '无'}\n\n"
        )
        
        ai_result = self._ai_evaluate(prompt, eval_content)
        if ai_result and "score" in ai_result:
            score = max(0, min(100, float(ai_result["score"])))
            print(f"\033[32m[整体表现] AI评分: {score}/100 - {ai_result.get('reason', '')}\033[0m")
            return {"score": score, "reason": ai_result.get("reason", "")}
        
        s = self._evaluate_overall_performance_formula(input_data, eval_content)
        return {"score": min(100, s * 100 / 15), "reason": "公式回退"}

    # ========== 公式回退方法 ==========

    def _evaluate_qa_quality_formula(self, qa_pairs: list, resume: str) -> float:
        """评估问答质量 (0-30分) - 公式回退"""
        if not qa_pairs:
            return 0
        score = 0
        for question, answer in qa_pairs:
            # 回答长度评分
            answer_length = len(answer.strip())
            if answer_length > 50:
                score += 3
            elif answer_length > 20:
                score += 2
            else:
                score += 1
            
            # 关键词匹配评分
            tech_keywords = ["python", "java", "javascript", "算法", "数据库", "框架", "项目", "开发", "技术"]
            keyword_count = sum(1 for keyword in tech_keywords if keyword.lower() in answer.lower())
            score += min(3, keyword_count * 0.5)
            
            # 逻辑性评分（简单判断）
            logical_indicators = ["因为", "所以", "首先", "然后", "最后", "例如", "比如"]
            logic_score = sum(1 for indicator in logical_indicators if indicator in answer)
            score += min(2, logic_score * 0.5)
        
        return min(30, score)
    
    def _evaluate_communication_formula(self, audio_summaries: list, video_summaries: list) -> float:
        """评估沟通表现 (0-25分) - 公式回退"""
        score = 0
        
        # 音频分析评分
        for audio in audio_summaries:
            if "清晰" in audio or "流畅" in audio:
                score += 3
            if "自信" in audio or "稳定" in audio:
                score += 2
            if "紧张" in audio or "不清楚" in audio:
                score -= 2
        for video in video_summaries:
            if "自然" in video or "得当" in video:
                score += 3
            if "专注" in video or "集中" in video:
                score += 2
            if "紧张" in video or "不适" in video:
                score -= 2
        return max(0, min(25, score))
    
    def _evaluate_content_depth_formula(self, qa_pairs: list, content: str) -> float:
        """评估内容深度 (0-20分) - 公式回退"""
        if not qa_pairs:
            return 0
        score = 0
        total_content = " ".join([answer for _, answer in qa_pairs])
        advanced_keywords = ["架构", "优化", "性能", "并发", "分布式", "微服务", "设计模式", "算法复杂度"]
        depth_score = sum(2 for keyword in advanced_keywords if keyword in total_content)
        score += min(10, depth_score)
        problem_solving_keywords = ["解决", "处理", "优化", "改进", "分析", "思考", "方案", "策略"]
        solving_score = sum(1 for keyword in problem_solving_keywords if keyword in total_content)
        score += min(5, solving_score)
        experience_keywords = ["项目", "经验", "实践", "实现", "负责", "开发", "维护", "团队"]
        exp_score = sum(1 for keyword in experience_keywords if keyword in total_content)
        score += min(5, exp_score)
        return min(20, score)
    
    def _evaluate_overall_performance_formula(self, input_data: dict, content: str) -> float:
        """评估整体表现 (0-15分) - 公式回退"""
        score = 0
        qa_count = len(input_data.get("qa_pairs", []))
        if qa_count >= 3:
            score += 5
        elif qa_count >= 2:
            score += 3
        else:
            score += 1
        
        # 数据质量评分
        audio_count = len(input_data.get("audio_summaries", []))
        video_count = len(input_data.get("video_summaries", []))
        
        if audio_count > 0 and video_count > 0:
            score += 5
        elif audio_count > 0 or video_count > 0:
            score += 3
        
        # 内容长度评分
        total_answer_length = sum(len(answer) for _, answer in input_data.get("qa_pairs", []))
        if total_answer_length > 200:
            score += 5
        elif total_answer_length > 100:
            score += 3
        else:
            score += 1
        
        return min(15, score)
    
    def _extract_insights_from_content(self, input_data: dict, content: str) -> dict:
        """从内容中提取洞察 - AI提取，失败回退规则"""
        qa_pairs = input_data.get("qa_pairs", [])
        audio_summaries = input_data.get("audio_summaries", [])
        video_summaries = input_data.get("video_summaries", [])
        resume = input_data.get("resume", "")
        
        qa_text = "\n".join([f"问：{q}\n答：{a}" for q, a in qa_pairs]) if qa_pairs else "无问答数据"
        
        prompt = """你是一位资深面试官，请根据面试数据提取候选人的洞察分析。
        请从以下四个方面进行分析：
        1. strengths - 候选人的优势（列出2-5条）
        2. weaknesses - 候选人需要改进的方面（列出2-3条）
        3. recommendations - 给面试者的建议（列出2-3条）
        需要给出具体的建议，不要只是笼统的建议。要尽量指出具体薄弱知识点，而不是宽泛方向。
        每一条建议最终会由系统补充 3 个链接：2 个官方/权威文档链接，1 个 B站视频链接。
        你只需要给出清晰、具体、可检索的建议文本，不要自己编造任何链接。
        4. key_insights - 关键洞察（列出2-4条，总结候选人最突出的特点）

        请严格返回如下JSON格式（不要包含其他内容）：
        {"strengths": ["优势1", "优势2"], "weaknesses": ["不足1"], "recommendations": ["建议补强 Vue 3 中 watch 与 watchEffect 的使用场景"], "key_insights": ["洞察1", "洞察2"]}"""
        
        eval_content = (
            f"候选人简历：\n{resume if resume else '无'}\n\n"
            f"问答记录：\n{qa_text}\n\n"
            f"音频分析：\n{' | '.join(audio_summaries) if audio_summaries else '无'}\n"
            f"视频分析：\n{' | '.join(video_summaries) if video_summaries else '无'}\n\n"
        )
        
        ai_result = self._ai_evaluate(prompt, eval_content)
        
        required_keys = ["strengths", "weaknesses", "recommendations", "key_insights"]
        if ai_result and all(k in ai_result for k in required_keys):
            print("\033[32m[洞察] 使用AI洞察提取结果\033[0m")
            return {
                "strengths": ai_result["strengths"] or ["参与面试"],
                "weaknesses": ai_result["weaknesses"] or ["需要更多评估"],
                "recommendations": self._ensure_recommendation_links(ai_result["recommendations"] or ["建议进一步评估"]),
                "key_insights": ai_result["key_insights"] or ["完成了基础面试流程"]
            }
        
        print("\033[33m[洞察] AI提取失败，回退到规则提取\033[0m")
        return self._extract_insights_formula(input_data)

    def _extract_insights_formula(self, input_data: dict) -> dict:
        """规则提取洞察（AI不可用时的回退方案）"""
        qa_pairs = input_data.get("qa_pairs", [])
        total_content = " ".join([answer for _, answer in qa_pairs])
        
        # 动态生成优势
        strengths = []
        if "python" in total_content.lower() or "java" in total_content.lower():
            strengths.append("具备编程语言基础")
        if "项目" in total_content or "开发" in total_content:
            strengths.append("有实际项目经验")
        if len(total_content) > 200:
            strengths.append("表达详细充分")
        if "团队" in total_content or "合作" in total_content:
            strengths.append("具备团队协作意识")
        
        # 动态生成劣势
        weaknesses = []
        if len(total_content) < 100:
            weaknesses.append("回答过于简短")
        if not any(keyword in total_content for keyword in ["项目", "经验", "实践"]):
            weaknesses.append("缺少具体实践经验描述")
        if len(qa_pairs) < 2:
            weaknesses.append("面试轮次较少，信息不够充分")
        
        # 动态生成建议
        recommendations = []
        avg_score = (
            self._evaluate_qa_quality_formula(qa_pairs, input_data.get("resume", "")) +
            self._evaluate_communication_formula(input_data.get("audio_summaries", []), input_data.get("video_summaries", []))
        ) / 2
        
        if avg_score > 20:
            recommendations.append("综合表现良好，建议进入下一轮")
        elif avg_score > 15:
            recommendations.append("基础能力达标，可考虑培训后录用")
        else:
            recommendations.append("需要进一步提升技能后再申请")
        
        # 生成关键洞察
        key_insights = []
        if "算法" in total_content or "数据结构" in total_content:
            key_insights.append("候选人具备算法基础")
        if "优化" in total_content or "性能" in total_content:
            key_insights.append("关注系统性能和优化")
        if len(qa_pairs) >= 3:
            key_insights.append("面试参与度高")
        
        return {
            "strengths": strengths if strengths else ["参与面试"],
            "weaknesses": weaknesses if weaknesses else ["需要更多评估"],
            "recommendations": self._ensure_recommendation_links(recommendations),
            "key_insights": key_insights if key_insights else ["完成了基础面试流程"]
        }

# 全局分析agent实例（延迟初始化）
_analysis_agent_instance = None

def get_analysis_agent():
    """获取分析agent实例（延迟初始化）"""
    global _analysis_agent_instance
    if _analysis_agent_instance is None:
        _analysis_agent_instance = InterviewAnalysisAgent()
    return _analysis_agent_instance

# 为了向后兼容，保留analysis_agent变量
def analysis_agent():
    return get_analysis_agent()