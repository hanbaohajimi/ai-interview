# graph/evaluation.py
import os
import json
from typing import List, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


def evaluate_interview(
    resume_text: str,
    job_requirements: str,
    qa_pairs: List[Dict[str, str]],
    audio_summaries: List[str],
    video_summaries: List[str],
    model_name: str = "qwen-plus"
) -> Dict[str, Any]:
    """
    基于面试全程信息，生成企业报告和面试者报告，并包含雷达图数据。
    """

    qa_text = "\n".join(
        [f"Q{i+1}: {qa['question']}\nA{i+1}: {qa['answer']}" for i, qa in enumerate(qa_pairs)]
    ) if qa_pairs else "暂无问答记录"

    audio_text = "\n".join(audio_summaries) if audio_summaries else "无音频分析结果"
    video_text = "\n".join(video_summaries) if video_summaries else "无视频分析结果"

    prompt = f"""
你是一名资深中文面试评估官，需要基于面试信息分别为**企业**和**面试者**生成两份报告。
报告必须严格以 JSON 格式返回，不得有额外文字。

JSON 数据结构：
{{
    "company_report": {{
        "overall_evaluation": "string - 对企业的综合建议和结论",
        "scores": {{
            "communication": 0-10,
            "technical_knowledge": 0-10,
            "problem_solving": 0-10,
            "cultural_fit": 0-10,
            "leadership": 0-10
        }},
        "strengths": ["候选人优势列表"],
        "weaknesses": ["候选人不足列表"],
        "radar_chart": {{
            "labels": ["沟通能力","技术知识","问题解决","文化契合","领导力"],
            "scores": [int, int, int, int, int]
        }}
    }},
    "candidate_report": {{
        "summary": "string - 面试表现总结",
        "suggestions": ["针对面试者的改进建议"],
        "radar_chart": {{
            "labels": ["沟通能力","技术知识","问题解决","文化契合","领导力"],
            "scores": [int, int, int, int, int]
        }}
    }}
}}

【简历】:
{resume_text}

【岗位需求】:
{job_requirements}

【面试问答记录】:
{qa_text}

【音频分析结果】:
{audio_text}

【视频分析结果】:
{video_text}

要求：
1. 企业报告更偏向招聘决策，直接指出优缺点和岗位匹配度。
2. 面试者报告更偏向成长建议，语气积极、建设性。
3. 两份报告的雷达图 labels 顺序一致，scores 对应维度的分值一致。
4. 确保返回的 JSON 可直接被解析。
    """

    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": "你是专业的中文面试评估官，输出 JSON 格式的双份报告"},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    content = response.choices[0].message.content.strip()

    try:
        return json.loads(content)
    except Exception:
        raise ValueError(f"模型返回的内容不是有效的 JSON:\n{content}")
