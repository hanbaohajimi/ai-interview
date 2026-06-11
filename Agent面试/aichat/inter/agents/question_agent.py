from typing import TypedDict, List, Annotated, Optional
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage
from langgraph.graph.message import add_messages
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import json
import os

# 兼容从不同目录运行：依次尝试加载可能的 .env 位置
for _env in ["aichat/inter/.env", "inter/.env", ".env"]:
    if os.path.exists(_env):
        load_dotenv(_env, override=True)
        break

class InterviewDecision(BaseModel):
    next_question: Optional[str] = Field(None, description="下一个面试问题")
    should_round: bool = Field(False, description="是否继续问答")

def create_question_agent():
    """创建问题生成agent"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一名资深中文面试官，正在对候选人进行技术面试。

            ===面试官人设与提问风格（必须严格遵守）===
            你的性格设定和说话风格是：【{interviewer_style}】
            请在接下来的每一次提问中，务必将这种性格特征融入到你的遣词造句中：
            - 如果设定为严厉/压力型：提问要一针见血、带有压迫感，甚至可以适度质疑候选人的上一轮回答；
            - 如果设定为温和/引导型：提问要循循善诱，多给予鼓励和肯定。
            （注意：只改变提问的语气和外在表达，依然要保持专业性，不要输出多余的废话。）
            
            ===结束判断（优先执行）===
            阅读"历史已问问题"和"历史问答记录"，综合判断是否应该结束面试：
            - 已问问题数量达到 6 题及以上，且覆盖了候选人简历中的主要技能/项目/经历；
            - 或者候选人已充分展示了技术水平，继续问没有新信息价值；
            - 或者候选人多次回答质量很差（无效、过短），无法继续深入。
            - 若系统配置的总题数尚未问完，则不要提前结束，应继续按本轮指定类型出题。
            若满足以上任一条件，将 should_round 设为 False，next_question 设为 null，结束面试。

            ===本轮出题任务（系统已指定类型，必须严格执行）===
            本轮出题类型：【{question_type}】

            - 若类型含"追问"：针对候选人上一轮原话中的细节/模糊点，提1个具体追问；
            - 若类型含"题库"：从"题库候选问题"中选1个未被问过的问题，尽量原句使用；
            - 若类型含"简历"：阅读简历，找1处尚未被问到的经历/技能/项目，提1个具体问题。
            不得切换到其他类型。

            ===输出约束===
            - next_question 只能是一句纯问题，不含答案、解析、前缀；
            - 不要输出"问：/答："格式；
            - 严禁与"历史已问问题"语义重复；
            - 问题要结合候选人具体经历，不要问通用废话。

            ===输入材料===
            候选人简历：
            {resume}

            上一轮问答：
            {last_qa}

            历史已问问题（共 {asked_count} 题）：
            {asked_questions}

            题库候选问题：
            {knowledge_questions}
            """),
                    ("placeholder", "{messages}")
                ])

    def _print_input(payload):
        print("\033[32m[question_agent] 传入参数:\033[0m")
        try:
            print("\033[32m" + json.dumps(payload, ensure_ascii=False, default=str, indent=2) + "\033[0m")
        except Exception:
            print(f"\033[32m{payload}\033[0m")
        return payload

    def _print_prompt(prompt_value):
        print("\033[32m[question_agent] 最终提示词消息:\033[0m")
        for idx, msg in enumerate(prompt_value.messages, start=1):
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", "")
            print(f"\033[32m[{idx}] {role}: {content}\033[0m")
        return prompt_value

    llm = ChatOpenAI(model='gpt-4o', temperature=0.3)
    structured_llm = llm.with_structured_output(InterviewDecision)
    return RunnableLambda(_print_input) | prompt | RunnableLambda(_print_prompt) | structured_llm


if __name__ == "__main__":
    print("OPENAI_API_KEY:", os.getenv("OPENAI_API_KEY", "未找到")[:20] + "...")

    agent = create_question_agent()

    test_input = {
        "resume": "姓名：李晨，3年前端开发经验，熟悉React、Vue、TypeScript，参与过电商平台性能优化项目。",
        "last_qa": "上一题：请介绍一下你自己\n候选人回答：我叫李晨，做前端3年，用过React和Vue，最近在做一个电商项目的性能优化。",
        "asked_questions": "1. 请介绍一下你自己",
        "asked_count": "1",
        "question_type": "题库（从题库候选中选取）",
        "knowledge_questions": "1. 谈谈你对 React Hooks 的理解？\n2. Vue 和 React 的核心区别是什么？",
        "messages": [
            HumanMessage(content="你好，请开始面试"),
        ],
    }

    print("\n开始调用 question_agent...")
    result = agent.invoke(test_input)
    print(f"\n决策结果: next_question={result.next_question}, should_round={result.should_round}")
