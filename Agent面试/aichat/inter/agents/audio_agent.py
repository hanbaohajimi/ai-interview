import dashscope
from typing import Dict, Any
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os
import re
import json
import base64
from openai import OpenAI

load_dotenv()  # 自动读取 .env 文件
print(os.getenv("DASHSCOPE_API_KEY"))
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


def extract_json(text: str) -> str:
    """
    提取模型输出中可能被 markdown 包裹的 JSON 块。
    如果找不到 ```json 包裹，则 fallback 为从第一个 { 开始。
    """
    pattern = r"```json\s*(\{.*?\})\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1)
    # fallback：尝试从第一个 { 位置截断
    return text[text.find("{"):]

class AudioAnalysisAgent:
    def __init__(self, model: str = "qwen3-omni-flash"):
        self.model = model

    def __call__(self, state: Dict[str, Any]) -> Dict[str, Any]:
        audio_path = state["audio_path"]
        prompt = """
        system hint: start deep thinking, please always use the thinking mode

        你是一个“面试语音表现评估器”。
        你的任务是：先将音频完整转写成文本，再仅基于语音表现进行评分与简短分析。
        不要评价回答内容本身的正确性、知识水平、逻辑质量或技术能力。
        你只关注“怎么说”，不关注“说了什么”。

        请完成两个任务，并严格按以下 JSON 格式输出：

        {
        "transcript": "音频完整转写文本",
        "audio_analysis": {
                "score": ,
                "comment": "一句到三句简短总评",
                "dimensions": {
                "speech_rate": "对语速的简短分析",
                "intonation": "对语调的简短分析",
                "tone": "对语气的简短分析",
                "emotion": "对情绪状态的简短分析",
                "style": "对表达风格的简短分析"
                }
            }
        }

        评分标准：
        1. 90-100（优秀）：语速自然稳定，语调有层次，语气成熟得体，情绪平稳，表达风格自然且适合正式沟通场景。
        2. 75-89（良好）：整体表现顺畅，偶有轻微紧张、语速偏快或语调略平，但不影响交流。
        3. 60-74（一般）：能完成表达，但存在较明显的语速失衡、语调单一、语气拘谨、情绪紧张或风格不够自然的问题。
        4. <60（较差）：语音表现明显影响交流，如语速混乱、语调机械、语气不当、情绪失稳、风格明显不适配正式场景。

        评估范围仅限以下方面：
        - 语速
        - 语调
        - 语气
        - 情绪状态
        - 表达风格

        以下是扣分点：
            语速：过快，显得紧张、不稳重，逻辑听不清。过慢，拖沓、犹豫，给人不自信、反应慢的感觉。忽快忽慢，思路混乱，表达不稳。全程平淡无停顿，没重点，面试官抓不住关键信息。
            语调：全程平调，像背书，像读答案，没情绪、没感染力。声音太小 / 太轻，语调过高、尖锐，尾音下沉、叹气感，刻意装腔、拿腔拿调
            语气：太随意、口语化，太生硬、冷冰冰，抱怨、消极，反问、顶撞，讨好、卑微，敷衍、不耐烦
            情绪表达：过度紧张、发抖、声音发颤，太亢奋、激动
            表达风格：太啰嗦，太书面 / 太官方，太随意，太自我，太绝对，太模糊，爱抬杠 / 爱解释

            
        要求：
        1. 必须先转录音频内容，transcript 字段输出完整文本。
        2. 不要分析内容对错，不要评价内容质量。
        3. audio_analysis.score 为 0-100 的整数分。
        4. comment 保持简短。
        5. dimensions 下每个字段都要有内容，简短即可。
        6. 只输出 JSON，不要输出解释，不要输出 markdown。
        """

        # 读取音频文件并编码为 base64，格式与图片 base64 传入方式一致
        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")

        messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:audio/wav;base64,{audio_b64}",
                                "format": "wav",
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ]

        response = client.chat.completions.create(
            model=self.model, # 模型为Qwen3-Omni-Flash时，请在非思考模式下运行
            messages=messages,
            modalities=["text", "audio"],
            audio={"voice": "Cherry", "format": "wav"},
            # # stream 必须设置为 True，否则会报错
            # stream=True,
            # stream_options={"include_usage": True},
        )

        print(response)

        try:
            all_text = response.choices[0].message.content

            print("📋 模型输出：\n", all_text)

            json_text = extract_json(all_text)
            print("📦 解析 JSON：\n", json_text)

            parsed = json.loads(json_text)

            return {
                **state,
                "transcript": parsed.get("transcript", "无回应"),
                "audio_analysis": parsed.get("audio_analysis", "无回应")
            }

        except Exception as e:
            return {
                **state,
                "transcript": "",
                "audio_analysis": "",
                "error": f"模型响应解析失败: {e}",
                "raw_output": response
            }

# 定义状态结构
class AudioState(Dict[str, Any]):
    """状态字典格式，包含输入和中间输出。"""
    audio_path: str
    transcript: str
    audio_analysis: Dict[str, Any]

def build_audio_graph():
    builder = StateGraph(AudioState)

    # 加入节点
    builder.add_node("AudioAnalysis", AudioAnalysisAgent())

    # 图的流程
    builder.add_edge(START, "AudioAnalysis")
    builder.add_edge("AudioAnalysis", END)

    return builder.compile()


if __name__ == "__main__":
    # base64 方式直接传本地路径，不需要 file:// 前缀
    path = r"E:\服务外包\Agent面试 （前端待优化）\Agent面试 （前端待优化）\Agent面试 - 副本\Agent面试\aichat\inter\output\20260309_085748\audio\audio_085758_165.wav"
    graph = build_audio_graph()
    result = graph.invoke({"audio_path": path})
    print(result)