# 🤖 TalentScope — AI 智能面试系统

基于大语言模型的多模态 AI 面试官，支持简历解析、智能出题、实时音视频分析、多维度评估打分，提供完整的面试流程自动化解决方案。

---

## 功能特性

### 🎯 核心功能

| 模块 | 说明 |
|------|------|
| **智能出题** | 基于候选人简历 + 岗位要求 + 知识库，自动生成个性化面试问题 |
| **三种出题策略** | 题库抽题 → 简历提问 → 自适应追问，按题型配比自动轮换 |
| **多模态分析** | 实时音频分析（语速/语调/情绪）+ 视频分析（表情/肢体语言） |
| **多维度评分** | AI 评估技术能力、沟通表现、内容深度、整体表现四个维度 |
| **TTS 语音播报** | 接入通义千问 TTS，面试官问题可语音朗读 |
| **面试历史** | 自动保存每次面试记录，支持回看详细分析和能力成长趋势 |

### 🏗️ 架构亮点

- **LangGraph 状态机**：面试流程由 `StateGraph` 编排，节点式管理提问→作答→分析→评估全链路
- **流式媒体分析**：后台线程异步处理音视频文件，不阻塞面试交互
- **向量知识库**：ChromaDB + FAISS 双引擎，支持题库语义检索与标准答案匹配
- **多 Agent 协作**：出题 Agent、音频 Agent、视频 Agent、分析 Agent 各司其职

---

## 技术栈

| 层级 | 技术 |
|------|------|
| **Web 框架** | Django 5.2 + Django Channels (WebSocket) |
| **AI 编排** | LangChain 0.3 + LangGraph 0.6 |
| **大语言模型** | OpenAI GPT-4o（出题 & 分析） |
| **语音合成** | DashScope Qwen-TTS |
| **向量数据库** | ChromaDB 1.5 + FAISS 1.13 |
| **音频处理** | TorchAudio 2.7 + SoundFile |
| **视频处理** | OpenCV 4.12 + MoviePy |
| **前端** | 原生 HTML/CSS/JS + WebRTC（音视频录制） |
| **数据库** | SQLite（开发）/ 可扩展至 PostgreSQL |

---

## 项目结构

```
AI Interview/
├── Agent面试/
│   ├── manage.py                    # Django 入口
│   ├── requirements.txt             # Python 依赖
│   ├── .env                         # 环境变量（API Key）
│   ├── db.sqlite3                   # SQLite 数据库
│   ├── mysite/                      # Django 配置
│   │   ├── settings.py              # 项目设置
│   │   ├── urls.py                  # 路由入口
│   │   ├── asgi.py                  # ASGI 配置（WebSocket）
│   │   └── routing.py               # WebSocket 路由
│   ├── aichat/                      # 主应用
│   │   ├── models.py                # 数据模型（InterviewRecord）
│   │   ├── views.py                 # 视图 & API 接口
│   │   ├── urls.py                  # URL 路由
│   │   ├── interview_graph.py       # 面试状态机核心
│   │   ├── streaming_media_analyzer.py # 流式媒体分析器
│   │   ├── tts_service.py           # TTS 语音合成服务
│   │   ├── inter/                   # AI Agent 模块
│   │   │   ├── agents/
│   │   │   │   ├── question_agent.py   # 出题 Agent
│   │   │   │   ├── analysis_agent.py   # 面试分析 Agent
│   │   │   │   ├── audio_agent.py      # 音频分析 Agent
│   │   │   │   └── video_agent.py      # 视频分析 Agent
│   │   │   ├── graph/
│   │   │   │   ├── graph.py            # LangGraph 主图
│   │   │   │   ├── av_workflow.py      # 音视频录制工作流
│   │   │   │   └── evaluation.py       # 评估模块
│   │   │   ├── tools/
│   │   │   │   ├── analysis.py         # 分析工具
│   │   │   │   ├── audio_analysis.py   # 音频分析工具
│   │   │   │   ├── video_analysis.py   # 视频分析工具
│   │   │   │   ├── vector_db.py        # 向量数据库操作
│   │   │   │   ├── web_search.py       # 网络搜索工具
│   │   │   │   └── model_cache.py      # 模型缓存
│   │   │   └── data/
│   │   │       ├── database/           # ChromaDB 数据 + 题库文档
│   │   │       └── vector_db/          # FAISS 向量索引
│   │   ├── templates/aichat/         # 前端模板
│   │   │   ├── chat.html               # 面试主界面
│   │   │   ├── login.html / register.html  # 登录注册
│   │   │   ├── resume.html / resume_edit.html  # 简历管理
│   │   │   ├── position_select.html    # 岗位选择
│   │   │   ├── question_setting.html   # 题型配比设置
│   │   │   ├── interview_history.html  # 面试历史记录
│   │   │   ├── interview_detail.html   # 面试详情 & 评估报告
│   │   │   ├── ability_growth.html     # 能力成长趋势
│   │   │   └── device_check.html       # 设备检测页
│   │   └── static/                   # 静态资源
│   └── data/                         # 全局向量数据库
└── .gitignore
```

---

## 快速开始

### 环境要求

- Python 3.10+
- pip
- 摄像头 + 麦克风（用于音视频面试）

### 1. 克隆项目

```bash
git clone https://github.com/hanbaohajimi/ai-interview.git
cd ai-interview/Agent面试
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

创建 `.env` 文件：

```env
# OpenAI API（必填，出题 & 分析使用）
OPENAI_API_KEY=sk-your-openai-api-key

# DashScope API（TTS 语音合成）
DASHSCOPE_API_KEY=your-dashscope-api-key
```

### 4. 初始化数据库

```bash
python manage.py migrate
```

### 5. 启动服务

```bash
python manage.py runserver
```

访问 http://127.0.0.1:8000

---

## 使用流程

```
注册/登录 → 设备检测 → 填写简历 → 选择岗位 → 设置题型配比 → 开始面试
```

1. **注册账号** — 首次使用需注册
2. **设备检测** — 确保摄像头和麦克风正常工作
3. **填写简历** — 在「我的简历」页面录入个人经历（越详细出题越精准）
4. **选择岗位** — 选择目标岗位类型
5. **题型设置** — 配置题库题数、简历题数、面试官风格（严厉/温和）
6. **开始面试** — AI 面试官逐轮提问，可选择文字输入或语音回答
7. **查看报告** — 面试结束后自动生成多维度评估报告
8. **能力追踪** — 在「能力成长」页面查看历次面试趋势

---

## API 接口

| 路径 | 方法 | 说明 |
|------|------|------|
| `/start-interview/` | POST | 创建面试会话并获取首题 |
| `/get-interview-question/` | POST | 获取下一道面试题 |
| `/submit-interview-answer/` | POST | 提交答案（文字/音视频） |
| `/upload-media-chunk/` | POST | 上传音视频分片 |
| `/get-analysis-results/` | GET | 获取实时分析结果 |
| `/pause-and-analyze/` | POST | 暂停面试并获取即时分析 |
| `/end-interview/` | POST | 结束面试并生成最终报告 |
| `/analyze-interview/` | POST | 单独触发面试分析 |
| `/generate-tts/` | POST | 生成面试官语音播报 |
| `/interview-history/` | GET | 查看面试历史列表 |

---

## 评分体系

面试分析从四个维度评估候选人，每项 0-100 分：

| 维度 | 评估内容 | 数据来源 |
|------|----------|----------|
| **问答质量** | 技术准确性、知识广度、与标准答案的匹配度 | 问答文本 + 向量库标准答案 |
| **沟通表现** | 语速、语调、情绪、表达清晰度 | 音频分析 |
| **内容深度** | 是否涉及架构/性能/高级话题、问题解决思路 | 问答文本 |
| **整体表现** | 面试完整性、数据充分性、综合印象 | 全局数据 |

### 评分流程

```
各维度调用 AI 打分 → 公式回退（AI 不可用时）→ AI 综合推断最终四项分数
                                                      ↓
                                         生成优势/不足/建议/关键洞察
                                                      ↓
                                         为建议补充官方文档 + B站视频链接
```

---

## 面试状态机

```
START → assistant（出题）→ 条件路由
                ↓
    ┌─ 等待回答 ←── process_results（处理音视频分析结果）←┐
    │                                                      │
    └─ 面试完成 → analyze_performance（生成评估报告）→ END
```

由 `interview_graph.py` 中的 `StateGraph` 驱动，支持：
- 题型自动切换（题库 → 简历 → 追问 → 结束）
- 已问问题去重
- 最大轮次控制
- 面试官人设风格定制

---

## 配置说明

### 修改面试官风格

在题型设置页面或通过代码修改 `interviewer_style` 参数：

```python
# 专业温和型（默认）
interviewer_style = "专业、客观、温和的标准面试官"

# 严厉压力型
interviewer_style = "严厉的技术面试官，提问犀利一针见血，会对候选人的回答进行质疑和深挖"
```

### 自定义题型配比

- `knowledge_question_count`: 题库抽题数量（默认 3）
- `resume_question_count`: 简历相关题数（默认 3）
- 总轮次 = knowledge + resume

### 题库管理

题库以向量化文档形式存储在 `aichat/inter/data/database/`，支持 `.docx` 格式导入。可通过 `webDatabase.py` 管理合集。

---

## 已知限制

- 当前使用 SQLite，生产环境建议迁移至 PostgreSQL
- 视频分析依赖 OpenAI Vision API，需确保网络通畅
- WebSocket 使用内存 Channel Layer，多进程部署需换 Redis
- SECRET_KEY 硬编码在 settings.py 中，部署前请更换并移入环境变量

---

## 许可证

This project is licensed under the MIT License.

---

## 致谢

- [LangChain](https://www.langchain.com/) — LLM 应用框架
- [LangGraph](https://www.langchain.com/langgraph) — Agent 状态编排
- [Django](https://www.djangoproject.com/) — Web 框架
- [OpenAI](https://openai.com/) — 大语言模型
- [DashScope](https://dashscope.aliyun.com/) — 语音合成
- [ChromaDB](https://www.trychroma.com/) — 向量数据库
