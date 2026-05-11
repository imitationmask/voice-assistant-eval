# ASR-Eval MCP Server

"模型对模型"的自动化语音识别评测流水线。

- **考生**：阿里云百炼 Fun-ASR（云端 API）
- **考官**：阿里云百炼 Qwen3-ASR（云端 API）
- **桥梁**：Python MCP Server（stdio 协议）

两个模型均通过阿里云百炼平台调用，无需本地部署 GPU 或下载模型。

## 快速开始

### 1. 安装依赖

```bash
pip install -e ".[dev]"
# 或使用 uv
uv pip install -e ".[dev]"
```

### 2. 配置环境变量

在 `.env` 文件中配置（或直接设置环境变量）：

```bash
DASHSCOPE_API_KEY=sk-your-api-key    # 阿里云百炼 API Key（必需）
FUNASR_MODEL=fun-asr                  # Fun-ASR 模型名称（可选）
LLM_MODEL=qwen-plus                   # 语义评分用的 LLM 模型（可选）
```

> 获取 API Key：登录[阿里云百炼控制台](https://bailian.console.aliyun.com/) → API-KEY管理 → 创建密钥

### 3. 启动 MCP Server

```bash
fastmcp run src/asr_eval_mcp/server.py
# 或使用 uv
uv run src/asr_eval_mcp/server.py
```

### 4. Claude Code 集成

在 Claude Code 的 settings 中添加：

```json
{
  "mcpServers": {
    "asr-eval": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/asr-eval-mcp-server", "src/asr_eval_mcp/server.py"],
      "env": {
        "DASHSCOPE_API_KEY": "sk-xxx"
      }
    }
  }
}
```

## MCP Tool

### `evaluate_asr`

评测 FunASR 的语音识别效果。

| 参数 | 类型 | 必填 | 默认值 | 描述 |
|------|------|------|--------|------|
| `audio_path` | string | 是 | - | 音频文件绝对路径 (.wav/.mp3) |
| `reference_text` | string | 否 | null | 已有标准文本，提供则跳过 Qwen3-ASR |
| `language` | string | 否 | "zh" | 语言代码：zh / en |
| `use_semantic_scoring` | bool | 否 | true | 是否调用 Qwen LLM 做语义评分 |

### 返回结果

```json
{
  "audio_file": "/path/to/audio.wav",
  "qwen_result": "标准识别文本",
  "funasr_result": "待测识别文本",
  "cer": 0.08,
  "wer": 0.12,
  "semantic_score": 0.92,
  "verdict": "良好",
  "details": {
    "insertions": 2,
    "deletions": 1,
    "substitutions": 3
  }
}
```

## 运行测试

```bash
uv run pytest tests/ -v
```

## 架构

```
音频文件 ──┬──> 阿里云 Fun-ASR (考生) ────> 识别文本A ──┐
           │                                              ├──> CER/WER + 语义评分 ──> 评测报告
           └──> 阿里云 Qwen3-ASR (考官) ─> 识别文本B ──┘
```

两个模型均通过阿里云百炼 DashScope API 调用，无需本地部署。
