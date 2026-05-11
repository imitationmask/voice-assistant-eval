# ASR 评测使用指南

## 概述

本工具通过阿里云百炼平台并发调用 Fun-ASR（考生）和 Paraformer-mtl-v1（考官），对同一段音频进行语音识别对比评测，自动计算 CER、WER 等指标。

## 前置条件

1. 已安装 Python 3.10+
2. 已安装依赖：`uv pip install -e .`
3. `.env` 中配置了 `DASHSCOPE_API_KEY`

## 使用方法

### 方式一：通过 Claude Code 调用

在项目目录下启动 Claude Code，直接说"评测这个音频"即可：

```
评测 /Users/qinghuatong/Documents/test.wav
```

### 方式二：通过 Python 脚本调用

```python
import asyncio
from asr_eval_mcp.server import evaluate_asr

result = asyncio.run(evaluate_asr(
    audio_path="/path/to/audio.wav",      # 音频文件路径
    language="zh",                         # zh / en
    use_semantic_scoring=False,            # 是否开启语义评分（可选）
    reference_text=None,                   # 可选：提供标准文本跳过考官模型
))
print(result.model_dump_json(indent=2, ensure_ascii=False))
```

### 方式三：通过 MCP Inspector 调试

```bash
fastmcp dev src/asr_eval_mcp/server.py
```

## 返回结果

| 字段 | 说明 |
|------|------|
| `qwen_result` | 考官模型识别结果（标准答案） |
| `funasr_result` | 待测模型识别结果 |
| `cer` | 字符错误率（中文用） |
| `wer` | 词错误率（英文用） |
| `semantic_score` | 语义相似度（0~1，可选） |
| `verdict` | 评级：优秀/良好/一般/较差 |
| `details` | insertions/deletions/substitutions 统计 |

## 模型配置

| 角色 | 模型 | 说明 |
|------|------|------|
| 考官 | `paraformer-mtl-v1` | 多语言高精度模型 |
| 考生 | `fun-asr` | 待测模型 |
| 语义评分 | `qwen-plus` | 语义理解打分 |

环境变量可覆盖：
- `QWEN_ASR_MODEL` — 考官模型
- `FUNASR_MODEL` — 考生模型
- `LLM_MODEL` — 语义评分模型

## 注意事项

- 仅支持公网可达的 API Key，不支持本地部署模型
- 音频格式支持 `.wav`、`.mp3` 等常见格式
- 异步任务轮询超时时间为 60 秒
