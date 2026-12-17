---
title: "TokenSpeed · Qwen3.5 推理时序图"
description: 一条请求从 EngineClient 进入 TokenSpeed，经调度、数据面、Qwen3.5 混合层、注意力和采样，再流回调用方的 34 步交互时序图，每步带源码、示例参数和执行过程。
pubDatetime: 2026-12-17T04:59:00Z
tags:
  - inference
  - tokenspeed
draft: false
href: /tokenspeed
---

一条 `/v1/chat/completions` 流式请求在 TokenSpeed 里走过的 34 步：接入与 ZMQ 传输、控制面与 C++ 调度、数据面与执行引擎、Qwen3.5 模型与混合层、注意力后端与混合缓存、Logits 与采样输出。点击图中的编号或步骤名，可以看到这一步的完整源码、示例参数和执行过程。

**[全屏打开 →](/tokenspeed)**

<iframe src="/tokenspeed" title="TokenSpeed · Qwen3.5 推理时序图" loading="lazy" style="width:100%;height:85vh;border:1px solid var(--color-border);border-radius:8px"></iframe>
