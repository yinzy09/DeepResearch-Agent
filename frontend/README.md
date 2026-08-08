# Frontend

- `chat_workspace.html`：当前主产品入口 `/chat`。提供 Thread-first 对话、上下文与记忆管理；用户不需要创建项目或手动提交研究流程。
- `research_workbench.html`：兼容与审计入口 `/research`。保留 ResearchRun、证据和导出检查能力，但不是默认用户流程。
- `fallback_ui.html`：兼容回退界面。

前端源码由 `deepresearch/api.py` 提供。HTML/CSS/JavaScript/TypeScript 源码必须进入产品指纹；截图、浏览器 profile 和生成产物不得放在这里。

修改前端后至少运行 `tests/test_api_v2.py`、`tests/test_conversation_workspace.py` 和完整离线测试。真实浏览器 E2E 尚是待补能力，不能用 HTTP 200 代替交互验收。
