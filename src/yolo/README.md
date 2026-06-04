# AI 监考核心（`src/yolo`）

从 `screenmirroring` 的 `src/yolo` 迁移并拆分，供本仓库 `src/views/proctor` 使用。

| 目录/文件 | 职责 |
|-----------|------|
| `types.ts` / `meta.ts` | 类型与八种告警元数据 |
| `model.ts` | WebGPU、YOLO GraphModel、face-api 权重 |
| `engine/` | `YksAiProctorEngine`、Worker RPC、主线程推理 |

模型与 Worker 脚本位于 `public/models`、`public/worker.js`。
