# aiIdentification

独立的 **AI 监考识别** 联调项目，从 [screenmirroring](d:\dev\screenmirroring) 的 `yolov.vue` / `src/yolo` 迁移。

- 使用本地摄像头（`getUserMedia`），不依赖 TRTC
- WebGPU + YOLO + face-api，支持 `public/worker.js` 后台推理
- 引擎拆分为多文件，页面检测循环抽离为 `ProctorLoopController`

## 环境要求

- Node.js >= 16
- Chrome / Edge 113+（WebGPU）
- 开发服务器建议 HTTPS（`yarn serve` 默认 HTTPS）；本地可用 `localhost`

## 快速开始

```bash
cd d:\dev\aiIdentification
yarn install
yarn serve
```

浏览器打开控制台提示的地址（默认端口 **8090**）。

### 模型文件

首次已从 `screenmirroring/public/models` 复制到本仓库 `public/models`。若缺失，请手动复制：

- `public/models/yolo11/`（或其它 YOLO 目录）
- `public/models/face-api/`
- `public/worker.js`、`public/js/`

## 构建

```bash
yarn build
```

产物在 `dist/`，需与 `public/models` 一并部署。

## 文档

- [架构说明](docs/architecture.md)
- 引擎模块说明：[src/yolo/README.md](src/yolo/README.md)

## 主要能力（八种告警）

无人、多人、书籍、手机、低头、转头、越界、换人 — 字段定义见 `src/yolo/meta.ts`。
