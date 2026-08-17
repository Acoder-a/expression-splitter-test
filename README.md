# 表情合集切分工具 · Expression Splitter

> 把「表情合集大图」自动/半自动拆成**完整表情单图**（眉 + 眼 + 鼻 + 嘴 + 腮红 + 装饰整体，而非拆散的部件）。
> 基于 [poohcom1/spritesheet-parser](https://github.com/poohcom1/spritesheet-parser) 的 blob / distance 合并思想，并针对「简笔画表情合集大图」做了**完整表情空间分组**改造（面板定位 + 网格投影分割 + 膨胀聚类回退 + 过切合并）。

本项目提供三条切分路径，覆盖不同场景：

1. **全自动批处理**（`tools/batch_split.py`）—— 递归扫描整盘表情合集，一键输出白底版 / 透明背景版 / 预览图 / 元数据。
2. **人工精修 Web 应用**（`manual_splitter/`）—— 浏览器里用「网格线」或「自由框选」精确切图，并叠加**中文 CLIP 零样本情绪分类**（人工确认后导出）。
3. **核心算法库**（`tools/expression_splitter.py`）—— 纯 OpenCV/NumPy，可被任意脚本 import 复用。

---

## 一、核心特性

- **完整表情优先**：直接产出「一张脸 = 一个表情」，而不是把眼睛、嘴巴拆成独立碎片（原版 spritesheet-parser 的 `detectBlobs` 在表情合集上会严重过度分割）。
- **多策略自适应分割**：
  - 主方法 `segment_rows_then_cols`（先切行、行内切列，适合紧贴表情合集）；
  - `segment_dense_grid` / `segment_loose_grid`（密集白底 / 五官散件回退分支）；
  - 退化时回退到 `group_by_dilation` + 启发式评分选最优。
- **过切合并 + 过宽切分**：被 gutter 误切成「半张脸」的格子自动并入最近邻；被误合并的两个相邻表情按内部空隙纵向/横向再切。
- **透明背景（保守）**：仅把与面板色接近的像素置透明，保留白色眼球、牙齿等，避免误删。
- **容错批处理**：单图失败写入 `reports/failed_images.txt`，不影响整体。
- **零样本情绪分类**：基于 [OFA-Sys/chinese-clip-vit-base-patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)（Chinese-CLIP），无需训练即可把表情归入 6 大类、80 个细粒度标签，并交由人工复核确认。

---

## 二、目录结构

```
expression-splitter-test/
├─ tools/                      核心算法 + 批处理 + 诊断脚本
│  ├─ expression_splitter.py   完整表情分组核心模块（纯 OpenCV/NumPy）
│  ├─ batch_split.py           批处理 CLI（白底/透明/预览/metadata）
│  ├─ scan_dataset.py          真实数据集扫描与统计（生成 reports/dataset_summary.md）
│  ├─ resplit_failed_cases.py  对人工复核过的失败案例按版面布局重新切分
│  └─ （ascii_preview / diag_* / *_preview / verify_* / test_grid …）诊断与预览工具
├─ manual_splitter/            人工精修 Web 应用（Flask）
│  ├─ app.py                   REST API：网格/自由框切图 + 导出 zip + 情绪分类
│  ├─ emotion_classifier.py    中文 CLIP 零样本情绪分类器（6 大类 80 标签）
│  └─ static/                  index.html / app.js / styles.css 前端编辑器
├─ tests/
│  └─ test_manual_splitter.py  pytest 单元测试（覆盖网格/自由框/情绪复核校验）
├─ reports/                    dataset_summary.md / failed_images.txt（小，已入库）
├─ upstream/                   【已 gitignore，不入库】原版 spritesheet-parser 克隆 + 局部 JDK17
├─ 简笔画表情收集/             【已 gitignore，不入库】原始表情合集数据（含子目录 1~7）
├─ batch_outputs/ test_outputs/ debug/   【已 gitignore，不入库】生成产物
└─ README.md
```

> 注：`upstream/`（约 484 MB，含 `jdk17.zip` 182 MB）、`简笔画表情收集/`、`batch_outputs/`、`test_outputs/`、`debug/` 均为本地依赖/数据/产物，已通过 `.gitignore` 排除，确保仓库轻量、可复现。运行所需数据与模型请按第七节自行准备。

---

## 三、环境依赖

纯 Python，无 GUI 需求。建议使用虚拟环境（项目开发时使用 Python 3.12）。

```bash
pip install -r requirements.txt
```

`requirements.txt` 关键依赖：

| 包 | 用途 |
|----|------|
| `numpy` | 数组与向量化计算 |
| `opencv-python-headless` | 图像解码/编码、形态学、连通分量 |
| `scikit-learn` | KMeans 颜色量化 |
| `flask` | 人工精修 Web 应用后端 |
| `torch` `transformers` `huggingface_hub` | 中文 CLIP 零样本情绪分类（可选，仅 Web 应用的情绪功能需要） |

> 情绪分类默认在首次调用时从 Hugging Face 下载 `OFA-Sys/chinese-clip-vit-base-patch16` 权重，需联网；不使用 Web 应用的情绪功能时可不安装 `torch` 等重型依赖。

---

## 四、快速开始：全自动批处理

```bash
# 递归扫描某个素材目录（支持 jpg/jpeg/png/webp/bmp/gif）
python tools/batch_split.py "你的素材目录" --output "batch_outputs"

# 只出白底、不生成透明背景
python tools/batch_split.py "你的素材目录" --output "batch_outputs" --no-transparent

# 先试前 20 张
python tools/batch_split.py "你的素材目录" --output "batch_outputs" --limit 20
```

输出结构（按来源分层，不重名、不覆盖原图）：

```
batch_outputs/
└─ <原图名>/
   ├─ 1.png 2.png …       完整表情单图（白底）
   ├─ 0<原扩展名>          原图副本
   ├─ preview.jpg          原图上画了每个表情的框 + 编号
   ├─ preview.txt          ASCII 核验图（无 GUI 调试用）
   └─ metadata.json        坐标 / 尺寸 / 算法参数 / 选用方法
```

---

## 五、人工精修 Web 应用

适合自动分割不理想、或需要指定精确网格/自由框的场景，并可在切图后直接做情绪归类。

```bash
cd manual_splitter
python app.py --host 127.0.0.1 --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

功能：

- **网格模式**：设置行/列数并拖动纵向/横向分隔线，按网格切图。
- **自由框选模式**：手动画任意矩形框选表情区域。
- **情绪分类**：上传后调用本地中文 CLIP 给出 Top-3 情绪候选；人工确认标签后，导出按「情绪大类 / 标签」分目录的图片与标签文件（`.txt` + `分类明细.json`）。
- **导出**：一键打包为 zip，内含每张切图、`preview.jpg`、`metadata.json`，情绪模式额外含 `情绪分类/` 目录。

主要 API：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端编辑器页面 |
| GET | `/api/emotions` | 返回情绪大类与模型 ID |
| POST | `/api/classify` | 对切图做零样本情绪分类 |
| POST | `/api/export` | 切图 + （可选）情绪复核后导出 zip |

---

## 六、核心算法原理（概要）

完整流程见 `tools/expression_splitter.py::split_image`：

1. **面板定位（`detect_panel`）**：KMeans 颜色量化 → 找包含图像中心的连通域作为浅色内容面板，裁掉手机黑边/状态栏/底部 UI。自适应黑/白/灰/彩色底。
2. **前景提取（`extract_fg`）**：提取与面板色差异明显的所有像素（含黑/红/粉/蓝/黄等彩色笔画）。
3. **网格投影分割（主方法）**：对前景做行/列投影，自适应阈值找空白 gutter，切成表情网格；每格紧致裁到前景 + 自适应 padding（8%~12%）。
4. **过切合并（`_merge_oversplit`）**：若某格明显过小（被误切的脸的一半），合并到最近邻（仅当合并后仍合理）。
5. **过宽切分（`split_wide` / `split_tall`）**：若某格明显比正常宽/高（两表情被合并），按内部纵向/横向空隙再切。
6. **膨胀聚类（回退）**：当网格退化（<3 格）时，回退到 spritesheet-parser 的「连通分量 → 自适应形态学膨胀合并 → 多候选参数评分选优 → 过宽框纵向切分」。
7. **透明背景（保守）**：把与面板色接近的像素置透明；白色眼球/牙齿等保留不误删。

> 为何不直接用原版 `detectBlobs`：其 `distanceThreshold` 是合并半径，默认 2 → 每个五官一个 blob（严重过度分割）；调大则把相邻表情也桥接成一个（合并过度）。对「五官天然不连通、且相邻表情间距很小」的表情合集大图，原版无法得到完整表情，故本项目在其思想基础上做了上述改造。

---

## 七、数据集与产物说明

- **原始数据**：`简笔画表情收集/`（子目录 1~7），典型尺寸 `1200×2664`，背景多为深色/彩色。该目录为本地素材，**不入库**，请自行准备。
- **数据集统计**：`tools/scan_dataset.py` 会真实读取每张图，计算尺寸/背景/前景比/组件数，输出 `reports/dataset_summary.md`（示例：扫描到 32 张图，自动预估每张约 1~7 个完整表情）。
- **生成产物**：`batch_outputs/`、`test_outputs/`、`debug/` 均为运行输出，**不入库**。

---

## 八、测试

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_manual_splitter.py` 覆盖 Flask 应用的网格切图、自由框选、情绪复核数据校验等场景。

---

## 九、致谢 / 灵感来源

- **核心分割思想**来自社区项目 [poohcom1/spritesheet-parser](https://github.com/poohcom1/spritesheet-parser)（blob / distance 合并），本项目在其基础上针对「完整表情」做了空间分组改造。
- **零样本情绪分类**使用 [OFA-Sys/chinese-clip-vit-base-patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)（Chinese-CLIP，复旦大学 OFA 团队开源）。
- 算法与工程实现为本项目原创。

---

## 十、许可证

本项目核心代码以 **MIT License** 发布（详见 `LICENSE`）。`upstream/spritesheet-parser` 沿用其自身许可证；中文 CLIP 权重遵循其官方许可协议。请在使用时遵守各上游项目的许可证要求。
