# 图片信息分辨率还原项目文档

## 1. 项目背景

在图片处理、素材审核、存储优化和数据集清洗中，经常会遇到“像素尺寸大于实际信息量”的图片。例如一张原始 `32x32` 图标被直接放大到 `128x128`，文件尺寸和像素数量增加了，但真实图像信息并没有增加。

本项目目标是估计图片的“有效信息分辨率”，判断当前图片是否存在冗余像素，并在置信度足够高时输出更匹配其信息量的还原尺寸。

## 2. 项目目标

### 2.1 核心目标

输入一张图片，输出：

- 当前尺寸：例如 `128x128`
- 估计有效尺寸：例如 `32x32`
- 是否疑似被放大：例如 `true`
- 疑似放大倍率：例如 `4x`
- 置信度：例如 `0.92`
- 推荐操作：例如“建议还原到 32x32”
- 诊断原因：例如“4x downscale 后再 upscale 与原图高度一致”

### 2.2 非目标

本项目不尝试恢复原始图片中不存在的信息。

例如 AI 超分图像可能包含新增的生成细节。本项目只判断当前像素尺寸和可验证图像信息之间是否匹配，不判断这些细节是否来自真实世界。

## 3. 核心概念

### 3.1 物理分辨率

图片文件当前的像素尺寸，例如 `128x128`。

### 3.2 信息分辨率

图片中可验证的独立图像信息所对应的有效尺寸。例如一张 `32x32` 图被最近邻放大到 `128x128`，它的物理分辨率是 `128x128`，但信息分辨率仍接近 `32x32`。

### 3.3 有效分辨率估计

通过多尺度降采样、重建误差、感知相似度、频域分析和插值模式检测，估计图片的最低可接受表示尺寸。

## 4. 总体方案

项目采用组合式算法，而不是单一指标。

核心流程：

```text
输入图片
  -> 预处理
  -> 多尺度 downscale-upscale 重建测试
  -> 整数倍率插值检测
  -> 高频/边缘信息分析
  -> 图像质量指标评估
  -> 置信度融合
  -> 输出有效信息分辨率
```

## 5. 算法设计

### 5.1 多尺度重建误差检测

对候选缩放比例进行搜索：

```text
scale = 1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125
```

每个候选尺寸执行：

```text
1. 将原图降采样到候选尺寸
2. 再放大回原图尺寸
3. 比较重建图和原图的差异
4. 如果差异很小，说明原图存在冗余像素
```

比较指标：

- SSIM
- MS-SSIM
- LPIPS 或 DISTS
- 边缘差异
- 高频能量差异

### 5.2 整数倍率插值检测

针对常见放大倍率：

```text
2x, 3x, 4x, 5x, 6x, 8x
```

针对常见插值方式：

```text
nearest, bilinear, bicubic, lanczos
```

检测流程：

```text
for factor in candidate_factors:
  small = downscale(image, 1 / factor)
  for method in interpolation_methods:
    restored = upscale(small, method, original_size)
    error = compare(image, restored)

选择误差最低且显著优于其他候选的 factor/method
```

如果 `4x + nearest` 或 `4x + bilinear` 的重建误差明显最低，则可判断图片很可能由低分辨率图放大得到。

### 5.3 高频信息分析

使用 FFT、小波或 Laplacian 分析图像高频能量。

判断依据：

- 放大图通常高频信息不足
- 插值图在频域中会出现规律性衰减
- 最近邻放大会产生块状周期结构
- 双线性/双三次放大会产生平滑核痕迹

### 5.4 边缘保持检测

对原图和重建图分别计算边缘图：

- Sobel
- Laplacian
- Canny

如果低分辨率版本重建后仍能高度保留边缘结构，说明当前尺寸可能过大。

### 5.5 No-Reference IQA 辅助判断

使用无参考图像质量评估算法作为辅助特征：

- BRISQUE
- NIQE
- PIQE
- MUSIQ
- MANIQA
- CLIPIQA

这些指标不直接输出有效分辨率，但可以辅助判断：

- 是否过度平滑
- 是否存在压缩伪影
- 是否存在不自然纹理
- 是否疑似 AI 超分或重采样

## 6. 推荐技术栈

### 6.1 Python 原型

推荐用于第一阶段验证。

依赖：

```text
Pillow
OpenCV
numpy
scipy
scikit-image
torch
piq
lpips
pyiqa
```

用途：

- `Pillow`：基础图片读写和 resize
- `OpenCV`：边缘检测、频域处理、图像变换
- `scikit-image`：SSIM、PSNR
- `PIQ`：MS-SSIM、DISTS、BRISQUE 等
- `LPIPS`：感知相似度
- `pyiqa`：无参考图像质量评估模型

### 6.2 后端服务

可选技术：

- FastAPI
- Flask
- Node.js + Python worker

推荐架构：

```text
API 服务
  -> 图片上传
  -> Python 分析 worker
  -> 返回 JSON 结果
```

### 6.3 CLI 工具

提供命令行能力：

```bash
effective-res image.png
effective-res image.png --json
effective-res ./images --recursive --output report.json
```

## 7. 输出格式

### 7.1 JSON 输出

```json
{
  "input": "image.png",
  "physical_size": {
    "width": 128,
    "height": 128
  },
  "estimated_effective_size": {
    "width": 32,
    "height": 32
  },
  "is_likely_upscaled": true,
  "estimated_scale_factor": 4,
  "estimated_interpolation": "nearest",
  "confidence": 0.92,
  "scores": {
    "ssim": 0.997,
    "lpips": 0.012,
    "edge_similarity": 0.984,
    "high_frequency_retention": 0.961
  },
  "recommendation": "restore_to_effective_size",
  "notes": [
    "4x downscale-upscale reconstruction error is very low",
    "nearest-neighbor block pattern detected"
  ]
}
```

### 7.2 人类可读输出

```text
当前尺寸：128x128
估计信息分辨率：32x32
疑似放大倍率：4x
疑似插值方式：nearest
置信度：92%
建议：可还原到 32x32
```

## 8. 置信度设计

置信度由多个子分数组合：

```text
confidence =
  reconstruction_score * 0.35
  + interpolation_score * 0.25
  + edge_score * 0.15
  + frequency_score * 0.15
  + quality_score * 0.10
```

其中：

- `reconstruction_score`：降采样后重建相似度
- `interpolation_score`：整数倍率和插值方式匹配度
- `edge_score`：边缘结构保留程度
- `frequency_score`：高频信息是否符合候选尺寸
- `quality_score`：BRISQUE/NIQE/PIQE 等质量指标辅助分

置信度等级：

```text
>= 0.90  高置信度，可自动还原
0.75-0.90 中置信度，建议人工确认
0.60-0.75 低置信度，仅提示可能冗余
< 0.60 不建议还原
```

## 9. 场景分类策略

不同图片类型需要不同策略。

### 9.1 图标 / UI / 截图

重点：

- 边缘保真
- 文字清晰度
- 整数倍率检测
- 最近邻和双线性插值检测

### 9.2 像素画

重点：

- 最近邻块结构
- 色块边界
- 整数倍率

策略：

```text
优先还原到整数倍率对应尺寸
避免使用 Lanczos 还原
```

### 9.3 自然照片

重点：

- 感知相似度
- 高频纹理
- 噪声分布
- 不要过度缩小

### 9.4 AI 超分图片

重点：

- 判断生成细节是否稳定
- 不把所有新增纹理都视为真实信息
- 输出较低置信度

### 9.5 二维码 / 条码

不建议使用通用算法自动还原。

需要额外验证：

- 解码是否成功
- 还原后解码结果是否一致
- 容错等级是否足够

## 10. MVP 范围

第一版只做：

```text
输入：单张 PNG/JPEG/WebP
输出：有效尺寸、疑似倍率、置信度、JSON 报告
支持：CLI
算法：SSIM + 边缘差异 + 整数倍率检测
```

不做：

- 批量 Web UI
- AI 超分识别
- 复杂取证模型
- 视频帧分析

## 11. MVP 实现步骤

### 11.1 第一阶段：基础检测

- 图片读取和归一化
- 候选尺寸生成
- downscale-upscale 重建
- SSIM 计算
- 边缘相似度计算
- 输出最佳候选尺寸

### 11.2 第二阶段：整数倍率识别

- 检测 `2x/3x/4x/8x`
- 对比 nearest/bilinear/bicubic/lanczos
- 输出疑似插值方式

### 11.3 第三阶段：置信度融合

- 设计综合评分
- 增加阈值配置
- 输出解释性 notes

### 11.4 第四阶段：批处理

- 支持目录输入
- 支持 JSON/CSV 报告
- 支持 dry-run 和实际还原输出

## 12. CLI 设计

### 12.1 分析单张图片

```bash
effective-res analyze image.png
```

### 12.2 输出 JSON

```bash
effective-res analyze image.png --json
```

### 12.3 自动还原

```bash
effective-res restore image.png --output image.effective.png
```

### 12.4 批量分析

```bash
effective-res batch ./images --output report.json
```

### 12.5 保守模式

```bash
effective-res restore image.png --min-confidence 0.9
```

## 13. 伪代码

```python
def estimate_effective_resolution(image):
    original_size = image.size
    candidates = generate_candidate_scales(original_size)

    results = []

    for scale in candidates:
        small = resize_down(image, scale)
        restored = resize_up(small, original_size)

        ssim_score = compute_ssim(image, restored)
        edge_score = compute_edge_similarity(image, restored)
        frequency_score = compute_frequency_similarity(image, restored)

        result = {
            "scale": scale,
            "size": small.size,
            "ssim": ssim_score,
            "edge": edge_score,
            "frequency": frequency_score
        }
        results.append(result)

    best = select_smallest_acceptable_candidate(results)
    upscale_info = detect_interpolation_factor(image)
    confidence = fuse_confidence(best, upscale_info)

    return {
        "physical_size": original_size,
        "estimated_effective_size": best["size"],
        "is_likely_upscaled": confidence > 0.75,
        "estimated_scale_factor": upscale_info.factor,
        "estimated_interpolation": upscale_info.method,
        "confidence": confidence
    }
```

## 14. 风险与限制

### 14.1 模糊原图

一张真实拍摄但失焦的 `128x128` 图片，可能被误判为低信息量。

缓解：

- 降低自动还原置信度
- 使用自然图像质量指标辅助
- 输出“可能低信息量”而不是强制判断“被放大”

### 14.2 AI 超分图

AI 超分会生成新纹理，但这些纹理不一定是真实信息。

缓解：

- 单独标记为“疑似生成细节”
- 不直接还原到低分辨率
- 提供人工确认模式

### 14.3 JPEG 压缩

JPEG 伪影可能影响频域和边缘指标。

缓解：

- 对 JPEG 使用更宽松阈值
- 引入压缩质量估计

### 14.4 非整数倍率缩放

图片可能经过非整数倍率缩放，例如 `37x37 -> 128x128`。

缓解：

- 多尺度搜索不只检查整数倍率
- 整数倍率检测只作为加分项

## 15. 评估数据集

需要构建内部测试集：

```text
1. 原始小图
2. nearest 放大图
3. bilinear 放大图
4. bicubic 放大图
5. lanczos 放大图
6. JPEG 压缩图
7. 模糊自然图
8. 截图/UI 图
9. 像素画
10. AI 超分图
```

每张图记录：

- 原始尺寸
- 当前尺寸
- 放大倍率
- 插值方式
- 是否应还原
- 期望还原尺寸

## 16. 验收标准

MVP 验收：

- 对最近邻整数倍放大图，倍率识别准确率 >= 95%
- 对双线性/双三次整数倍放大图，倍率识别准确率 >= 85%
- 对普通自然图，误还原率 <= 5%
- 单张 `1024x1024` 图片分析时间 <= 1 秒
- CLI 能输出 JSON 报告

## 17. 后续扩展

- Web UI 上传分析
- 批量素材库清洗
- 与图片压缩服务集成
- 视频逐帧有效分辨率估计
- AI 超分检测模型
- 图像取证 resampling detection 模块
- 自动生成还原前后对比图

## 18. 推荐开源依赖

- scikit-image: https://scikit-image.org/
- OpenCV: https://opencv.org/
- PIQ: https://piq.readthedocs.io/
- LPIPS: https://github.com/richzhang/PerceptualSimilarity
- pyiqa: https://github.com/chaofengc/IQA-PyTorch
- objective-metrics: https://pypi.org/project/objective-metrics/

## 19. 项目名称建议

候选名称：

- Effective Resolution Estimator
- Image Info Resolution
- TruePixel
- PixelTruth
- InfoRes
- Resolution Auditor

推荐：

```text
InfoRes
```

简短、容易表达“信息分辨率”的概念。
