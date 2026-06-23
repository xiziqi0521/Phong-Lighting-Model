# 实验四：Phong 局部光照模型
# 202411081099 计算机科学与技术 席子琦
基于 **Taichi Lang** 实现的交互式光线投射渲染器，包含 Phong 光照模型的完整三分量着色，支持通过 UI 实时调节材质参数。

**选做升级版**额外实现了 Blinn-Phong 模型和硬阴影，可在 UI 面板中一键切换对比。

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `phong_lighting.py` | 基础版：Phong 光照 + UI 调参 |
| `phong_advanced.py` | 选做升级版：新增 Blinn-Phong + 硬阴影 |

---

## 效果预览

场景包含两个隐式几何体：

| 几何体 | 位置 | 颜色 |
|--------|------|------|
| 红色球体 | 圆心 (-1.2, -0.2, 0)，半径 1.2 | (0.8, 0.1, 0.1) |
| 紫色圆锥 | 顶点 (1.2, 1.2, 0)，底面 y = -1.4 | (0.6, 0.2, 0.8) |

点光源位于 `(2, 3, 4)`，摄像机固定在 `(0, 0, 5)`，背景为深青色。

---

## 原理说明

### Phong 光照模型

$$I = I_{\text{ambient}} + I_{\text{diffuse}} + I_{\text{specular}}$$

| 分量 | 公式 | 描述 |
|------|------|------|
| 环境光 | $K_a \times C_{\text{light}} \times C_{\text{obj}}$ | 均匀背景光 |
| 漫反射 | $K_d \times \max(0, \mathbf{N} \cdot \mathbf{L}) \times C_{\text{light}} \times C_{\text{obj}}$ | Lambert 定律 |
| 镜面高光 (Phong) | $K_s \times \max(0, \mathbf{R} \cdot \mathbf{V})^n \times C_{\text{light}}$ | 理想反射向量 R |
| 镜面高光 (Blinn-Phong) | $K_s \times \max(0, \mathbf{N} \cdot \mathbf{H})^n \times C_{\text{light}}$ | 半程向量 H |

### Blinn-Phong vs Phong

Blinn-Phong 用**半程向量** $\mathbf{H} = \text{normalize}(\mathbf{L} + \mathbf{V})$ 代替反射向量 $\mathbf{R}$：

```
Phong:       spec = max(0, R·V)^n
Blinn-Phong: spec = max(0, N·H)^n
```

| 对比项 | Phong | Blinn-Phong |
|--------|-------|-------------|
| 高光边缘（大入射角） | 可能出现突然截断的黑色硬边 | 平滑过渡，无截断 |
| 计算量 | 需计算反射向量 R | 只需计算半程向量 H，略省 |
| 物理准确性 | 经验模型 | 更接近微表面模型 |
| 高光形状 | 在掠射角时形状失真 | 形状更稳定自然 |

### 硬阴影 (Hard Shadow)

在每个光照交点处，向光源方向额外发射一条 **Shadow Ray**。若该射线在到达光源之前被其他物体遮挡，则该点处于阴影中，只保留环境光分量：

```
交点 → Shadow Ray → 检测遮挡
  ├─ 未遮挡 → 正常计算 Ambient + Diffuse + Specular
  └─ 被遮挡 → 只保留 Ambient（阴影区域）
```

起点沿法向量偏移 `1e-3` 防止自交噪点（shadow acne）。

---

## 快速开始

### 环境要求

- Python 3.8+
- Taichi >= 1.6.0

### 安装依赖

```bash
pip install taichi
```

### 运行基础版

```bash
python phong_lighting.py
```

### 运行选做升级版

```bash
python phong_advanced.py
```

---

## 交互控制

### 基础版 & 升级版共有

| 参数 | 范围 | 默认值 | 作用 |
|------|------|--------|------|
| Ka（环境光系数） | 0.0 ~ 1.0 | 0.2 | 控制暗部亮度 |
| Kd（漫反射系数） | 0.0 ~ 1.0 | 0.7 | 控制受光面亮度 |
| Ks（镜面高光系数）| 0.0 ~ 1.0 | 0.5 | 控制高光强度 |
| Shininess（高光指数）| 1.0 ~ 128.0 | 32.0 | 控制高光集中程度 |

<img width="400" height="330" alt="20260420_083757" src="https://github.com/user-attachments/assets/1fe4dbb2-2a66-4020-8f06-1beba7636da1" />
### 升级版新增（复选框）

| 开关 | 默认 | 说明 |
|------|------|------|
| Blinn-Phong | 关 | 勾选后用半程向量 H 替代反射向量 R |
| Hard Shadow | 关 | 勾选后启用 Shadow Ray 硬阴影 |

<img width="400" height="330" alt="20260420_083936" src="https://github.com/user-attachments/assets/2a77871b-8914-409b-9963-adf7019927c0" />

---

## 代码结构

```
phong_advanced.py
├── 场景常量 & 参数 field 定义
├── intersect_sphere()      # 射线-球体求交（二次方程）
├── sphere_normal()         # 球面法向量
├── intersect_cone()        # 射线-圆锥求交（侧面 + 底盘）
├── cone_normal()           # 圆锥法向量
├── in_shadow()             # [选做] Shadow Ray 遮挡检测
├── shade()                 # 统一着色：Phong/Blinn-Phong + 阴影分支
├── render()                # 主渲染 Kernel（逐像素并行 + 深度测试）
└── main()                  # UI 主循环（滑动条 + 复选框）
```

---

## 常见问题

**画面全黑** — 方向向量未归一化，确保 N、L、V、H 均调用 `.normalized()`。

**漫反射黑色噪点** — N·L 出现负值，已用 `ti.max(0.0, ...)` 截断。

**颜色过曝发白** — 已用 `tm.clamp(color, 0.0, 1.0)` 限制输出范围。

**阴影边缘有噪点（shadow acne）** — Shadow Ray 起点已沿法向量偏移 `1e-3`。

---

## 参考资料

- Phong, B.T. (1975). *Illumination for Computer Generated Pictures*. Communications of the ACM.
- Blinn, J.F. (1977). *Models of Light Reflection for Computer Synthesized Pictures*. SIGGRAPH.
- [Taichi Lang 官方文档](https://docs.taichi-lang.org)
- [Scratchapixel — Ray Tracing & Phong Shading](https://www.scratchapixel.com)
