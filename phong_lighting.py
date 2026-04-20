"""
实验四：Phong 局部光照模型
使用 Taichi 实现 Ray Casting + Phong Shading
几何体：红色球体 + 紫色圆锥，支持 UI 实时调参
"""

import taichi as ti
import taichi.math as tm

ti.init(arch=ti.gpu)

# ─────────────────────────────────────────────────────────────
#  窗口与画布
# ─────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 800, 600
pixels = ti.Vector.field(3, dtype=float, shape=(WIDTH, HEIGHT))

# ─────────────────────────────────────────────────────────────
#  场景常量
# ─────────────────────────────────────────────────────────────
CAMERA_POS  = tm.vec3(0.0,  0.0, 5.0)
LIGHT_POS   = tm.vec3(2.0,  3.0, 4.0)
LIGHT_COLOR = tm.vec3(1.0,  1.0, 1.0)
BG_COLOR    = tm.vec3(0.05, 0.2, 0.25)   # 深青色背景

# 红色球体
SPHERE_CENTER = tm.vec3(-1.2, -0.2, 0.0)
SPHERE_RADIUS = 1.2
SPHERE_COLOR  = tm.vec3(0.8,  0.1, 0.1)

# 紫色圆锥（顶点朝上）
CONE_APEX    = tm.vec3(1.2, 1.2, 0.0)
CONE_BASE_Y  = -1.4
CONE_RADIUS  = 1.2
CONE_COLOR   = tm.vec3(0.6, 0.2, 0.8)

# ─────────────────────────────────────────────────────────────
#  可交互材质参数（Taichi scalar field，可被 kernel 读写）
# ─────────────────────────────────────────────────────────────
Ka        = ti.field(dtype=float, shape=())   # 环境光系数
Kd        = ti.field(dtype=float, shape=())   # 漫反射系数
Ks        = ti.field(dtype=float, shape=())   # 镜面高光系数
Shininess = ti.field(dtype=float, shape=())   # 高光指数

Ka[None]        = 0.2
Kd[None]        = 0.7
Ks[None]        = 0.5
Shininess[None] = 32.0


# ─────────────────────────────────────────────────────────────
#  几何求交：球体
# ─────────────────────────────────────────────────────────────
@ti.func
def intersect_sphere(ray_o: tm.vec3, ray_d: tm.vec3) -> float:
    """
    射线与球体求交。
    射线方程：P(t) = ray_o + t * ray_d
    球方程：|P - center|² = r²
    展开得：at² + bt + c = 0
    返回最近正交点距离 t；无交点返回 -1.0。
    """
    oc   = ray_o - SPHERE_CENTER
    a    = ray_d.dot(ray_d)
    b    = 2.0 * oc.dot(ray_d)
    c    = oc.dot(oc) - SPHERE_RADIUS * SPHERE_RADIUS
    disc = b * b - 4.0 * a * c

    t = -1.0
    if disc >= 0.0:
        sqrt_disc = ti.sqrt(disc)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)
        if t1 > 1e-4:
            t = t1
        elif t2 > 1e-4:
            t = t2
    return t


@ti.func
def sphere_normal(hit_point: tm.vec3) -> tm.vec3:
    """球面法向量 = (交点 - 球心) 归一化"""
    return (hit_point - SPHERE_CENTER).normalized()


# ─────────────────────────────────────────────────────────────
#  几何求交：圆锥
# ─────────────────────────────────────────────────────────────
@ti.func
def intersect_cone(ray_o: tm.vec3, ray_d: tm.vec3) -> float:
    """
    射线与圆锥（侧面 + 底部圆盘）求交。
    圆锥以 CONE_APEX 为顶点，向下张开至 y = CONE_BASE_Y。
    设 h = CONE_APEX.y - CONE_BASE_Y，k = (CONE_RADIUS/h)²（tan²半顶角）。
    将射线代入圆锥隐式方程展开为二次方程求解。
    返回最近正 t；无交点返回 -1.0。
    """
    cone_h = CONE_APEX[1] - CONE_BASE_Y          # 圆锥高度（正值）
    k      = (CONE_RADIUS / cone_h) ** 2          # tan²(半顶角)

    oc = ray_o - CONE_APEX                         # 平移到顶点坐标系
    dy = ray_d[1]
    oy = oc[1]

    # 侧面二次方程系数
    a = ray_d[0]**2 + ray_d[2]**2 - k * dy**2
    b = 2.0 * (oc[0]*ray_d[0] + oc[2]*ray_d[2] - k * oy * dy)
    c = oc[0]**2 + oc[2]**2 - k * oy**2

    t_best = -1.0
    disc = b * b - 4.0 * a * c

    if ti.abs(a) > 1e-6 and disc >= 0.0:
        sq = ti.sqrt(disc)
        # 检查两个根
        for sign in ti.static([-1.0, 1.0]):
            t_try = (-b + sign * sq) / (2.0 * a)
            if t_try > 1e-4:
                hy = ray_o[1] + t_try * ray_d[1]
                # 交点必须在顶点到底面的 y 范围内
                if CONE_BASE_Y <= hy <= CONE_APEX[1]:
                    if t_best < 0.0 or t_try < t_best:
                        t_best = t_try

    # 底部圆盘求交
    if ti.abs(ray_d[1]) > 1e-6:
        t_disk = (CONE_BASE_Y - ray_o[1]) / ray_d[1]
        if t_disk > 1e-4:
            hp = ray_o + t_disk * ray_d
            dx = hp[0] - CONE_APEX[0]
            dz = hp[2] - CONE_APEX[2]
            if dx*dx + dz*dz <= CONE_RADIUS**2:
                if t_best < 0.0 or t_disk < t_best:
                    t_best = t_disk

    return t_best


@ti.func
def cone_normal(hit_point: tm.vec3) -> tm.vec3:
    """
    圆锥法向量：
    - 若交点在底面（y ≈ CONE_BASE_Y），法向量朝下 (0, -1, 0)
    - 否则为侧面梯度方向（垂直于母线，指向外侧）
    """
    n = tm.vec3(0.0, -1.0, 0.0)
    if ti.abs(hit_point[1] - CONE_BASE_Y) > 1e-3:
        cone_h = CONE_APEX[1] - CONE_BASE_Y
        k      = CONE_RADIUS / cone_h
        dx     = hit_point[0] - CONE_APEX[0]
        dz     = hit_point[2] - CONE_APEX[2]
        r_xz   = ti.sqrt(dx*dx + dz*dz)
        # 侧面外法向量：水平分量向外，垂直分量与锥角相关
        n = tm.vec3(dx, k * r_xz, dz).normalized()
    return n


# ─────────────────────────────────────────────────────────────
#  Phong 着色函数
# ─────────────────────────────────────────────────────────────
@ti.func
def phong_shade(hit_pos: tm.vec3, normal: tm.vec3, obj_color: tm.vec3) -> tm.vec3:
    """
    Phong 光照模型：
      I = Ka * C_light * C_obj                         (环境光)
        + Kd * max(0, N·L) * C_light * C_obj           (漫反射)
        + Ks * max(0, R·V)^Shininess * C_light          (镜面高光)
    所有方向向量必须归一化，最终颜色 clamp 到 [0, 1]。
    """
    N = normal.normalized()
    L = (LIGHT_POS  - hit_pos).normalized()   # 指向光源
    V = (CAMERA_POS - hit_pos).normalized()   # 指向摄像机

    # 理想反射向量：R = 2(N·L)N - L
    NdotL = ti.max(0.0, N.dot(L))
    R     = (2.0 * NdotL * N - L).normalized()

    # 三分量
    ambient  = Ka[None] * LIGHT_COLOR * obj_color
    diffuse  = Kd[None] * NdotL * LIGHT_COLOR * obj_color
    spec_val = ti.pow(ti.max(0.0, R.dot(V)), Shininess[None])
    specular = Ks[None] * spec_val * LIGHT_COLOR

    return tm.clamp(ambient + diffuse + specular, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────
#  主渲染 Kernel（每帧调用）
# ─────────────────────────────────────────────────────────────
@ti.kernel
def render():
    for i, j in pixels:
        # 像素坐标映射到世界空间 [-aspect, aspect] x [-1, 1]
        aspect = float(WIDTH) / float(HEIGHT)
        u = (2.0 * float(i) / float(WIDTH)  - 1.0) * aspect
        v =  2.0 * float(j) / float(HEIGHT) - 1.0

        ray_o = CAMERA_POS
        ray_d = tm.vec3(u, v, -1.0).normalized()

        t_sphere = intersect_sphere(ray_o, ray_d)
        t_cone   = intersect_cone(ray_o, ray_d)

        color = BG_COLOR   # 默认：背景色

        hit_sphere = t_sphere > 0.0
        hit_cone   = t_cone   > 0.0

        # ── 深度测试：选最近正交点 ──────────────────────────
        if hit_sphere and (not hit_cone or t_sphere <= t_cone):
            hp    = ray_o + t_sphere * ray_d
            n     = sphere_normal(hp)
            color = phong_shade(hp, n, SPHERE_COLOR)
        elif hit_cone:
            hp    = ray_o + t_cone * ray_d
            n     = cone_normal(hp)
            color = phong_shade(hp, n, CONE_COLOR)

        pixels[i, j] = color


# ─────────────────────────────────────────────────────────────
#  UI 主循环
# ─────────────────────────────────────────────────────────────
def main():
    window = ti.ui.Window("Phong Lighting — Lab 4", (WIDTH, HEIGHT))
    canvas = window.get_canvas()
    gui    = window.get_gui()

    print("Phong Lighting Lab 4 — 使用侧边栏滑动条调节材质参数，关闭窗口退出")

    while window.running:
        # ── 侧边栏参数面板 ──────────────────────────────────
        with gui.sub_window("Material Parameters", 0.02, 0.02, 0.34, 0.26):
            Ka[None]        = gui.slider_float("Ka  (Ambient)",  Ka[None],        0.0,   1.0)
            Kd[None]        = gui.slider_float("Kd  (Diffuse)",  Kd[None],        0.0,   1.0)
            Ks[None]        = gui.slider_float("Ks  (Specular)", Ks[None],        0.0,   1.0)
            Shininess[None] = gui.slider_float("Shininess",      Shininess[None], 1.0, 128.0)

        render()
        canvas.set_image(pixels)
        window.show()


if __name__ == "__main__":
    main()
