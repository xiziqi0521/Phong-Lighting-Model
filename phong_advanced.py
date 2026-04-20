"""
实验四（选做升级版）：Blinn-Phong 光照模型 + 硬阴影
在基础版基础上新增：
  1. Blinn-Phong：用半程向量 H 替代反射向量 R
  2. 硬阴影：Shadow Ray 检测，阴影区域只计算环境光
  3. UI 新增切换开关：Blinn-Phong on/off，Shadow on/off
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
BG_COLOR    = tm.vec3(0.05, 0.2, 0.25)

SPHERE_CENTER = tm.vec3(-1.2, -0.2, 0.0)
SPHERE_RADIUS = 1.2
SPHERE_COLOR  = tm.vec3(0.8,  0.1, 0.1)

CONE_APEX   = tm.vec3(1.2,  1.2, 0.0)
CONE_BASE_Y = -1.4
CONE_RADIUS = 1.2
CONE_COLOR  = tm.vec3(0.6,  0.2, 0.8)

# ─────────────────────────────────────────────────────────────
#  可交互参数
# ─────────────────────────────────────────────────────────────
Ka        = ti.field(dtype=float, shape=())
Kd        = ti.field(dtype=float, shape=())
Ks        = ti.field(dtype=float, shape=())
Shininess = ti.field(dtype=float, shape=())

# 选做功能开关（0 = 关，1 = 开）
use_blinn_phong = ti.field(dtype=int, shape=())   # 0: Phong  1: Blinn-Phong
use_shadow      = ti.field(dtype=int, shape=())   # 0: 无阴影  1: 硬阴影

Ka[None]            = 0.2
Kd[None]            = 0.7
Ks[None]            = 0.5
Shininess[None]     = 32.0
use_blinn_phong[None] = 0
use_shadow[None]      = 0


# ─────────────────────────────────────────────────────────────
#  几何求交：球体
# ─────────────────────────────────────────────────────────────
@ti.func
def intersect_sphere(ray_o: tm.vec3, ray_d: tm.vec3) -> float:
    oc   = ray_o - SPHERE_CENTER
    a    = ray_d.dot(ray_d)
    b    = 2.0 * oc.dot(ray_d)
    c    = oc.dot(oc) - SPHERE_RADIUS * SPHERE_RADIUS
    disc = b * b - 4.0 * a * c
    t = -1.0
    if disc >= 0.0:
        sq = ti.sqrt(disc)
        t1 = (-b - sq) / (2.0 * a)
        t2 = (-b + sq) / (2.0 * a)
        if t1 > 1e-4:
            t = t1
        elif t2 > 1e-4:
            t = t2
    return t


@ti.func
def sphere_normal(hit_point: tm.vec3) -> tm.vec3:
    return (hit_point - SPHERE_CENTER).normalized()


# ─────────────────────────────────────────────────────────────
#  几何求交：圆锥
# ─────────────────────────────────────────────────────────────
@ti.func
def intersect_cone(ray_o: tm.vec3, ray_d: tm.vec3) -> float:
    cone_h = CONE_APEX[1] - CONE_BASE_Y
    k      = (CONE_RADIUS / cone_h) ** 2
    oc     = ray_o - CONE_APEX
    dy     = ray_d[1];  oy = oc[1]

    a = ray_d[0]**2 + ray_d[2]**2 - k * dy**2
    b = 2.0 * (oc[0]*ray_d[0] + oc[2]*ray_d[2] - k * oy * dy)
    c = oc[0]**2 + oc[2]**2 - k * oy**2

    t_best = -1.0
    disc   = b * b - 4.0 * a * c

    if ti.abs(a) > 1e-6 and disc >= 0.0:
        sq = ti.sqrt(disc)
        for sign in ti.static([-1.0, 1.0]):
            t_try = (-b + sign * sq) / (2.0 * a)
            if t_try > 1e-4:
                hy = ray_o[1] + t_try * ray_d[1]
                if CONE_BASE_Y <= hy <= CONE_APEX[1]:
                    if t_best < 0.0 or t_try < t_best:
                        t_best = t_try

    # 底部圆盘
    if ti.abs(ray_d[1]) > 1e-6:
        t_disk = (CONE_BASE_Y - ray_o[1]) / ray_d[1]
        if t_disk > 1e-4:
            hp = ray_o + t_disk * ray_d
            dx = hp[0] - CONE_APEX[0];  dz = hp[2] - CONE_APEX[2]
            if dx*dx + dz*dz <= CONE_RADIUS**2:
                if t_best < 0.0 or t_disk < t_best:
                    t_best = t_disk
    return t_best


@ti.func
def cone_normal(hit_point: tm.vec3) -> tm.vec3:
    n = tm.vec3(0.0, -1.0, 0.0)
    if ti.abs(hit_point[1] - CONE_BASE_Y) > 1e-3:
        cone_h = CONE_APEX[1] - CONE_BASE_Y
        k      = CONE_RADIUS / cone_h
        dx     = hit_point[0] - CONE_APEX[0]
        dz     = hit_point[2] - CONE_APEX[2]
        r_xz   = ti.sqrt(dx*dx + dz*dz)
        n = tm.vec3(dx, k * r_xz, dz).normalized()
    return n


# ─────────────────────────────────────────────────────────────
#  选做 2：硬阴影 — Shadow Ray 检测
# ─────────────────────────────────────────────────────────────
@ti.func
def in_shadow(hit_pos: tm.vec3, normal: tm.vec3) -> bool:
    """
    从交点向光源方向发射 Shadow Ray。
    偏移起点（沿法向量微移）避免与自身表面误交。
    若 Shadow Ray 在到达光源之前击中任意物体，则该点处于阴影中。
    """
    light_dir  = LIGHT_POS - hit_pos
    light_dist = light_dir.norm()            # 到光源的距离
    shadow_d   = light_dir.normalized()

    # 沿法向量偏移一小段，防止自交（"shadow acne"）
    shadow_o = hit_pos + 1e-3 * normal

    shadowed = False

    t_s = intersect_sphere(shadow_o, shadow_d)
    # 只有在到达光源之前击中才算遮挡
    if 1e-4 < t_s < light_dist:
        shadowed = True

    if not shadowed:
        t_c = intersect_cone(shadow_o, shadow_d)
        if 1e-4 < t_c < light_dist:
            shadowed = True

    return shadowed


# ─────────────────────────────────────────────────────────────
#  着色器：Phong / Blinn-Phong（统一接口，运行时分支）
# ─────────────────────────────────────────────────────────────
@ti.func
def shade(hit_pos: tm.vec3, normal: tm.vec3, obj_color: tm.vec3) -> tm.vec3:
    """
    统一着色函数，根据 use_blinn_phong / use_shadow 开关动态选择路径。

    Phong:       高光项 = max(0, R·V)^n      R = 2(N·L)N - L
    Blinn-Phong: 高光项 = max(0, N·H)^n      H = normalize(L + V)

    Blinn-Phong 在大入射角（掠射）时高光边缘更平滑，
    不像 Phong 那样会出现突然截断的黑色边缘。
    """
    N = normal.normalized()
    L = (LIGHT_POS  - hit_pos).normalized()
    V = (CAMERA_POS - hit_pos).normalized()

    # 环境光：始终计算（即使在阴影中）
    ambient = Ka[None] * LIGHT_COLOR * obj_color

    # ── 阴影检测 ───────────────────────────────────────────
    is_shadowed = False
    if use_shadow[None] == 1:
        is_shadowed = in_shadow(hit_pos, N)

    color = ambient   # 阴影内只保留环境光

    if not is_shadowed:
        NdotL = ti.max(0.0, N.dot(L))
        diffuse = Kd[None] * NdotL * LIGHT_COLOR * obj_color

        # ── Phong vs Blinn-Phong 高光 ──────────────────────
        spec_val = 0.0
        if use_blinn_phong[None] == 1:
            # Blinn-Phong：半程向量 H
            H        = (L + V).normalized()
            spec_val = ti.pow(ti.max(0.0, N.dot(H)), Shininess[None])
        else:
            # Phong：理想反射向量 R
            R        = (2.0 * NdotL * N - L).normalized()
            spec_val = ti.pow(ti.max(0.0, R.dot(V)), Shininess[None])

        specular = Ks[None] * spec_val * LIGHT_COLOR
        color    = ambient + diffuse + specular

    return tm.clamp(color, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────
#  主渲染 Kernel
# ─────────────────────────────────────────────────────────────
@ti.kernel
def render():
    for i, j in pixels:
        aspect = float(WIDTH) / float(HEIGHT)
        u = (2.0 * float(i) / float(WIDTH)  - 1.0) * aspect
        v =  2.0 * float(j) / float(HEIGHT) - 1.0

        ray_o = CAMERA_POS
        ray_d = tm.vec3(u, v, -1.0).normalized()

        t_sphere = intersect_sphere(ray_o, ray_d)
        t_cone   = intersect_cone(ray_o, ray_d)

        color = BG_COLOR

        hit_sphere = t_sphere > 0.0
        hit_cone   = t_cone   > 0.0

        # 深度竞争：选最近正交点
        if hit_sphere and (not hit_cone or t_sphere <= t_cone):
            hp    = ray_o + t_sphere * ray_d
            n     = sphere_normal(hp)
            color = shade(hp, n, SPHERE_COLOR)
        elif hit_cone:
            hp    = ray_o + t_cone * ray_d
            n     = cone_normal(hp)
            color = shade(hp, n, CONE_COLOR)

        pixels[i, j] = color


# ─────────────────────────────────────────────────────────────
#  UI 主循环
# ─────────────────────────────────────────────────────────────
def main():
    window = ti.ui.Window("Phong Lighting — Lab 4 (选做升级版)", (WIDTH, HEIGHT))
    canvas = window.get_canvas()
    gui    = window.get_gui()

    # Python 端持有开关状态（bool），写入 Taichi field
    blinn_on  = False
    shadow_on = False

    print("选做升级版已启动")
    print("  · Blinn-Phong 开关：UI 面板 'Blinn-Phong' 复选框")
    print("  · 硬阴影   开关：UI 面板 'Hard Shadow'  复选框")

    while window.running:
        # ── 材质参数面板 ──────────────────────────────────
        with gui.sub_window("Material Parameters", 0.02, 0.02, 0.36, 0.38):
            Ka[None]        = gui.slider_float("Ka  (Ambient)",  Ka[None],        0.0,   1.0)
            Kd[None]        = gui.slider_float("Kd  (Diffuse)",  Kd[None],        0.0,   1.0)
            Ks[None]        = gui.slider_float("Ks  (Specular)", Ks[None],        0.0,   1.0)
            Shininess[None] = gui.slider_float("Shininess",      Shininess[None], 1.0, 128.0)

            gui.text("")   # 空行分隔

            # 复选框：返回新状态
            blinn_on  = gui.checkbox("Blinn-Phong (vs Phong)", blinn_on)
            shadow_on = gui.checkbox("Hard Shadow",             shadow_on)

        # 将 Python bool 同步到 Taichi field
        use_blinn_phong[None] = 1 if blinn_on  else 0
        use_shadow[None]      = 1 if shadow_on else 0

        render()
        canvas.set_image(pixels)
        window.show()


if __name__ == "__main__":
    main()
