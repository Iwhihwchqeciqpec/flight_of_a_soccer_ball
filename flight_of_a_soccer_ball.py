import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import matplotlib.gridspec as gridspec

# --- Физические константы модели ---
m = 0.43         # Масса мяча, кг
R = 0.11         # Радиус мяча, м
S = np.pi * R**2 # Площадь сечения, м²
rho = 1.225      # Плотность воздуха, кг/м³
g = 9.81         # Ускорение свободного падения, м/с²

def derivatives(Y, params):
    """Вычисляет производные для системы ОДУ (правые части)"""
    x, y, z, vx, vy, vz = Y
    Cd, Cm, wx, wy, wz = params
    k = 0.5 * Cd * rho * S
    alpha = Cm * rho * R**3
    v = np.sqrt(vx**2 + vy**2 + vz**2)
    
    # Сила сопротивления воздуха
    Fd_x = -k * v * vx
    Fd_y = -k * v * vy
    Fd_z = -k * v * vz
    
    # Сила Магнуса (векторное произведение omega x v)
    Fm_x = alpha * (wy * vz - wz * vy)
    Fm_y = alpha * (wz * vx - wx * vz)
    Fm_z = alpha * (wx * vy - wy * vx)
    
    # Ускорения (по 2-му закону Ньютона)
    dvx_dt = (Fd_x + Fm_x) / m
    dvy_dt = (Fd_y + Fm_y - m * g) / m
    dvz_dt = (Fd_z + Fm_z) / m
    return np.array([vx, vy, vz, dvx_dt, dvy_dt, dvz_dt])

def rk4_step(Y, dt, params):
    """Один шаг метода Рунге-Кутты 4-го порядка"""
    k1 = derivatives(Y, params)
    k2 = derivatives(Y + 0.5 * dt * k1, params)
    k3 = derivatives(Y + 0.5 * dt * k2, params)
    k4 = derivatives(Y + dt * k3, params)
    return Y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def calculate_trajectory(v0, theta_deg, phi_deg, Cd, Cm, wx, wy, wz):
    """Рассчитывает полет мяча от старта до падения на землю"""
    theta0 = np.radians(theta_deg)
    phi0 = np.radians(phi_deg)
    vx0 = v0 * np.cos(theta0) * np.cos(phi0)
    vy0 = v0 * np.sin(theta0)
    vz0 = v0 * np.cos(theta0) * np.sin(phi0)
    
    Y = np.array([0.0, 0.0, 0.0, vx0, vy0, vz0])
    params = (Cd, Cm, wx, wy, wz)
    dt = 0.001
    t_max = 6.0
    t = 0.0
    trajectory = [Y.copy()]
    times = [t]
    
    while t < t_max:
        Y = rk4_step(Y, dt, params)
        t += dt
        trajectory.append(Y.copy())
        times.append(t)
        if Y[1] < 0 and len(trajectory) > 5: # Условие падения
            break
    total_time = times[-1]
    return np.array(trajectory), np.array(times), total_time

# --- Настройка темы ---
plt.style.use('dark_background')
fig = plt.figure(figsize=(16, 9.5))
fig.patch.set_facecolor('#11141a')

# Сложная сетка: левая половина отдана под 3D, правая поделена на два крупных 2D графика
gs = gridspec.GridSpec(2, 2, width_ratios=[1.1, 1.0], height_ratios=[1.0, 1.0])
plt.subplots_adjust(left=0.06, bottom=0.42, right=0.94, top=0.94, wspace=0.24, hspace=0.38)

TRAJ_COLOR = '#00f0ff'
GATE_COLOR = '#ff007f'
GRID_COLOR = '#262d3d'
TEXT_COLOR = '#e1e7f0'

# Инициализация графических окон
ax3d = fig.add_subplot(gs[:, 0], projection='3d') # Левый столбец целиком
ax_xy = fig.add_subplot(gs[0, 1])                 # Правый верхний угол
ax_xz = fig.add_subplot(gs[1, 1])                 # Правый нижний угол

for ax in [ax3d, ax_xy, ax_xz]:
    ax.set_facecolor('#161a24')

# Линии графиков
line3d, = ax3d.plot3D([], [], [], color=TRAJ_COLOR, linewidth=3, label='Траектория мяча')
start3d = ax3d.scatter([], [], [], color='#00ff66', s=70, edgecolor='white', zorder=5)
finish3d = ax3d.scatter([], [], [], color='#ff3333', s=70, edgecolor='white', zorder=5)

line_xy, = ax_xy.plot([], [], color=TRAJ_COLOR, linewidth=3)
start_xy = ax_xy.scatter([], [], color='#00ff66', s=60, edgecolor='white', zorder=5)
finish_xy = ax_xy.scatter([], [], color='#ff3333', s=60, edgecolor='white', zorder=5)

line_xz, = ax_xz.plot([], [], color=TRAJ_COLOR, linewidth=3)
start_xz = ax_xz.scatter([], [], color='#00ff66', s=60, edgecolor='white', zorder=5)
finish_xz = ax_xz.scatter([], [], color='#ff3333', s=60, edgecolor='white', zorder=5)

# Переменные для линий ворот (будут обновляться динамически)
gate3d = None
gate_xy_line = None
gate_xz_line = None


def update_gate_position(gate_distance):
    """Обновляет положение ворот на всех графиках"""
    global gate3d, gate_xy_line, gate_xz_line
    
    # Удаляем старые линии ворот
    if gate3d is not None:
        gate3d.remove()
    if gate_xy_line is not None:
        # Для axvline нужно удалять через collections
        for line in ax_xy.lines:
            if hasattr(line, '_gate_line') and line._gate_line:
                line.remove()
    if gate_xz_line is not None:
        gate_xz_line.remove()
    
    # Создаём новые линии ворот
    gate_x = [gate_distance, gate_distance, gate_distance, gate_distance]
    gate_y = [0.0, 2.44, 2.44, 0.0]
    gate_z = [-3.66, -3.66, 3.66, 3.66]
    
    gate3d, = ax3d.plot3D(gate_x, gate_y, gate_z, color=GATE_COLOR, linewidth=2.5, linestyle='--', label=f'Ворота ({gate_distance:.0f}м)')
    
    gate_xy_line = ax_xy.axvline(x=gate_distance, color=GATE_COLOR, linestyle='--', linewidth=2, alpha=0.8)
    gate_xy_line._gate_line = True  # Маркер для удаления
    
    gate_xz_line, = ax_xz.plot([gate_distance, gate_distance], [-3.66, 3.66], color=GATE_COLOR, linestyle='--', linewidth=2, alpha=0.8)
    gate_xz_line._gate_line = True

# Настройка подписей и осей
ax3d.set_title('3D МОДЕЛЬ ПОЛЕТА', color=TEXT_COLOR, fontsize=12, fontweight='bold', pad=10)
ax3d.set_xlabel('X (Дальность, м)', color=TEXT_COLOR)
ax3d.set_ylabel('Y (Высота, м)', color=TEXT_COLOR)
ax3d.set_zlabel('Z (Боковое смещение, м)', color=TEXT_COLOR)
ax3d.xaxis.pane.fill = ax3d.yaxis.pane.fill = ax3d.zaxis.pane.fill = False
ax3d.legend(loc='upper left', framealpha=0.2)

ax_xy.set_title('ВИД СБОКУ (Плоскость X-Y)', color=TEXT_COLOR, fontsize=11, fontweight='bold')
ax_xy.set_xlabel('X (Дальность, м)', color=TEXT_COLOR)
ax_xy.set_ylabel('Y (Высота, м)', color=TEXT_COLOR)
ax_xy.grid(True, color=GRID_COLOR, linestyle=':')
ax_xy.axhline(y=2.44, color='#555555', linestyle=':', alpha=0.5, label='Высота ворот (2.44м)')
ax_xy.legend(loc='upper right', framealpha=0.2)

ax_xz.set_title('ВИД СВЕРХУ: ЭФФЕКТ МАГНУСА (Плоскость X-Z)', color=TEXT_COLOR, fontsize=11, fontweight='bold')
ax_xz.set_xlabel('X (Дальность, м)', color=TEXT_COLOR)
ax_xz.set_ylabel('Z (Боковое смещение, м)', color=TEXT_COLOR)
ax_xz.grid(True, color=GRID_COLOR, linestyle=':')
ax_xz.axhline(y=-3.66, color='#555555', linestyle=':', alpha=0.5)
ax_xz.axhline(y=3.66, color='#555555', linestyle=':', alpha=0.5, label='Ширина ворот')
ax_xz.legend(loc='upper right', framealpha=0.2)

# --- Изолированное текстовое окно (Справа внизу, полностью отделено от ползунков) ---
ax_text = plt.axes([0.56, 0.03, 0.38, 0.29])
ax_text.axis('off')
info_bg = plt.Rectangle((0, 0), 1, 1, facecolor='#161a24', edgecolor=GRID_COLOR, transform=ax_text.transAxes, zorder=1)
ax_text.add_patch(info_bg)
info_text = ax_text.text(0.05, 0.90, '', transform=ax_text.transAxes, color=TEXT_COLOR,
                         fontsize=11, verticalalignment='top', fontfamily='monospace', zorder=2)

def update(val):
    v0 = s_v0.val
    theta = s_theta.val
    phi = s_phi.val
    Cd = s_Cd.val
    Cm = s_Cm.val
    wx = s_wx.val
    wy = s_wy.val
    wz = s_wz.val
    gate_dist = s_gate_dist.val  # НОВЫЙ ПАРАМЕТР
    
    traj, times, flight_time = calculate_trajectory(v0, theta, phi, Cd, Cm, wx, wy, wz)
    X, Y, Z = traj[:, 0], traj[:, 1], traj[:, 2]
    
    # Обновление положения ворот
    update_gate_position(gate_dist)
    
    # Обновление 3D
    line3d.set_data_3d(X, Y, Z)
    global start3d, finish3d
    start3d.remove(); finish3d.remove()
    start3d = ax3d.scatter([X[0]], [Y[0]], [Z[0]], color='#00ff66', s=60, edgecolor='white')
    finish3d = ax3d.scatter([X[-1]], [Y[-1]], [Z[-1]], color='#ff3333', s=60, edgecolor='white')
    
    # Динамические пределы осей для 3D
    x_max_display = max(max(X), gate_dist + 5)
    ax3d.set_xlim(0, x_max_display)
    ax3d.set_ylim(0, max(max(Y), 5))
    ax3d.set_zlim(-max(max(np.abs(Z)), 5), max(max(np.abs(Z)), 5))
    
    # Обновление 2D (Вид сбоку)
    line_xy.set_data(X, Y)
    start_xy.set_offsets(np.c_[X[0], Y[0]])
    finish_xy.set_offsets(np.c_[X[-1], Y[-1]])
    x_max_xy = max(max(X)*1.1, gate_dist + 5)
    ax_xy.set_xlim(-2, x_max_xy)
    ax_xy.set_ylim(-0.5, max(max(Y)*1.2, 6))
    
    # Обновление 2D (Вид сверху)
    line_xz.set_data(X, Z)
    start_xz.set_offsets(np.c_[X[0], Z[0]])
    finish_xz.set_offsets(np.c_[X[-1], Z[-1]])
    x_max_xz = max(max(X)*1.1, gate_dist + 5)
    ax_xz.set_xlim(-2, x_max_xz)
    max_z_view = max(max(np.abs(Z))*1.3, 6)
    ax_xz.set_ylim(-max_z_view, max_z_view)
    
    # Поиск точки пересечения створа (с учётом новой дистанции)
    idx_gate = np.where(X >= gate_dist)[0]
    if len(idx_gate) > 0:
        i = idx_gate[0]
        z_gate = Z[i]
        y_gate = Y[i]
        is_goal = (0.0 <= y_gate <= 2.44) and (-3.66 <= z_gate <= 3.66)
    else:
        z_gate = y_gate = None
        is_goal = False
        
    # Формирование текстового отчета
    y_max = np.max(Y)
    L = X[-1]
    z_final = Z[-1]
    
    analysis = "СИСТЕМА АНАЛИЗА ТРАЕКТОРИИ\n"
    analysis += "═" * 36 + "\n"
    analysis += f" Дальность полета:  {L:.2f} м\n"
    analysis += f" Макс. высота пика: {y_max:.2f} м\n"
    analysis += f" Полное смещение Z: {z_final:.2f} м\n"
    analysis += f" Время полета:      {flight_time:.2f} с\n"
    analysis += "═" * 36 + "\n"
    analysis += f" КРИТИЧЕСКАЯ ТОЧКА ВОРОТ ({gate_dist:.0f} м):\n"
    if z_gate is not None:
        analysis += f" Высота мяча: {y_gate:.2f} м (Створ: 0-2.44)\n"
        analysis += f" Смещение Z:  {z_gate:.2f} м (Створ: ±3.66)\n"
        if is_goal:
            analysis += "\n ГОЛ! Мяч в сетке ворот!"
        else:
            analysis += "\n МИМО! Мяч не попал в створ."
    else:
        if L < gate_dist:
            analysis += " Мяч упал, не долетев до ворот.\n"
            analysis += " Увеличьте начальную скорость!"
        else:
            analysis += " Мяч пересёк линию ворот\n вне зоны отслеживания."
        
    info_text.set_text(analysis)
    fig.canvas.draw_idle()

# --- Панель ползунков (Строго внизу слева, координаты [0.15 ... 0.45]) ---
panel_color = '#1c2230'
slider_inline_color = '#00f0ff'

s_v0 = Slider(plt.axes([0.14, 0.33, 0.3, 0.022], facecolor=panel_color), 'Скорость v0', 10.0, 50.0, valinit=38.0, valfmt='%.1f м/с', color=slider_inline_color)
s_theta = Slider(plt.axes([0.14, 0.28, 0.3, 0.022], facecolor=panel_color), 'Угол тангажа', 0.0, 45.0, valinit=12.0, valfmt='%.1f °', color=slider_inline_color)
s_phi = Slider(plt.axes([0.14, 0.23, 0.3, 0.022], facecolor=panel_color), 'Азимут', -25.0, 25.0, valinit=5.0, valfmt='%.1f °', color=slider_inline_color)

s_Cd = Slider(plt.axes([0.14, 0.17, 0.11, 0.022], facecolor=panel_color), 'Коэф. Cd', 0.1, 0.5, valinit=0.25, valfmt='%.2f', color='#ff007f')
s_Cm = Slider(plt.axes([0.33, 0.17, 0.11, 0.022], facecolor=panel_color), 'Коэф. Cm', 0.1, 0.8, valinit=0.3, valfmt='%.2f', color='#ff007f')

s_wx = Slider(plt.axes([0.14, 0.12, 0.11, 0.022], facecolor=panel_color), 'Винт. w_x', -30.0, 30.0, valinit=2.0, valfmt='%.1f', color=slider_inline_color)
s_wy = Slider(plt.axes([0.33, 0.12, 0.11, 0.022], facecolor=panel_color), 'Бок. w_y', -120.0, 120.0, valinit=88.0, valfmt='%.1f', color=slider_inline_color)
s_wz = Slider(plt.axes([0.14, 0.07, 0.11, 0.022], facecolor=panel_color), 'Топ-спин w_z', -40.0, 40.0, valinit=10.0, valfmt='%.1f', color=slider_inline_color)

# НОВЫЙ ПОЛЗУНОК для дистанции ворот
s_gate_dist = Slider(plt.axes([0.33, 0.07, 0.11, 0.022], facecolor=panel_color), 'Дист. ворот', 20.0, 50.0, valinit=35.0, valfmt='%.0f м', color='#ff007f')

for s in [s_v0, s_theta, s_phi, s_Cd, s_Cm, s_wx, s_wy, s_wz, s_gate_dist]:
    s.label.set_color(TEXT_COLOR)
    s.label.set_fontsize(9)
    s.valtext.set_color(TEXT_COLOR)
    s.on_changed(update)

# Кнопка сброса
reset_ax = plt.axes([0.33, 0.035, 0.11, 0.03])
button_reset = Button(reset_ax, 'Сброс', color='#ff007f', hovercolor='#ff3399')
button_reset.label.set_color('white')
button_reset.label.set_fontweight('bold')

def reset(event):
    for s in [s_v0, s_theta, s_phi, s_Cd, s_Cm, s_wx, s_wy, s_wz, s_gate_dist]:
        s.reset()
button_reset.on_clicked(reset)

# Инициализация ворот начальным значением
update_gate_position(35.0)

update(None)
plt.show()
