import pygame
import numpy as np
from numba import jit, prange

# --- НАСТРОЙКИ ---
WIDTH, HEIGHT = 800, 600
MAX_ITERATIONS = 3000  # Увеличено для прорисовки нитей
SPEED_COLOR = 0.005
QUALITY = 1 

# Улучшенные контрастные палитры
COLOR_SCHEMES = {
    'nebula': lambda mu: (
        np.sin(mu * 0.5 + 0) * 127 + 128,
        np.sin(mu * 0.3 + 2) * 127 + 128,
        np.sin(mu * 0.2 + 4) * 127 + 128
    ),
    'electric': lambda mu: (
        np.sin(mu * 0.8 + 0.5) * 127 + 128,
        np.sin(mu * 0.8 + 1.5) * 127 + 128, 
        np.sin(mu * 0.8 + 2.5) * 127 + 128
    ),
    'toxic': lambda mu: (
        np.sin(mu * 0.5) * 50,
        np.sin(mu * 0.5 + 1) * 150 + 105,
        np.sin(mu * 0.2) * 50
    ),
    'gold': lambda mu: (
        np.sin(mu * 0.4) * 100 + 155,
        np.sin(mu * 0.4 + 0.5) * 80 + 100,
        np.sin(mu * 0.4 + 1.0) * 30
    )
}

@jit(nopython=True, parallel=True, cache=True)
def calculate_mandelbrot(w, h, cx, cy, zoom, max_iter):
    # Корректный аспект для сохранения пропорций
    aspect_ratio = w / h
    dx = 3.0 / (zoom * w) * aspect_ratio
    dy = 3.0 / (zoom * h)
    
    img = np.zeros((h, w), dtype=np.float32)
    
    for y in prange(h):
        for x in prange(w):
            real = cx + (x - w/2) * dx
            imag = cy + (y - h/2) * dy
            
            z_r, z_i = 0.0, 0.0
            n = 0
            
            # Используем квадрат радиуса 16 вместо 4 для лучшего сглаживания нитей
            while n < max_iter and (z_r * z_r + z_i * z_i) <= 16.0:
                tr = z_r * z_r - z_i * z_i + real
                z_i = 2.0 * z_r * z_i + imag
                z_r = tr
                n += 1
            
            if n < max_iter:
                # Математически точное сглаживание (Renormalization)
                zn_sq = z_r * z_r + z_i * z_i
                nu = np.log2(np.log2(zn_sq) / 2)
                img[y, x] = n + 1 - nu
            else:
                img[y, x] = 0
    return img

def apply_color_scheme(it, shift, scheme):
    inner = it == 0
    # Экспоненциальное преобразование для проявления "нитей"
    # mu здесь — это плавно меняющееся значение итераций
    mu = np.where(inner, 0, np.sqrt(it) * 5 + shift * 50)
    
    r, g, b = COLOR_SCHEMES[scheme](mu)
    
    # Провал в черноту внутри множества
    r[inner], g[inner], b[inner] = 0, 0, 0
    
    img_rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    return np.transpose(img_rgb, (1, 0, 2))

def draw_info(surface, info_list, font):
    y_offset = 10
    for text in info_list:
        text_surface = font.render(text, True, (255, 255, 255))
        shadow = font.render(text, True, (0, 0, 0))
        surface.blit(shadow, (12, y_offset + 2))
        surface.blit(text_surface, (10, y_offset))
        y_offset += 25

# --- ИНИЦИАЛИЗАЦИЯ ---
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mandelbrot Dendrites Explorer")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Consolas", 18, bold=True)

PRESETS = [
    (-0.743643887037158, 0.131825904205311, "Mini Mandelbrot"),
    (-1.74920463346, 0.0, "Seahorse Valley"),
    (-0.748, 0.1, "Dendrite Forest"),
    (-0.160701, 1.037566, "Spiral Galaxy"),
    (0.281717, 0.577105, "Electric Filaments")
]

view_x, view_y, _ = PRESETS[0]
zoom = 1.0
color_shift = 0.0
current_scheme = 'nebula'
show_info = True
preset_index = 0

# --- ГЛАВНЫЙ ЦИКЛ ---
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                schemes = list(COLOR_SCHEMES.keys())
                current_scheme = schemes[(schemes.index(current_scheme) + 1) % len(schemes)]
            elif event.key == pygame.K_p:
                preset_index = (preset_index + 1) % len(PRESETS)
                view_x, view_y, _ = PRESETS[preset_index]
                zoom = 1.0
            elif event.key == pygame.K_r:
                view_x, view_y, zoom = PRESETS[0][0], PRESETS[0][1], 1.0
            elif event.key == pygame.K_i:
                show_info = not show_info

        if event.type == pygame.MOUSEBUTTONDOWN:
            # Умный зум в точку курсора
            mx, my = pygame.mouse.get_pos()
            aspect = WIDTH / HEIGHT
            dx = 3.0 / (zoom * WIDTH) * aspect
            dy = 3.0 / (zoom * HEIGHT)
            mouse_real = view_x + (mx - WIDTH/2) * dx
            mouse_imag = view_y + (my - HEIGHT/2) * dy
            
            if event.button == 4: # Zoom In
                zoom *= 1.5
                view_x += (mouse_real - view_x) * 0.5
                view_y += (mouse_imag - view_y) * 0.5
            elif event.button == 5: # Zoom Out
                zoom /= 1.5

    # Управление перемещением
    keys = pygame.key.get_pressed()
    move_speed = 0.03 / zoom
    if keys[pygame.K_LSHIFT]: move_speed *= 3
    if keys[pygame.K_LEFT]:  view_x -= move_speed
    if keys[pygame.K_RIGHT]: view_x += move_speed
    if keys[pygame.K_UP]:    view_y -= move_speed
    if keys[pygame.K_DOWN]:  view_y += move_speed
    
    color_shift += SPEED_COLOR
    
    # 1. Расчет итераций (адаптивный под зум)
    current_max_it = int(250 + 150 * np.log10(zoom + 1))
    current_max_it = min(current_max_it, MAX_ITERATIONS)
    
    raw_data = calculate_mandelbrot(WIDTH, HEIGHT, view_x, view_y, zoom, current_max_it)
    
    # 2. Покраска
    rgb_data = apply_color_scheme(raw_data, color_shift, current_scheme)
    
    # 3. Отрисовка
    fractal_surface = pygame.surfarray.make_surface(rgb_data)
    screen.blit(fractal_surface, (0, 0))
    
    if show_info:
        info = [
            f"Point: {PRESETS[preset_index][2]}",
            f"Zoom: {zoom:.2e}",
            f"Iterations: {current_max_it}",
            f"FPS: {int(clock.get_fps())}",
            "Mouse Wheel: Zoom into point",
            "P: Next Preset | SPACE: Color Scheme"
        ]
        draw_info(screen, info, font)
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
