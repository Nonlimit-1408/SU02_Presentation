import os
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from collections import deque

BASE = r'D:\CMTECH\MMU\Cultural Showcase\assets'
EXT = os.path.join(BASE, 'extracted')
WEB = os.path.join(BASE, 'web')
BG_RGB = (255, 250, 240)  # #fffaf0
CANVAS_W, CANVAS_H = 640, 1280
TARGET_H = 1110
TOP_Y = 70
MAX_W = 580

def flood_bg_mask(rgb_arr, thresh=24):
    """Flood-fill background connected to the 4 edges using corner background color."""
    h, w, _ = rgb_arr.shape
    corners = np.array([
        rgb_arr[2, 2], rgb_arr[2, w-3], rgb_arr[h-3, 2], rgb_arr[h-3, w-3]
    ], dtype=np.float32)
    bg_col = np.median(corners, axis=0)
    diff = np.linalg.norm(rgb_arr.astype(np.float32) - bg_col, axis=2)
    is_bg = diff < thresh

    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if is_bg[0, x]: q.append((0, x)); visited[0, x] = True
        if is_bg[h-1, x]: q.append((h-1, x)); visited[h-1, x] = True
    for y in range(h):
        if is_bg[y, 0]: q.append((y, 0)); visited[y, 0] = True
        if is_bg[y, w-1]: q.append((y, w-1)); visited[y, w-1] = True

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    return ~visited, bg_col

def add_soft_shadow(canvas, x0, x1, y1):
    """Subtle soft oval floor contact shadow right below the garment hem."""
    sh = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    cx = (x0 + x1) // 2
    rx = int((x1 - x0) * 0.42)
    ry = 14
    d.ellipse([cx - rx, y1 - 8, cx + rx, y1 + ry], fill=(60, 42, 20, 32))
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    base_rgba = canvas.convert('RGBA')
    return Image.alpha_composite(base_rgba, sh).convert('RGB')

def normalize_rgb_mannequin(img_rgb, out_name, bg_thresh=20, draw_shadow=False):
    arr = np.array(img_rgb)
    # Exclude bottom 4% faint contact shadow when measuring true garment bottom
    fg_mask, bg_col = flood_bg_mask(arr, thresh=bg_thresh)
    # Keep only rows with substantial foreground (>= 12 px wide) to avoid specks or floor shadow haze
    row_counts = fg_mask.sum(axis=1)
    valid_rows = np.where(row_counts >= 14)[0]
    y0, y1 = int(valid_rows[0]), int(valid_rows[-1])
    col_counts = fg_mask[y0:y1+1, :].sum(axis=0)
    valid_cols = np.where(col_counts >= 8)[0]
    x0, x1 = int(valid_cols[0]), int(valid_cols[-1])

    # Soft-map near-background pixels to exact #fffaf0 so there is zero rectangle seam
    diff = np.linalg.norm(arr.astype(np.float32) - bg_col, axis=2)
    bg_blend = np.clip((diff - (bg_thresh * 0.7)) / (bg_thresh * 1.1), 0.0, 1.0)
    bg_only = ~fg_mask
    arr_f = arr.astype(np.float32)
    target = np.array(BG_RGB, dtype=np.float32)
    # Smoothly shift pure bg and soft shadow outside fg to #fffaf0
    out_arr = arr_f.copy()
    mask_shift = bg_only & (diff < bg_thresh * 1.6)
    alpha_bg = np.clip(diff / (bg_thresh * 1.6), 0.0, 1.0)
    for c in range(3):
        out_arr[:, :, c] = np.where(bg_only, target[c] * (1.0 - (1.0 - bg_blend) * 0.0) + 0, out_arr[:, :, c])
    # Simply tint the background directly where bg_only is True using target RGB
    out_arr[bg_only] = target

    # Crop tightly with small margin
    pad = 8
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(arr.shape[1], x1 + pad + 1), min(arr.shape[0], y1 + pad + 1)
    crop = Image.fromarray(np.clip(out_arr[cy0:cy1, cx0:cx1], 0, 255).astype(np.uint8), 'RGB')

    # True garment height inside crop
    gh = (y1 - y0)
    gw = (x1 - x0)
    scale = min(TARGET_H / gh, MAX_W / gw)
    nw = int(round(crop.width * scale))
    nh = int(round(crop.height * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new('RGB', (CANVAS_W, CANVAS_H), BG_RGB)
    # Position so top of garment (y0) sits at TOP_Y (70) or centered bottom at TOP_Y + TARGET_H
    paste_x = (CANVAS_W - nw) // 2
    paste_y = TOP_Y - int(round((y0 - cy0) * scale))
    # If width-capped, align bottom hem to TOP_Y + TARGET_H (1180)
    if (y1 - y0) * scale < TARGET_H - 2:
        paste_y = (TOP_Y + TARGET_H) - int(round((y1 - cy0) * scale))

    canvas.paste(resized, (paste_x, paste_y))
    if draw_shadow:
        gx0 = paste_x + int(round((x0 - cx0) * scale))
        gx1 = paste_x + int(round((x1 - cx0) * scale))
        gy1 = paste_y + int(round((y1 - cy0) * scale))
        canvas = add_soft_shadow(canvas, gx0, gx1, gy1)

    out_path = os.path.join(WEB, out_name)
    canvas.save(out_path, quality=90, optimize=True)
    print(f"{out_name}: src_bbox=({x0},{y0})-({x1},{y1}) scale={scale:.3f} -> ({paste_x},{paste_y}) {nw}x{nh}")

def repair_chitralada_rgba(im):
    """Repair torn white cutout hole along lower center skirt hem & pinholes via horizontal mirror."""
    arr = np.array(im.convert('RGBA'))
    h, w, _ = arr.shape
    a = arr[:, :, 3]
    # Find skirt center axis from intact mid-skirt rows (y = 55%..68%)
    centers = []
    for y in range(int(h * 0.55), int(h * 0.68)):
        xs = np.where(a[y] > 200)[0]
        if len(xs) > 40:
            centers.append((xs[0] + xs[-1]) / 2.0)
    cx = np.median(centers)

    # For every row in lower skirt (y >= 62%), fill interior alpha holes between leftmost and rightmost opaque pixels
    for y in range(int(h * 0.62), h - 2):
        xs = np.where(a[y] > 180)[0]
        if len(xs) < 30:
            continue
        lx, rx = int(xs[0]), int(xs[-1])
        # First pass: mirror from right side (or left side) across skirt center cx
        for x in range(lx + 1, rx):
            if a[y, x] < 220:
                mx = int(round(2 * cx - x))
                if 0 <= mx < w and a[y, mx] > 220:
                    arr[y, x] = arr[y, mx]
                else:
                    # Fallback: nearest opaque pixel in row
                    dists = np.abs(xs - x)
                    nx = xs[int(np.argmin(dists))]
                    arr[y, x] = arr[y, nx]
        # Second pass: smooth bottom skirt pixels slightly if still any pale artifact along border
        for x in range(lx + 2, rx - 2):
            rgb = arr[y, x, :3].astype(np.float32)
            # Only replace extreme white jagged specks in the dark lower skirt (y > 80%)
            if y > int(h * 0.80) and rgb.mean() > 165:
                mx = int(round(2 * cx - x))
                if 0 <= mx < w and arr[y, mx, :3].mean() < 140:
                    arr[y, x] = arr[y, mx]

    # Also patch tiny inner sleeve pinholes (y = 20%..55%)
    for y in range(int(h * 0.16), int(h * 0.58)):
        xs = np.where(a[y] > 200)[0]
        if len(xs) < 20:
            continue
        for x in range(int(xs[0]) + 1, int(xs[-1])):
            if a[y, x] < 120:
                # Check if enclosed inside very short gap (< 10px)
                l_ok = np.any(a[y, max(0, x-7):x] > 200)
                r_ok = np.any(a[y, x+1:min(w, x+8)] > 200)
                if l_ok and r_ok:
                    arr[y, x] = arr[y, x-1] if a[y, x-1] > 200 else arr[y, x+1]

    return Image.fromarray(arr, 'RGBA')

def remove_dusit_pole_rgba(im):
    """Remove thin metal stand pole sticking out below Dusit's skirt hem."""
    arr = np.array(im.convert('RGBA'))
    h, w, _ = arr.shape
    a = arr[:, :, 3]
    row_w = (a > 120).sum(axis=1)
    # Find last row where garment width >= 42% of max skirt width
    max_w = row_w[int(h*0.45):int(h*0.85)].max()
    hem_y = h - 1
    for y in range(int(h * 0.65), h):
        if row_w[y] < max_w * 0.36:
            hem_y = y
            break
    arr[hem_y:, :, 3] = 0
    return Image.fromarray(arr, 'RGBA')

def clean_dehalo_rgba_to_norm(im_rgba, out_name):
    """Erode alpha slightly, remove dark edge halo, composite on #fffaf0, normalize to 640x1280."""
    arr = np.array(im_rgba.convert('RGBA'))
    a_img = Image.fromarray(arr[:, :, 3], 'L')
    # Lightly erode 1px to shave off black cutout fringe + smooth anti-alias
    a_erode = a_img.filter(ImageFilter.MinFilter(3))
    a_soft = a_erode.filter(ImageFilter.GaussianBlur(0.6))
    a_arr = np.array(a_soft, dtype=np.float32) / 255.0
    # Push semi-opaque core back to solid so edges are crisp
    a_arr = np.clip((a_arr - 0.12) / 0.72, 0.0, 1.0)

    rgb = arr[:, :, :3].astype(np.float32)
    # Remove dark pure-black fringe right along edge pixels (0.05 < a < 0.92)
    edge_mask = (a_arr > 0.02) & (a_arr < 0.92) & (rgb.mean(axis=2) < 42)
    rgb[edge_mask] = rgb[edge_mask] * 0.4 + np.array([150, 128, 98], dtype=np.float32) * 0.6

    bg = np.array(BG_RGB, dtype=np.float32)
    comp = rgb * a_arr[:, :, None] + bg[None, None, :] * (1.0 - a_arr[:, :, None])
    comp_u8 = np.clip(comp, 0, 255).astype(np.uint8)

    # Measure tight bbox from alpha > 0.3
    fg = a_arr > 0.3
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    pad = 4
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(arr.shape[1], x1 + pad + 1), min(arr.shape[0], y1 + pad + 1)
    crop = Image.fromarray(comp_u8[cy0:cy1, cx0:cx1], 'RGB')

    gh = y1 - y0
    gw = x1 - x0
    scale = min(TARGET_H / gh, MAX_W / gw)
    nw = int(round(crop.width * scale))
    nh = int(round(crop.height * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new('RGB', (CANVAS_W, CANVAS_H), BG_RGB)
    paste_x = (CANVAS_W - nw) // 2
    paste_y = (TOP_Y + TARGET_H) - int(round((y1 - cy0) * scale))
    canvas.paste(resized, (paste_x, paste_y))

    gx0 = paste_x + int(round((x0 - cx0) * scale))
    gx1 = paste_x + int(round((x1 - cx0) * scale))
    gy1 = paste_y + int(round((y1 - cy0) * scale))
    canvas = add_soft_shadow(canvas, gx0, gx1, gy1)

    out_path = os.path.join(WEB, out_name)
    canvas.save(out_path, quality=90, optimize=True)
    print(f"{out_name}: bbox=({x0},{y0})-({x1},{y1}) scale={scale:.3f} -> {nw}x{nh}")

def make_q2_portrait(src_path, out_name, crop_box, pad_top=0, pad_side=0, pad_color=None, sharpen=False):
    """Create 600x800 normalized bust portrait."""
    im = Image.open(src_path).convert('RGB')
    w, h = im.size
    x0, y0, x1, y1 = crop_box
    if pad_top > 0 or pad_side > 0:
        if pad_color is None:
            # Sample average top border color
            arr = np.array(im)
            pad_color = tuple(int(v) for v in np.median(arr[0:5, :, :].reshape(-1, 3), axis=0))
        ext_im = Image.new('RGB', (w + pad_side * 2, h + pad_top), pad_color)
        ext_im.paste(im, (pad_side, pad_top))
        im = ext_im
        x0 += pad_side; x1 += pad_side
        y0 += pad_top; y1 += pad_top
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    res = crop.resize((600, 800), Image.Resampling.LANCZOS)
    if sharpen:
        res = res.filter(ImageFilter.UnsharpMask(radius=1.1, percent=110, threshold=2))
    out_path = os.path.join(WEB, out_name)
    res.save(out_path, quality=89, optimize=True)
    print(f"{out_name}: crop=({crop_box}) pad=({pad_top},{pad_side}) -> 600x800")

# --- RUN A: 9 Normalized Mannequins ---
normalize_rgb_mannequin(Image.open(os.path.join(BASE, 'norm_raw_rueanton.jpg')).convert('RGB'), 'norm_rueanton.jpg', bg_thresh=16)
normalize_rgb_mannequin(Image.open(os.path.join(BASE, 'norm_raw_boromphiman.jpg')).convert('RGB'), 'norm_boromphiman.jpg', bg_thresh=16)
normalize_rgb_mannequin(Image.open(os.path.join(BASE, 'norm_raw_siwalai.jpg')).convert('RGB'), 'norm_siwalai.jpg', bg_thresh=16)

clean_dehalo_rgba_to_norm(repair_chitralada_rgba(Image.open(os.path.join(EXT, 'costume02.png'))), 'norm_chitralada.jpg')
clean_dehalo_rgba_to_norm(Image.open(os.path.join(EXT, 'costume03.png')), 'norm_amarin.jpg')
clean_dehalo_rgba_to_norm(remove_dusit_pole_rgba(Image.open(os.path.join(EXT, 'costume07.png'))), 'norm_dusit.jpg')
clean_dehalo_rgba_to_norm(Image.open(os.path.join(EXT, 'costume08.png')), 'norm_chakri.jpg')
clean_dehalo_rgba_to_norm(Image.open(os.path.join(EXT, 'costume06.png')), 'norm_chakkraphat.jpg')

normalize_rgb_mannequin(Image.open(os.path.join(BASE, 'rajpattern_modern_raw.jpg')).convert('RGB'), 'norm_rajpattern.jpg', bg_thresh=18, draw_shadow=True)

# --- RUN B: Equalized Face Crops for Slide 17 (600x800) ---
# Exact visual proportions estimated from source dimensions:
# 1. royal_1_saovabha.jpg (756x1344) - face is small in full-body portrait (~y=140..310, x=320..445)
make_q2_portrait(os.path.join(BASE, 'royal_1_saovabha.jpg'), 'q2_1_saovabha.jpg', (168, 76, 588, 636), sharpen=True)
# 2. royal_2_vallabha.jpg (864x1152) - very tight face close-up, zoom out with matching studio backdrop pad
make_q2_portrait(os.path.join(BASE, 'royal_2_vallabha.jpg'), 'q2_2_vallabha.jpg', (-220, -140, 1084, 1598), pad_top=140, pad_side=220, pad_color=(244, 240, 232))
# 3. royal_3_sirikit.jpg (495x619) - head sits near top y~15..140, x~195..310 -> crop bust with subtle headroom pad
make_q2_portrait(os.path.join(BASE, 'royal_3_sirikit.jpg'), 'q2_3_sirikit.jpg', (90, -25, 420, 415), pad_top=25, pad_side=0, sharpen=True)
# 4. royal_4_sirindhorn.jpg (419x477) - head sits y~20..165, x~145..265
make_q2_portrait(os.path.join(BASE, 'royal_4_sirindhorn.jpg'), 'q2_4_sirindhorn.jpg', (48, -22, 368, 405), pad_top=22, pad_side=0, sharpen=True)

# --- RUN C: Slide 21 Showreel Vertical 3:4 Cards (600x800) ---
# Card 02: Stacked 2-row 7-day royal court showcase (Row 1: Mon-Thu, Row 2: Fri-Sun)
court = Image.open(os.path.join(BASE, 'court_seven_days.jpg')).convert('RGB')
cw, ch = court.size  # 16:9
# Figure horizontal slice boundaries across 1..7
# Each of the 7 evenly spaced figures occupies approx cw/7
# Trim outer whitespace tightly
row_w_bounds = [(int(cw*0.045), int(cw*0.585)), (int(cw*0.565), int(cw*0.960))]
top_row = court.crop((row_w_bounds[0][0], int(ch*0.08), row_w_bounds[0][1], int(ch*0.93)))
bot_row = court.crop((row_w_bounds[1][0], int(ch*0.08), row_w_bounds[1][1], int(ch*0.93)))

card02 = Image.new('RGB', (600, 800), (250, 246, 236))
d2 = ImageDraw.Draw(card02)
# Subtle gold inner hairline
d2.rectangle([16, 16, 584, 784], outline=(198, 149, 70), width=2)
# Scale Row 1 to width 548px
r1_w = 548
r1_h = int(round(top_row.height * (r1_w / top_row.width)))
r1 = top_row.resize((r1_w, r1_h), Image.Resampling.LANCZOS)
card02.paste(r1, ((600 - r1_w)//2, 36))
# Gold divider line
mid_y = 36 + r1_h + 16
d2.line([(90, mid_y), (510, mid_y)], fill=(198, 149, 70), width=2)
# Scale Row 2 to match same vertical height r1_h so all 7 figures share identical height!
r2_h = r1_h
r2_w = int(round(bot_row.width * (r2_h / bot_row.height)))
r2 = bot_row.resize((r2_w, r2_h), Image.Resampling.LANCZOS)
card02.paste(r2, ((600 - r2_w)//2, mid_y + 18))
card02.save(os.path.join(WEB, 'reel_court_vertical.jpg'), quality=90, optimize=True)
print(f"reel_court_vertical.jpg: 600x800 (r1={r1_w}x{r1_h}, r2={r2_w}x{r2_h})")

# Card 05: HM Queen Sirikit 1960 state visit (3:4 crop of king_queen.jpg)
kq = Image.open(os.path.join(EXT, 'kingQueen.jpg')).convert('RGB')
kw, kh = kq.size
# Crop centered on Queen Sirikit + beside King Rama IX cleanly in 3:4
tw = int(kh * 0.75)
tx0 = 0
kq_crop = kq.crop((tx0, 0, min(kw, tx0 + tw), kh)).resize((600, 800), Image.Resampling.LANCZOS)
kq_crop.save(os.path.join(WEB, 'reel_queen_1960.jpg'), quality=90, optimize=True)
print(f"reel_queen_1960.jpg: 600x800 (from {kw}x{kh})")
