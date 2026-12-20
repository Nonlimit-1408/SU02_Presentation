import os, numpy as np
from PIL import Image, ImageFilter, ImageDraw

BASE = r'D:\CMTECH\MMU\Cultural Showcase\assets'
WEB = os.path.join(BASE, 'web')
BG_RGB = (255, 250, 240)  # #fffaf0

# =========================================================
# 1. SLIDE 18: Headless Museum Mannequin for Raj Pattern
# =========================================================
rp = Image.open(os.path.join(WEB, 'norm_rajpattern.jpg')).convert('RGB')
rt = Image.open(os.path.join(WEB, 'norm_rueanton.jpg')).convert('RGB')

rpa = np.array(rp, dtype=np.uint8)
rta = np.array(rt, dtype=np.uint8)

# 1a. Detect white standing collar left/right inner edges at y=220..255 on RP
# Center of RP collar is x=314 (half of 274..355)
# Copy the clean straight-on beige linen mannequin neck from Ruean Ton (x=270..356, y=68..150)
neck_crop = rt.crop((270, 68, 356, 152)).resize((88, 86), Image.Resampling.LANCZOS)
neck_arr = np.array(neck_crop, dtype=np.float32)

# Find exact collar boundary (white shirt pixels) so the collar overlaps naturally in front of the neck
col_patch = rpa.copy()

# Erase human head + skin completely above the white jacket collar (y < 248)
# Inside y=210..265, keep only bright white/cool-grey collar pixels (not warm skin tones: R - B > 18)
for y in range(0, 265):
    for x in range(215, 425):
        r, g, b = int(rpa[y, x, 0]), int(rpa[y, x, 1]), int(rpa[y, x, 2])
        is_skin = (r - b > 16) and (r > 120) and (r > g)
        if y < 214:
            col_patch[y, x] = BG_RGB
        elif is_skin:
            col_patch[y, x] = BG_RGB
        elif y < 236 and (r < 185 and g < 185 and b < 185):
            # dark hair/shadow above collar
            col_patch[y, x] = BG_RGB

# Also cleanly remove bare human hands protruding below cuffs (y=612..710 on far left x<188 and far right x>445)
# Check jacket cuff edge around y=600..616
for y in range(590, 720):
    for x in list(range(120, 198)) + list(range(438, 515)):
        r, g, b = int(col_patch[y, x, 0]), int(col_patch[y, x, 1]), int(col_patch[y, x, 2])
        is_skin = (r - b > 18) and (r > 90) and (r > g - 5)
        if is_skin or (y > 612 and (x < 192 or x > 446) and r < 238 and b < 232 and not (b > r + 15)):
            col_patch[y, x] = BG_RGB

# Composite linen mannequin neck behind the white standing collar
out_rp = col_patch.copy()
paste_nx, paste_ny = 270, 166
nh, nw = neck_arr.shape[:2]
for dy in range(nh):
    for dx in range(nw):
        ny, nx = paste_ny + dy, paste_nx + dx
        if ny >= 252 or nx < 0 or nx >= 640:
            continue
        nr, ng, nb = neck_arr[dy, dx]
        # Skip background pixels of the neck crop
        if np.linalg.norm(neck_arr[dy, dx] - np.array(BG_RGB)) < 16:
            continue
        # Only draw neck where existing pixel is background (behind the white collar!)
        existing = col_patch[ny, nx].astype(np.float32)
        if np.linalg.norm(existing - np.array(BG_RGB)) < 26:
            out_rp[ny, nx] = neck_arr[dy, dx].astype(np.uint8)

# Cleanly crop just the jacket + navy-gold Chong Kraben? Wait: keeping full socks/shoes looks awkward without a head OR looks fine?
# Let's trim neatly right at the knee-length Chong Kraben? Wait—white socks below Chong Kraben look natural on a full-body mannequin if clean, OR we keep the whole garment normalized so top of mannequin neck sits at y=70 and bottom shoes at y=1180!
# Let's measure tight bbox of the headless Raj Pattern and re-normalize onto 640x1280 #fffaf0 so top-to-bottom height matches Ruean Ton, Chakri, Chitralada 100%!
rp_new = Image.fromarray(out_rp, 'RGB')
arr2 = np.array(rp_new)
diff = np.linalg.norm(arr2.astype(np.float32) - np.array(BG_RGB), axis=2)
# Measure from neck top (excluding faint shadow below shoes)
row_w = (diff > 15).sum(axis=1)
valid_r = np.where(row_w >= 14)[0]
y0, y1 = int(valid_r[0]), int(valid_r[-1])
# Limit y1 to avoid floor shadow
if y1 > 1175: y1 = 1175
col_w = (diff[y0:y1+1] > 15).sum(axis=0)
valid_c = np.where(col_w >= 8)[0]
x0, x1 = int(valid_c[0]), int(valid_c[-1])

pad = 6
crop_rp = rp_new.crop((max(0, x0-pad), max(0, y0-pad), min(640, x1+pad+1), min(1280, y1+pad+1)))
gh = y1 - y0
TARGET_H = 1110
scale = min(TARGET_H / gh, 540 / (x1 - x0))
nw_f, nh_f = int(round(crop_rp.width * scale)), int(round(crop_rp.height * scale))
res_rp = crop_rp.resize((nw_f, nh_f), Image.Resampling.LANCZOS)

canvas_rp = Image.new('RGB', (640, 1280), BG_RGB)
px = (640 - nw_f) // 2
py = 70 - int(round((y0 - max(0, y0-pad)) * scale))
canvas_rp.paste(res_rp, (px, py))
canvas_rp.save(os.path.join(WEB, 'norm_rajpattern.jpg'), quality=91, optimize=True)
print(f'Headless norm_rajpattern.jpg saved! src_y=({y0}..{y1}), scale={scale:.3f}')

# =========================================================
# 2. SLIDE 17: Exact Equal Headroom Above All 4 Heads (600x800)
# =========================================================
def mirror_pad_top(im, pad_px):
    """Extend top seamlessly with softly blurred vertical mirror-reflection."""
    arr = np.array(im.convert('RGB'))
    strip = arr[:pad_px, :, :][::-1, :, :]
    # Subtle Gaussian blur on reflected extension so it reads as natural background, zero sharp crease
    strip_im = Image.fromarray(strip).filter(ImageFilter.GaussianBlur(2.2))
    out = Image.new('RGB', (im.width, im.height + pad_px))
    out.paste(strip_im, (0, 0))
    out.paste(im, (0, pad_px))
    return out

def save_q2(im, crop_box, out_name, sharpen=True):
    x0, y0, x1, y1 = crop_box
    c = im.crop((int(x0), int(y0), int(x1), int(y1))).resize((600, 800), Image.Resampling.LANCZOS)
    if sharpen:
        c = c.filter(ImageFilter.UnsharpMask(radius=1.0, percent=105, threshold=2))
    c.save(os.path.join(WEB, out_name), quality=90, optimize=True)
    return c

# Target: in EVERY 600x800 card:
#   top of hair  ~ y = 80 px (10% clean headroom!)
#   chin         ~ y = 415 px (face/hair height ~ 335 px = 42%!)
# Let's check each source carefully:

# 1. royal_1_saovabha.jpg (756x1344)
# Hair top is around y=148, chin around y=335 (head height ~187 px in source -> scale factor = 335/187 = 1.79 -> crop height = 447, crop width = 335)
# Want hair top at 10% of crop height => y0 = 148 - 45 = 103
s1 = Image.open(os.path.join(BASE, 'royal_1_saovabha.jpg')).convert('RGB')
q1 = save_q2(s1, (210, 103, 545, 550), 'q2_1_saovabha.jpg')

# 2. royal_2_vallabha.jpg (864x1152)
# Hair top is at y=64, chin around y=545 (head height ~481 px in source!)
# To give exact 10% headroom above hair (y=64) AND match ~42% head height: pad top softly by 55px!
s2_raw = Image.open(os.path.join(BASE, 'royal_2_vallabha.jpg')).convert('RGB')
s2 = mirror_pad_top(s2_raw, 55) # hair top now at y=119, height=1207
q2 = save_q2(s2, (0, 0, 864, 1152), 'q2_2_vallabha.jpg', sharpen=False)

# 3. royal_3_sirikit.jpg (495x619)
# Hair top is at y=16, chin around y=160 (head height ~144 px -> crop height = 340, width = 255)
# Want hair top at 10% (34px from top) => need 18px top mirror pad!
s3_raw = Image.open(os.path.join(BASE, 'royal_3_sirikit.jpg')).convert('RGB')
s3 = mirror_pad_top(s3_raw, 28) # hair top now at y=44
q3 = save_q2(s3, (128, 12, 383, 352), 'q2_3_sirikit.jpg')

# 4. royal_4_sirindhorn.jpg (419x477)
# Hair top is at y=28, chin around y=168 (head height ~140 px -> crop height = 330, width = 248)
# Want hair top at 10% (33px from top) => mirror pad 18px gives hair at y=46
s4_raw = Image.open(os.path.join(BASE, 'royal_4_sirindhorn.jpg')).convert('RGB')
s4 = mirror_pad_top(s4_raw, 22) # hair top now at y=50
q4 = save_q2(s4, (78, 18, 326, 348), 'q2_4_sirindhorn.jpg')

# Build side-by-side verification strip WITH horizontal guide lines at y=80 (hair top) and y=415 (chin)
strip = Image.new('RGB', (1260, 420), (245, 236, 218))
for i, qim in enumerate([q1, q2, q3, q4]):
    th = qim.resize((300, 400), Image.Resampling.LANCZOS)
    strip.paste(th, (15 + i * 310, 10))
ds = ImageDraw.Draw(strip)
ds.line([(0, 10 + 40), (1260, 10 + 40)], fill=(220, 60, 40), width=2)   # 10% headroom line (y=80/800)
ds.line([(0, 10 + 210), (1260, 10 + 210)], fill=(40, 130, 210), width=2) # ~52% chin/mid check
strip.save(os.path.join(BASE, 'q2_check_strip.jpg'), quality=90)
print('Saved q2_check_strip.jpg for visual alignment inspection!')
