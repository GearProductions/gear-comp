# Gear Comp icon: dark rounded square, white hexagon, a cross cut out and split by a "\" band
# into two hooks. Drawn large then reduced. Writes the window icon (icon.png, 256 px) and the
# executable's icon (icon.ico, 16 to 256 px) into the folder given (crates/adam-view/assets).
# Needs Pillow: python tools/make_icon.py crates/adam-view/assets
# Replaced: icon.png and icon.ico are now the Production Gears identity's flat GC tile (white GC on
# Gear Comp's teal), logo_24/48.png its two-tone letters alone; do not run this over them.
import math, os, sys
from PIL import Image, ImageDraw, ImageFilter

S = 4096  # work size
out = sys.argv[1]

def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))

img = Image.new('RGBA', (S, S), (0, 0, 0, 0))

# rounded square: outer rim, then inner face a bit lighter
m = int(S * 0.04)
d = ImageDraw.Draw(img)
d.rounded_rectangle([m, m, S - m, S - m], radius=int(S * 0.2), fill=(18, 18, 20, 255))
m2 = int(S * 0.085)
face = Image.new('RGBA', (S, S), (0, 0, 0, 0))
fd = ImageDraw.Draw(face)
# vertical gradient for the face
grad = Image.new('RGBA', (S, S))
gd = ImageDraw.Draw(grad)
for y in range(0, S, 8):
    gd.rectangle([0, y, S, y + 8], fill=lerp((58, 56, 54, 255), (30, 30, 32, 255), y / S))
mask = Image.new('L', (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([m2, m2, S - m2, S - m2], radius=int(S * 0.15), fill=255)
img.paste(grad, (0, 0), mask)
# thin warm inner line between rim and face
ImageDraw.Draw(img).rounded_rectangle([m2, m2, S - m2, S - m2], radius=int(S * 0.15), outline=(120, 108, 88, 255), width=int(S * 0.006))

# hexagon (flat top / bottom), corners rounded by blur + threshold
c = S / 2
R = S * 0.33
hexm = Image.new('L', (S, S), 0)
pts = [(c + R * math.cos(math.radians(a)), c + R * math.sin(math.radians(a))) for a in (0, 60, 120, 180, 240, 300)]
ImageDraw.Draw(hexm).polygon(pts, fill=255)

# cross cut out of it: two round-capped bars
cut = Image.new('L', (S, S), 0)
cd = ImageDraw.Draw(cut)
w = S * 0.115
L = S * 0.19
cd.line([(c, c - L), (c, c + L)], fill=255, width=int(w))
cd.line([(c - L, c), (c + L, c)], fill=255, width=int(w))
for (x, y) in [(c, c - L), (c, c + L), (c - L, c), (c + L, c)]:
    cd.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=255)
# the "\" band splitting the cross into two hooks (white again)
band = Image.new('L', (S, S), 0)
bw = S * 0.05
ImageDraw.Draw(band).line([(c - S * 0.2, c - S * 0.2), (c + S * 0.2, c + S * 0.2)], fill=255, width=int(bw))
from PIL import ImageChops
cut = ImageChops.subtract(cut, band)
# round every corner of the cut: blur, threshold
cut = cut.filter(ImageFilter.GaussianBlur(S * 0.012)).point(lambda v: 255 if v > 128 else 0)

solid = hexm.filter(ImageFilter.GaussianBlur(S * 0.01)).point(lambda v: 255 if v > 128 else 0)
hexm = ImageChops.subtract(hexm, cut)
hexm = hexm.filter(ImageFilter.GaussianBlur(S * 0.01)).point(lambda v: 255 if v > 128 else 0)

# soft warm glow under the hexagon
glow = ImageChops.subtract(solid.filter(ImageFilter.GaussianBlur(S * 0.03)), solid)
glow_col = Image.new('RGBA', (S, S), (255, 226, 170, 255))
glow_a = glow.point(lambda v: int(v * 0.55))
img.paste(glow_col, (0, 0), glow_a)

# hexagon: white with a slight vertical shade
white = Image.new('RGBA', (S, S))
wd = ImageDraw.Draw(white)
for y in range(0, S, 8):
    wd.rectangle([0, y, S, y + 8], fill=lerp((250, 249, 246, 255), (226, 222, 214, 255), y / S))
# a thin warm rim around the hexagon and its cut-out, as in the original
rim = hexm.filter(ImageFilter.MaxFilter(17))
img.paste(Image.new('RGBA', (S, S), (214, 190, 140, 255)), (0, 0), rim)
img.paste(white, (0, 0), hexm)

# keep the glow inside the square
sq = Image.new('L', (S, S), 0)
ImageDraw.Draw(sq).rounded_rectangle([m, m, S - m, S - m], radius=int(S * 0.2), fill=255)
img.putalpha(ImageChops.multiply(img.getchannel('A'), sq))

img.resize((256, 256), Image.LANCZOS).save(os.path.join(out, 'icon.png'))
sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
img.resize((256, 256), Image.LANCZOS).save(os.path.join(out, 'icon.ico'), sizes=[(s, s) for s in sizes])
print('written:', os.path.join(out, 'icon.png'), os.path.join(out, 'icon.ico'))
