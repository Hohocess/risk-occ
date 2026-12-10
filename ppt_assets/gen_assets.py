# -*- coding: utf-8 -*-
import os, sys, base64, io, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import web_app

CKPT = "checkpoints/best_webdemo.pt"
SCENE = "syn_car_fast_ahead"
OUT = "ppt_assets"
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)

def b2im(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

def font(sz):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()

def labeled_block(img, text, w=420, h=300):
    img = img.resize((w, h - 24), Image.LANCZOS) if img.size != (w, h - 24) else img
    out = Image.new("RGB", (w, h), (12, 14, 20))
    out.paste(img, (0, 24))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, w, 24], fill=(30, 38, 52))
    d.text((8, 4), text, fill=(230, 235, 245), font=font(15))
    return out

model = web_app.get_model(CKPT)
ds = web_app.get_ds(SCENE)
samples = list(ds.samples)
print("samples:", samples[:3], "n=", len(samples))

W, H = 1284, 680
frames = []
first_blocks = None
for i, (sc, tok) in enumerate(samples):
    r = web_app.process_sample(sc, tok, CKPT)
    blocks = [
        labeled_block(b2im(r["input"]), "INPUT 3-cams"),
        labeled_block(b2im(r["bev_depth"]), "LSS BEV DEPTH (feature)"),
        labeled_block(b2im(r["pred"]), "RISK PRED"),
        labeled_block(b2im(r["gt"]), "RISK GT"),
    ]
    if r.get("sem_tex_gt"):
        blocks.append(labeled_block(b2im(r["sem_tex_gt"]), "SEM TEXTURE (final render)"))
    canvas = Image.new("RGB", (W, H), (10, 12, 18))
    # title
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, 42], fill=(18, 22, 32))
    d.text((14, 10), "RiskOcc4D-Lite  demo  ·  %s  ·  frame %03d/%03d  ·  pred_max=%.3f  ·  %.0f ms" % (SCENE, i + 1, len(samples), r.get("pred_max", 0), r.get("ms", 0)), fill=(225, 230, 240), font=font(19))
    row1y = 50
    row2y = 368
    # row1: input bev pred
    x = 12
    for b in blocks[:3]:
        canvas.paste(b, (x, row1y)); x += b.width + 12
    # row2: gt tex (centered)
    rest = blocks[3:]
    tw = sum(b.width for b in rest) + 12 * (len(rest) - 1)
    x = (W - tw) // 2
    for b in rest:
        canvas.paste(b, (x, row2y)); x += b.width + 12
    fp = os.path.join(OUT, "frames", "f_%03d.png" % i)
    canvas.save(fp)
    frames.append(fp)
    if i == 0:
        first_blocks = blocks
        for name, b in zip(["input", "bev_depth", "pred", "gt", "sem_tex"], blocks):
            b.save(os.path.join(OUT, name + ".png"))
    if i >= 15:
        break

# 静态关键图: 不用标签条, 保留渲染细节
r0 = web_app.process_sample(SCENE, samples[0][1], CKPT)
for name in ["input", "bev_depth", "pred", "gt", "sem_tex_gt"]:
    if r0.get(name):
        b2im(r0[name]).save(os.path.join(OUT, "full_" + name + ".png"))
print("frames:", len(frames), "->", os.path.join(OUT, "frames"))
# ffmpeg 合成 mp4 (h264 + yuv420p 保 PowerPoint 兼容)
ff = "ffmpeg"
cmd = [ff, "-y", "-framerate", "5", "-i", os.path.join(OUT, "frames", "f_%03d.png"),
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "main", "-movflags", "+faststart",
       os.path.join(OUT, "demo_riskocc.mp4")]
r = subprocess.run(cmd, capture_output=True, text=True)
print("ffmpeg rc:", r.returncode, (r.stderr or r.stdout)[-300:] if r.returncode else "OK")
print("VIDEO:", os.path.join(OUT, "demo_riskocc.mp4"), os.path.exists(os.path.join(OUT, "demo_riskocc.mp4")))
