#!/usr/bin/env python3
"""Colab L4/A100 独立批跑脚本：LTX-Video-0.9.7-distilled + 2x 潜空间超分（避开 IPython 内核缓存问题）。"""
import argparse
import gc
import inspect
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import subprocess
import time
import urllib.request
import zipfile

import imageio.v3 as iio
import torch
from diffusers import LTXConditionPipeline, LTXLatentUpsamplePipeline
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils import export_to_video
from PIL import Image, ImageDraw

BASE_DIR = "/content/tkus_video_batch1"
OUT_DIR = os.path.join(BASE_DIR, "videos")
WORK_IN = "/content/batch_input"
SAVED_ZIP = os.path.join(BASE_DIR, "top50_heroes.zip")
RAW_ZIP_URL = "https://raw.githubusercontent.com/sk8833192-ship-it/tkus-listing-images/main/colab/top50_heroes.zip"

NEG_PROMPT = (
    "worst quality, blurry, jittery, flickering, distorted text, warped lettering, misspelled words, "
    "melting print, deformed logo, human face, human eyes, sudden cuts, camera shake, artifacts"
)
TARGET_W, TARGET_H = 768, 768
BASE_W, BASE_H = TARGET_W // 2, TARGET_H // 2
NUM_FRAMES = 121
FPS = 24


def ensure_inputs() -> list[dict]:
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.isfile(SAVED_ZIP) or os.path.getsize(SAVED_ZIP) < 1_000_000:
        print(f"Downloading {RAW_ZIP_URL} ...", flush=True)
        urllib.request.urlretrieve(RAW_ZIP_URL, SAVED_ZIP)
    if os.path.exists(WORK_IN):
        shutil.rmtree(WORK_IN)
    os.makedirs(WORK_IN, exist_ok=True)
    with zipfile.ZipFile(SAVED_ZIP) as zf:
        zf.extractall(WORK_IN)
    manifest = json.load(open(os.path.join(WORK_IN, "manifest.json"), encoding="utf-8"))
    items = manifest["items"]
    print(f"Inputs ready: {len(items)} items (total imp={manifest['summary']['total_impressions']:,})", flush=True)
    return items


def load_pipelines():
    assert torch.cuda.is_available(), "No CUDA GPU attached!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    t0 = time.time()
    pipe = LTXConditionPipeline.from_pretrained(
        "Lightricks/LTX-Video-0.9.7-distilled",
        torch_dtype=torch.bfloat16,
    )
    pipe_up = LTXLatentUpsamplePipeline.from_pretrained(
        "Lightricks/ltxv-spatial-upscaler-0.9.7",
        vae=pipe.vae,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling()
    if vram_gb >= 38:
        pipe.to("cuda")
        pipe_up.to("cuda")
        mode = f"A100-resident ({vram_gb:.0f}GB)"
    else:
        pipe.vae.to("cuda")
        pipe_up.to("cuda")
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=2,
            use_stream=True,
            record_stream=True,
            exclude_modules=["vae"],
        )
        mode = f"L4-group-offload-stream ({vram_gb:.0f}GB)"
    cond_params = set(inspect.signature(LTXVideoCondition.__init__).parameters)
    print(f"Models loaded in {time.time()-t0:.1f}s | mode={mode} | cond_params={sorted(cond_params)}", flush=True)
    return pipe, pipe_up, mode, cond_params


def make_condition(pil_img: Image.Image, cond_params: set[str]):
    kw = {"image": pil_img} if "image" in cond_params else {"video": [pil_img]}
    if "frame_index" in cond_params:
        kw["frame_index"] = 0
    elif "target_frames" in cond_params:
        kw["target_frames"] = [0]
    return LTXVideoCondition(**kw)


def gen_one(pipe, pipe_up, cond_params: set[str], img_path: str, prompt: str, out_mp4: str, seed: int) -> dict:
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    im = Image.open(img_path).convert("RGB")
    im_base = im.resize((BASE_W, BASE_H), Image.Resampling.LANCZOS)
    im_full = im.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)

    with torch.inference_mode():
        latents = pipe(
            conditions=[make_condition(im_base, cond_params)],
            prompt=prompt,
            negative_prompt=NEG_PROMPT,
            width=BASE_W,
            height=BASE_H,
            num_frames=NUM_FRAMES,
            num_inference_steps=7,
            decode_timestep=0.05,
            decode_noise_scale=0.025,
            guidance_scale=1.0,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            output_type="latent",
        ).frames

        up_latents = pipe_up(latents=latents, output_type="latent").frames

        frames = pipe(
            conditions=[make_condition(im_full, cond_params)],
            prompt=prompt,
            negative_prompt=NEG_PROMPT,
            width=TARGET_W,
            height=TARGET_H,
            num_frames=NUM_FRAMES,
            denoise_strength=0.32,
            num_inference_steps=8,
            latents=up_latents,
            decode_timestep=0.05,
            decode_noise_scale=0.025,
            image_cond_noise_scale=0.02,
            guidance_scale=1.0,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            output_type="pil",
        ).frames[0]

    raw_mp4 = "/tmp/raw_ltx.mp4"
    export_to_video(frames, raw_mp4, fps=FPS)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_mp4,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out_mp4],
        check=True,
    )
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del latents, up_latents, frames
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "size_mb": round(os.path.getsize(out_mp4) / (1024 * 1024), 2),
    }


def build_smoke_grid(items_done: list[dict]) -> str:
    grid_rows = []
    for it in items_done:
        mp4 = os.path.join(OUT_DIR, it["output_file"])
        vid = iio.imread(mp4, plugin="pyav")
        idxs = [0, len(vid) // 3, (2 * len(vid)) // 3, len(vid) - 1]
        grid_rows.append((it["product_id"], [Image.fromarray(vid[i]).resize((384, 384)) for i in idxs]))
    grid = Image.new("RGB", (384 * 4 + 24, (384 + 32) * len(grid_rows) + 12), (245, 245, 248))
    dr = ImageDraw.Draw(grid)
    for r_i, (pid, r_imgs) in enumerate(grid_rows):
        y0 = 8 + r_i * (384 + 32)
        dr.text((12, y0 + 6), f"{pid}  (t=0s | t=1.7s | t=3.3s | t=5.0s)", fill=(20, 20, 25))
        for c_i, im in enumerate(r_imgs):
            grid.paste(im, (8 + c_i * (384 + 4), y0 + 28))
    out_p = os.path.join(BASE_DIR, "smoke_frames_grid.jpg")
    grid.save(out_p, quality=92)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--smoke-grid-n", type=int, default=2)
    args = ap.parse_args()

    items = ensure_inputs()[: args.limit]
    pipe, pipe_up, mode, cond_params = load_pipelines()

    t_batch = time.time()
    records = []
    skipped = ok_n = fail_n = 0
    for idx, it in enumerate(items, 1):
        out_mp4 = os.path.join(OUT_DIR, it["output_file"])
        img_p = os.path.join(WORK_IN, it["image_file"])
        if os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 50_000:
            skipped += 1
            records.append({"rank": it["rank"], "product_id": it["product_id"], "tiktok_id": it["tiktok_id"], "status": "skipped_exists", "file": it["output_file"]})
            continue
        try:
            st = gen_one(pipe, pipe_up, cond_params, img_p, it["prompt"], out_mp4, seed=100 + it["rank"])
            ok_n += 1
            times = [r["elapsed_s"] for r in records if r.get("elapsed_s")] + [st["elapsed_s"]]
            avg_s = sum(times) / len(times)
            rem_m = avg_s * (len(items) - idx) / 60.0
            print(f"[{idx:02d}/{len(items)}] OK {it['product_id']} | {st['elapsed_s']}s | {st['peak_vram_gb']}GB | {st['size_mb']}MB | avg={avg_s:.1f}s | eta={rem_m:.1f}m", flush=True)
            records.append({"rank": it["rank"], "product_id": it["product_id"], "tiktok_id": it["tiktok_id"], "status": "ok", "file": it["output_file"], **st})
        except Exception as e:
            fail_n += 1
            print(f"[{idx:02d}/{len(items)}] FAIL {it['product_id']}: {type(e).__name__}: {e}", flush=True)
            records.append({"rank": it["rank"], "product_id": it["product_id"], "tiktok_id": it["tiktok_id"], "status": "failed", "error": str(e)})

    done_smoke = [it for it in items[: args.smoke_grid_n] if os.path.isfile(os.path.join(OUT_DIR, it["output_file"]))]
    if done_smoke:
        gp = build_smoke_grid(done_smoke)
        print(f"SMOKE_GRID: {gp}", flush=True)

    wall_s = time.time() - t_batch
    gen_times = [r["elapsed_s"] for r in records if r.get("elapsed_s")]
    avg_s = round(sum(gen_times) / len(gen_times), 2) if gen_times else 0.0
    report = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "mode": mode,
        "model": "Lightricks/LTX-Video-0.9.7-distilled + ltxv-spatial-upscaler-0.9.7",
        "resolution": f"{TARGET_W}x{TARGET_H}",
        "duration_s": round(NUM_FRAMES / FPS, 2),
        "total_items": len(items),
        "newly_generated": ok_n,
        "skipped_existing": skipped,
        "failed": fail_n,
        "batch_wall_minutes": round(wall_s / 60.0, 2),
        "avg_seconds_per_video": avg_s,
        "throughput_videos_per_hour": round(3600.0 / avg_s, 1) if avg_s else 0.0,
        "records": records,
    }
    rep_path = os.path.join(BASE_DIR, "benchmark_report.json")
    with open(rep_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    out_zip = os.path.join(BASE_DIR, f"tkus_top{len(items)}_videos.zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(rep_path, "benchmark_report.json")
        if done_smoke:
            zf.write(os.path.join(BASE_DIR, "smoke_frames_grid.jpg"), "smoke_frames_grid.jpg")
        for it in items:
            p = os.path.join(OUT_DIR, it["output_file"])
            if os.path.isfile(p):
                zf.write(p, it["output_file"])

    print(f"DONE | ok={ok_n} skip={skipped} fail={fail_n} | avg={avg_s}s ({report['throughput_videos_per_hour']}/h) | wall={report['batch_wall_minutes']}m | zip={out_zip} ({os.path.getsize(out_zip)/(1024*1024):.1f}MB)", flush=True)


if __name__ == "__main__":
    main()
