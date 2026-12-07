
import argparse
import gc
import json
import os
import time

from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageOps

from diffusers import (
    FluxKontextPipeline,
    FluxTransformer2DModel,
    GGUFQuantizationConfig,
)

from diffusers.quantizers.gguf.utils import GGUFParameter
from accelerate import infer_auto_device_map, dispatch_model

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

CONFIG = ROOT / "configs"
MODELS = ROOT / "kontext_models"

BASE = MODELS / "flux-kontext-base"

parser = argparse.ArgumentParser()

parser.add_argument("--image", required=True)
parser.add_argument("--pov", required=True)
parser.add_argument("--hazard", required=True)

parser.add_argument(
    "--experimental",
    action="store_true",
)

parser.add_argument(
    "--pad-left",
    type=int,
    default=0,
)

args = parser.parse_args()


def load_json(filename):
    return json.loads(
        (CONFIG / filename).read_text()
    )


pov_hazards = load_json("pov_hazards.json")
hazard_models = load_json("hazard_models.json")
prompts = load_json("prompts.json")
parameters = load_json("parameters.json")

# ==========================================================
# 2. VALIDATE INPUT AND CONFIGURATION
# ==========================================================

if args.pov not in pov_hazards:
    raise ValueError(f"Unknown POV: {args.pov}")

supported = pov_hazards[args.pov]["hazards"].copy()

if args.experimental:
    supported += pov_hazards[args.pov]["experimental"]

if args.hazard not in supported:
    raise ValueError(
        f"Unsupported combination: {args.pov}/{args.hazard}"
    )

model = hazard_models.get("overrides", {}).get(
    args.pov, {}
).get(
    args.hazard,
    hazard_models["default"].get(args.hazard)
)

if model != "kontext":
    raise ValueError(
        f"Hazard {args.hazard} requires {model}"
    )

PROMPT = prompts[args.pov][args.hazard]

PARAMS = parameters["kontext"]
HARDWARE = parameters["hardware"]["kontext"]

DTYPE = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}[PARAMS["precision"]]

QUANTIZATION = PARAMS["quantization"]

GGUF = (
    MODELS / "flux-kontext-q8"
    / f"flux1-kontext-dev-{QUANTIZATION}.gguf"
)

INPUT = ROOT / args.image

DEVICE = torch.device("cuda:0")

STEPS = PARAMS["steps"]
GUIDANCE = PARAMS["guidance_scale"]
SEED = PARAMS["seed"]
RESOLUTION = PARAMS["resolution"]
MAX_SEQUENCE = PARAMS["max_sequence_length"]

for path in [INPUT, BASE, GGUF]:
    if not path.exists():
        raise FileNotFoundError(path)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

if torch.cuda.device_count() < HARDWARE["gpus"]:
    raise RuntimeError("Insufficient GPUs")

torch.set_num_threads(HARDWARE["cpus"])

# Unique output directory for each experiment

RUN_ID = os.environ.get("SLURM_JOB_ID") or (
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUTPUT = (
    OUTPUT_ROOT / args.pov / INPUT.stem
    / args.hazard / "kontext" / RUN_ID
)

OUTPUT.mkdir(parents=True, exist_ok=False)

start = time.perf_counter()

print("=" * 60)
print("FLUX KONTEXT - HAZARD GENERATION")
print("=" * 60)

print("Image:", INPUT)
print("POV:", args.pov)
print("Hazard:", args.hazard)
print("Prompt:", PROMPT)
print("Precision:", DTYPE)
print("Quantization:", QUANTIZATION)
print("Steps:", STEPS)
print("Seed:", SEED)
print("Output:", OUTPUT)

# ==========================================================
# 3. PREPARE IMAGE
# ==========================================================

original = ImageOps.exif_transpose(
    Image.open(INPUT)
).convert("RGB")

original.save(OUTPUT / "original.png")

scale = RESOLUTION / max(original.size)

width = max(
    16,
    round(original.width * scale / 16) * 16,
)

height = max(
    16,
    round(original.height * scale / 16) * 16,
)

image = original.resize(
    (width, height),
    Image.Resampling.LANCZOS,
)

# Optional lateral padding

pad_left = args.pad_left

if pad_left < 0 or pad_left % 16 != 0:
    raise ValueError(
        "Padding must be a non-negative multiple of 16"
    )

original_width = width
original_height = height

if pad_left > 0:

    padded = Image.new(
        "RGB",
        (width + pad_left, height),
    )

    # Extend the leftmost image column
    edge = image.crop((0, 0, 1, height))
    edge = edge.resize((pad_left, height))

    padded.paste(edge, (0, 0))
    padded.paste(image, (pad_left, 0))

    image = padded
    width, height = image.size

    print("Left padding:", pad_left)
    print("Padded resolution:", image.size)

image.save(OUTPUT / "input.png")

print("Original resolution:", original.size)
print("Inference resolution:", image.size)

# ==========================================================
# 4. LOAD PIPELINE AND ENCODE PROMPT
# ==========================================================

print("\nLoading text encoders...")

pipe = FluxKontextPipeline.from_pretrained(
    str(BASE),
    transformer=None,
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
    local_files_only=True,
)

print("Encoding prompt on CPU...")

with torch.no_grad():

    prompt_embeds, pooled_embeds, _ = pipe.encode_prompt(
        prompt=PROMPT,
        device=torch.device("cpu"),
        max_sequence_length=MAX_SEQUENCE,
    )

if not torch.isfinite(prompt_embeds).all().item():
    raise RuntimeError("Invalid prompt embeddings")

if not torch.isfinite(pooled_embeds).all().item():
    raise RuntimeError("Invalid pooled embeddings")

# Release text encoders before loading transformer

pipe.register_modules(
    text_encoder=None,
    text_encoder_2=None,
)

gc.collect()

# ==========================================================
# 5. GGUF COMPATIBILITY PATCH
# ==========================================================

original_new = GGUFParameter.__new__


def patched_new(
    cls,
    data,
    requires_grad=False,
    quant_type=None,
):
    if quant_type is None:
        quant_type = getattr(data, "quant_type", None)

    return original_new(
        cls,
        data,
        requires_grad=requires_grad,
        quant_type=quant_type,
    )


GGUFParameter.__new__ = staticmethod(patched_new)

# ==========================================================
# 6. LOAD QUANTIZED TRANSFORMER
# ==========================================================

print("\nLoading Q8 transformer...")

transformer = FluxTransformer2DModel.from_single_file(
    str(GGUF),
    config=str(BASE),
    subfolder="transformer",
    quantization_config=GGUFQuantizationConfig(
        compute_dtype=DTYPE,
    ),
    torch_dtype=DTYPE,
    local_files_only=True,
)

transformer.eval()

# ==========================================================
# 7. MULTI-GPU DISTRIBUTION
# ==========================================================

device_map = infer_auto_device_map(
    transformer,
    max_memory={
        0: f'{HARDWARE["gpu0_budget_gib"]}GiB',
        1: f'{HARDWARE["gpu1_budget_gib"]}GiB',
        "cpu": "32GiB",
    },
    no_split_module_classes=[
        "FluxTransformerBlock",
        "FluxSingleTransformerBlock",
    ],
)

print("Device map:", device_map)

if any(
    d in ["cpu", "disk"]
    for d in device_map.values()
):
    raise RuntimeError(
        "Unexpected CPU/disk offloading"
    )

transformer = dispatch_model(
    transformer,
    device_map=device_map,
    main_device=DEVICE,
)

pipe.register_modules(
    transformer=transformer,
)

pipe.vae.to(DEVICE)
pipe.vae.enable_tiling()

prompt_embeds = prompt_embeds.to(
    device=DEVICE,
    dtype=DTYPE,
)

pooled_embeds = pooled_embeds.to(
    device=DEVICE,
    dtype=DTYPE,
)

gc.collect()
torch.cuda.empty_cache()

assert pipe._execution_device == DEVICE

setup_time = time.perf_counter() - start

print(f"Setup time: {setup_time:.2f} s")

# ==========================================================
# 8. MONITOR DENOISING
# ==========================================================

def callback(pipe, step, timestep, kwargs):

    latents = kwargs["latents"]

    if not torch.isfinite(latents).all().item():
        raise RuntimeError(
            f"Invalid latents at step {step + 1}"
        )

    print(
        f"Completed step {step + 1}/{STEPS}",
        flush=True,
    )

    return kwargs

# ==========================================================
# 9. GENERATE HAZARD
# ==========================================================

print("\nGenerating hazard...")

inference_start = time.perf_counter()

with torch.no_grad():

    result = pipe(
        image=image,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_embeds,
        guidance_scale=GUIDANCE,
        num_inference_steps=STEPS,
        generator=torch.Generator("cpu").manual_seed(SEED),
        width=width,
        height=height,
        max_area=width * height,
        _auto_resize=False,
        max_sequence_length=MAX_SEQUENCE,
        callback_on_step_end=callback,
    ).images[0]

inference_time = (
    time.perf_counter() - inference_start
)

if pad_left > 0:

    result.save(OUTPUT / "generated_padded.png")

    if result.size != (width, height):
        raise RuntimeError(
            f"Unexpected output size: {result.size}"
        )

    result = result.crop((
        pad_left,
        0,
        pad_left + original_width,
        original_height,
    ))

result.save(OUTPUT / "generated.png")

# ==========================================================
# 10. SAVE EXPERIMENT METADATA
# ==========================================================

gpu_memory = {
    f"gpu_{i}": (
        torch.cuda.max_memory_allocated(i) / 1024**3
    )
    for i in range(torch.cuda.device_count())
}

metadata = {
    "run_id": RUN_ID,
    "image": str(INPUT.relative_to(ROOT)),
    "pov": args.pov,
    "hazard": args.hazard,
    "model": "FLUX.1 Kontext Dev",
    "prompt": PROMPT,
    "parameters": PARAMS,
    "hardware": HARDWARE,
    "original_resolution": list(original.size),
    "inference_resolution": list(image.size),
    "generated_resolution": list(result.size),
    "setup_time_seconds": setup_time,
    "inference_time_seconds": inference_time,
    "total_time_seconds": time.perf_counter() - start,
    "peak_vram_gib": gpu_memory,
    "generation_status": "completed",
    "validation_status": "pending",
    "padding_left": pad_left,
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8",
)

# ==========================================================
# 11. REPORT
# ==========================================================

print("\n" + "=" * 60)
print("KONTEXT GENERATION COMPLETED")
print("=" * 60)

print(f"Setup time: {setup_time:.2f} s")
print(f"Inference time: {inference_time:.2f} s")

for gpu, memory in gpu_memory.items():
    print(f"{gpu} peak VRAM: {memory:.2f} GiB")

print("Output:", OUTPUT / "generated.png")
