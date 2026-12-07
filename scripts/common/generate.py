import os
import argparse
import gc
import sys
import time
import torch

from pathlib import Path
from PIL import Image

from diffusers import FluxPipeline, FluxTransformer2DModel

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

RIGIT = ROOT / "RigIT"
BASE = ROOT / "models/flux-dev"
LORA = ROOT / "models/rigit-lora"

sys.path.insert(0, str(RIGIT))

from rigit.pipeline import (
    load_lora_adapters,
    bbox_condition,
)

from rigit.flux_omini import (
    Condition,
    generate,
    block_forward,
    single_block_forward,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--stage",
    choices=["encode", "generate"],
    required=True,
)

parser.add_argument(
    "--scene",
    default="wooden_cabinet",
)

parser.add_argument(
    "--steps",
    type=int,
    default=8,
)

args = parser.parse_args()

SCENE = OUTPUT_ROOT / "rigit_inputs" / args.scene

if not SCENE.exists():
    SCENE = RIGIT / "examples" / args.scene

RUN_NAME = os.environ.get("RIGIT_RUN", "optimized")

OUTPUT_DIR = (
    OUTPUT_ROOT / "rigit_benchmark"
    / args.scene / RUN_NAME
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS = (
    OUTPUT_ROOT / "rigit_smoke"
    / args.scene / "prompt_embeds.pt"
)

PRECISION = os.environ.get("RIGIT_PRECISION", "fp32")

DTYPE = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}[PRECISION]

print("Compute precision:", DTYPE)

GPU0 = torch.device("cuda:0")
GPU1 = torch.device("cuda:1")
CPU = torch.device("cpu")

RESOLUTION = 512
GUIDANCE = 5.0
SEED = 42

# Resident transformer block budgets
GPU0_BUDGET = 6 * 1024**3
GPU1_BUDGET = 7 * 1024**3

torch.set_num_threads(8)

start = time.perf_counter()

# ==========================================================
# 1. PREPARE OFFICIAL EXAMPLE
# ==========================================================

PROMPT = (
    SCENE / "edit_prompt.txt"
).read_text().strip()

print("Scene:", SCENE)
print("Prompt:", PROMPT)

# ==========================================================
# 2. ENCODE PROMPT ON CPU
# ==========================================================

if args.stage == "encode":

    print("Loading text encoders...")

    pipe = FluxPipeline.from_pretrained(
        str(BASE),
        transformer=None,
        torch_dtype=DTYPE,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

    print("Encoding prompt on CPU...")

    with torch.no_grad():

        prompt_embeds, pooled_embeds, _ = pipe.encode_prompt(
            prompt=PROMPT,
            device=CPU,
            max_sequence_length=512,
        )

    assert torch.isfinite(prompt_embeds).all()
    assert torch.isfinite(pooled_embeds).all()

    torch.save(
        {
            "prompt": PROMPT,
            "prompt_embeds": prompt_embeds.cpu(),
            "pooled_prompt_embeds": pooled_embeds.cpu(),
        },
        EMBEDDINGS,
    )

    print("Embeddings saved:", EMBEDDINGS)
    print("Encoding completed.")

    sys.exit(0)

# ==========================================================
# 3. CHECK GPUs
# ==========================================================

if torch.cuda.device_count() < 2:
    raise RuntimeError("Two GPUs are required")

for i in range(2):

    print(
        f"GPU {i}:",
        torch.cuda.get_device_name(i),
    )

# ==========================================================
# 4. PREPARE CONDITIONS
# ==========================================================

size = (RESOLUTION, RESOLUTION)

source = Image.open(
    SCENE / "input.png"
).convert("RGB").resize(
    size,
    Image.Resampling.LANCZOS,
)

source_wireframe = Image.open(
    SCENE / "source_wireframe.png"
).convert("L").resize(
    size,
    Image.Resampling.LANCZOS,
)

target_wireframe = Image.open(
    SCENE / "articulated_wireframe.png"
).convert("L").resize(
    size,
    Image.Resampling.LANCZOS,
)

wireframe = bbox_condition(
    source_wireframe,
    target_wireframe,
)

conditions = [
    Condition(source, "src_img", [0, 0], 1.0),
    Condition(wireframe, "bbox", [0, 0], 1.0),
]

source.save(OUTPUT_DIR / "original.png")

wireframe.save(
    OUTPUT_DIR / "wireframe_condition.png"
)

# ==========================================================
# 5. LOAD PRECOMPUTED EMBEDDINGS
# ==========================================================

print("Loading prompt embeddings...")

embeddings = torch.load(
    EMBEDDINGS,
    map_location="cpu",
    weights_only=True,
)

assert embeddings["prompt"] == PROMPT

prompt_embeds = embeddings["prompt_embeds"]
pooled_embeds = embeddings["pooled_prompt_embeds"]

# ==========================================================
# 6. LOAD PIPELINE SHELL
# ==========================================================

print("Loading pipeline shell...")

pipe = FluxPipeline.from_pretrained(
    str(BASE),
    transformer=None,
    text_encoder=None,
    text_encoder_2=None,
    torch_dtype=DTYPE,
    local_files_only=True,
    low_cpu_mem_usage=True,
)

# ==========================================================
# 7. LOAD TRANSFORMER ON CPU
# ==========================================================

print("Loading FLUX.1 Dev transformer on CPU...")

transformer = FluxTransformer2DModel.from_pretrained(
    str(BASE),
    subfolder="transformer",
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
    local_files_only=True,
)

pipe.register_modules(transformer=transformer)

# ==========================================================
# 8. LOAD OFFICIAL RIGIT LORA ADAPTERS
# ==========================================================

print("Loading RigIt LoRA adapters...")

pipe.load_lora_weights(
    str(LORA),
    weight_name="src_img.safetensors",
    adapter_name="src_img",
    local_files_only=True,
)

pipe.load_lora_weights(
    str(LORA),
    weight_name="bbox.safetensors",
    adapter_name="bbox",
    local_files_only=True,
)

pipe.set_adapters(["src_img", "bbox"])

# Verify that both adapters are active

from peft.tuners.tuners_utils import BaseTunerLayer

layers = [
    m for m in pipe.transformer.modules()
    if isinstance(m, BaseTunerLayer)
]

if not layers:
    raise RuntimeError("No LoRA layers found")

for layer in layers:
    if not {"src_img", "bbox"}.issubset(layer.active_adapters):
        raise RuntimeError("Missing active LoRA adapter")

print("Active adapters:", pipe.get_active_adapters())
print("LoRA layers:", len(layers))

transformer.to(dtype=DTYPE)
transformer.eval()
transformer.requires_grad_(False)

print("Transformer dtype:", transformer.dtype)
print("VAE dtype:", pipe.vae.dtype)

pipe.vae.eval()

gc.collect()

print("Both RigIt adapters loaded.")

# ==========================================================
# 9. MOVE SMALL MODULES TO GPU 0
# ==========================================================

print("Preparing GPU placement...")

for name in [
    "x_embedder",
    "context_embedder",
    "time_text_embed",
    "pos_embed",
    "norm_out",
    "proj_out",
]:

    module = getattr(transformer, name)

    module.to(GPU0)

pipe.vae.to(GPU0)
pipe.vae.enable_tiling()

# ==========================================================
# 10. DISTRIBUTE TRANSFORMER BLOCKS
# ==========================================================

def module_bytes(module):

    tensors = (
        list(module.parameters())
        + list(module.buffers())
    )

    return sum(
        t.numel() * t.element_size()
        for t in tensors
    )


block_devices = {}

used_gpu0 = 0
used_gpu1 = 0

blocks = (
    list(transformer.transformer_blocks)
    + list(transformer.single_transformer_blocks)
)

for block in blocks:

    size_bytes = module_bytes(block)

    if used_gpu0 + size_bytes <= GPU0_BUDGET:

        block.to(GPU0)
        block_devices[id(block)] = GPU0
        used_gpu0 += size_bytes

    elif used_gpu1 + size_bytes <= GPU1_BUDGET:

        block.to(GPU1)
        block_devices[id(block)] = GPU1
        used_gpu1 += size_bytes

    else:

        block_devices[id(block)] = CPU

for device in [GPU0, GPU1, CPU]:

    count = sum(
        d == device
        for d in block_devices.values()
    )

    print(f"{device}: {count} transformer blocks")

# ==========================================================
# 11. CUSTOM BLOCK OFFLOADING
# ==========================================================

def move_tensors(value, device):

    if isinstance(value, torch.Tensor):
        return value.to(device)

    if isinstance(value, list):
        return [
            move_tensors(v, device)
            for v in value
        ]

    if isinstance(value, tuple):
        return tuple(
            move_tensors(v, device)
            for v in value
        )

    if isinstance(value, dict):
        return {
            k: move_tensors(v, device)
            for k, v in value.items()
        }

    return value


def make_offloaded_forward(forward_function):

    def wrapped(**kwargs):

        block = kwargs["self"]

        home_device = block_devices[id(block)]

        # CPU blocks are executed temporarily on GPU 1
        streamed = home_device.type == "cpu"

        execution_device = (
            GPU1 if streamed else home_device
        )

        if streamed:
            block.to(execution_device)

        try:

            local_kwargs = {
                key: (
                    value
                    if key in ["self", "group_mask"]
                    else move_tensors(
                        value,
                        execution_device,
                    )
                )
                for key, value in kwargs.items()
            }

            result = forward_function(
                **local_kwargs
            )

            # Return hidden states to the primary GPU
            result = move_tensors(result, GPU0)

            return result

        finally:

            if streamed:
                block.to(CPU)

    return wrapped


offloaded_block = make_offloaded_forward(
    block_forward
)

offloaded_single_block = make_offloaded_forward(
    single_block_forward
)

# ==========================================================
# 12. PREPARE GENERATION
# ==========================================================

prompt_embeds = prompt_embeds.to(
    device=GPU0,
    dtype=DTYPE,
)

pooled_embeds = pooled_embeds.to(
    device=GPU0,
    dtype=DTYPE,
)

gc.collect()

torch.cuda.empty_cache()

print("Execution device:", pipe._execution_device)

assert pipe._execution_device == GPU0

for i in range(2):

    print(
        f"GPU {i} allocated:",
        round(
            torch.cuda.memory_allocated(i)
            / 1024**3,
            2,
        ),
        "GiB",
    )

setup_time = time.perf_counter() - start

print(f"Setup time: {setup_time:.2f} s")

# ==========================================================
# 13. MONITORING
# ==========================================================

step_start = None

def callback(pipe, step, timestep, kwargs):

    global step_start

    now = time.perf_counter()

    latents = kwargs["latents"]

    if not torch.isfinite(latents).all().item():
        raise RuntimeError(
            f"NaN or Inf detected at step {step + 1}"
        )

    elapsed = now - step_start

    print(
        f"Step {step + 1}/{args.steps} | "
        f"Time: {elapsed:.2f} s",
        flush=True,
    )

    for i in range(2):

        allocated = (
            torch.cuda.memory_allocated(i) / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved(i) / 1024**3
        )

        print(
            f"GPU {i} | "
            f"Allocated: {allocated:.2f} GiB | "
            f"Reserved: {reserved:.2f} GiB",
            flush=True,
        )

    step_start = time.perf_counter()

    return kwargs

# ==========================================================
# 14. RUN RIGIT
# ==========================================================

print("Starting RigIt generation...")

torch.manual_seed(SEED)

inference_start = time.perf_counter()

step_start = inference_start

with torch.no_grad():

    result = generate(
        pipeline=pipe,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_embeds,
        conditions=conditions,
        height=RESOLUTION,
        width=RESOLUTION,
        num_inference_steps=args.steps,
        guidance_scale=GUIDANCE,
        max_sequence_length=512,
        generator=torch.Generator(
            device=GPU0
        ).manual_seed(SEED),
        transformer_kwargs={
            "block_forward": offloaded_block,
            "single_block_forward": offloaded_single_block,
        },
        kv_cache=False,
        callback_on_step_end=callback,
    ).images[0]

inference_time = (
    time.perf_counter() - inference_start
)

# ==========================================================
# 15. SAVE RESULTS
# ==========================================================

output = OUTPUT_DIR / (
    f"generated_{args.steps}_steps.png"
)

result.save(output)

print("\n" + "=" * 60)
print("RIGIT GENERATION COMPLETED")
print("=" * 60)

print(f"Setup time: {setup_time:.2f} s")
print(f"Inference time: {inference_time:.2f} s")

for i in range(2):

    peak = (
        torch.cuda.max_memory_allocated(i)
        / 1024**3
    )

    print(
        f"GPU {i} peak VRAM: {peak:.2f} GiB"
    )

print("Output:", output)
