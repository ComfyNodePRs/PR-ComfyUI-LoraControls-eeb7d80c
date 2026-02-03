# ComfyUI-LoraControls/__init__.py
# This file registers external node scripts

# Import the node classes from the separate scripts
from .LoraKeyframes import LoraKeyframes
from .LoRAStepRange import LoRAStepRange

# Register the nodes
NODE_CLASS_MAPPINGS = {
    "LoraKeyframes": LoraKeyframes,
    "LoRAStepRange": LoRAStepRange
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraKeyframes": "LoRA Keyframes 📊",
    "LoRAStepRange": "LoRA Step Range"
}
