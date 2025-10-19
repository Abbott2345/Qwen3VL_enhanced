# inference.py

import argparse
import torch
import cv2
import numpy as np

from src.models import CustomQwen3VLForConditionalGeneration
from src.data_utils import VQwen3VLProcessor_from_pretrained

def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Model and Processor
    print(f"Loading model and processor from {args.model_checkpoint_path}...")
    processor = VQwen3VLProcessor_from_pretrained(args.model_checkpoint_path)
    model = CustomQwen3VLForConditionalGeneration.from_pretrained(
        args.model_checkpoint_path,
        torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    # 2. Load and Preprocess Video
    print(f"Loading video: {args.video_path}")
    cap = cv2.VideoCapture(args.video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames == 0 or fps == 0:
        raise ValueError("Could not read video properties.")
        
    frame_indices = np.linspace(0, total_frames - 1, args.num_frames, dtype=int)
    
    sampled_frames = []
    for i in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            sampled_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            if sampled_frames:
                sampled_frames.append(sampled_frames[-1])
    cap.release()
    
    timestamps = torch.tensor(frame_indices / fps, dtype=torch.long).unsqueeze(0)

    # 3. Prepare Inputs for the Model
    # The processor expects batch format, so we wrap inputs in lists
    inputs = processor(
        text=[args.prompt],
        images=[sampled_frames],
        padding=True,
        return_tensors='pt'
    )
    inputs['frame_timestamps'] = timestamps

    # Move all inputs to the correct device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 4. Generate Response
    print("\n--- Generating Response ---")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    
    # 5. Decode and Print Output
    # The generated IDs include the input prompt, so we can decode the full sequence
    response = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"\nPrompt: {args.prompt}")
    print(f"\nModel Response:\n{response}")
    print("\n---------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a custom Qwen3-VL model.")
    parser.add_argument("--model_checkpoint_path", type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument("--video_path", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for the model.")
    parser.add_argument("--num_frames", type=int, default=96, help="Number of frames to sample from the video.")
    
    args = parser.parse_args()
    run_inference(args)