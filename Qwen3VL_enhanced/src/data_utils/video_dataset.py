import json
import os
import glob
from typing import Dict, List

import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from transformers.processing_utils import ProcessorMixin
import logging

logger = logging.getLogger(__name__)

# VideoInstructionDataset class 保持不变，这里省略以保持简洁
class VideoInstructionDataset(Dataset):
    def __init__(self, data_root_dir: str, annotation_files: List[str], num_frames: int = 96, output_dir: str = "."):
        self.data_root_dir = data_root_dir
        self.num_frames = num_frames
        self.report_dir = output_dir
        self.annotations = self._load_and_flatten_annotations(annotation_files)
        
        if not self.annotations:
            raise ValueError(f"No valid annotations found in the specified files: {annotation_files}.")

    def _load_and_flatten_annotations(self, files: List[str]) -> List[Dict]:
        all_samples = []
        missing_videos = []
        
        logger.info(f"Attempting to load data from the following annotation files: {files}")

        for file_path in files:
            if not os.path.exists(file_path):
                logger.warning(f"Specified annotation file not found: {file_path}. Skipping.")
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    for item in data:
                        video_relative_path = item['video']
                        video_full_path = os.path.join(self.data_root_dir, video_relative_path)

                        if not os.path.exists(video_full_path):
                            missing_videos.append(video_full_path)
                            continue
                            
                        qa_pairs = item.get('QA', [])
                        
                        for qa in qa_pairs:
                            full_text = f"Question: {qa['q']}\nAnswer: {qa['a']}"
                            sample = {
                                'video_full_path': video_full_path,
                                'text': full_text
                            }
                            all_samples.append(sample)
            except Exception as e:
                logger.warning(f"Could not process annotation file {file_path}. Error: {e}")
        
        if missing_videos:
            unique_missing_videos = sorted(list(set(missing_videos)))
            report_path = os.path.join(self.report_dir, "missing_videos_report.txt")
            
            logger.warning("="*60)
            logger.warning("!! DATASET INTEGRITY WARNING !!")
            logger.warning(f"Found {len(unique_missing_videos)} unique missing video file(s).")
            logger.warning(f"A detailed list has been saved to: {report_path}")
            logger.warning("="*60)
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"Total unique missing videos found: {len(unique_missing_videos)}\n")
                f.write("These videos are referenced in the annotation files but do not exist at the expected paths.\n\n")
                for path in unique_missing_videos:
                    f.write(f"{path}\n")
        else:
            logger.info("Dataset integrity check passed. No missing videos found.")
                
        logger.info(f"Loaded a total of {len(all_samples)} valid instruction samples from {len(files)} files.")
        return all_samples

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Dict:
        ann = self.annotations[idx]
        video_full_path = ann['video_full_path']
            
        try:
            cap = cv2.VideoCapture(video_full_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                logger.warning(f"Could not read video properties for {video_full_path}, skipping.")
                return self.__getitem__((idx + 1) % len(self))

            frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
            
            sampled_frames = []
            for i in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    sampled_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                elif sampled_frames:
                    sampled_frames.append(sampled_frames[-1])
            
            cap.release()

            if not sampled_frames:
                 logger.warning(f"Failed to read any frames from {video_full_path}, skipping.")
                 return self.__getitem__((idx + 1) % len(self))
            
            return {
                "frames": sampled_frames, # List of NumPy arrays (H, W, C)
                "text": ann['text'],
            }
        except Exception as e:
            logger.error(f"Error processing video {video_full_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))


class DataCollatorForVideo:
    """
    MODIFIED: This data collator now processes each video in the batch individually
    and calls the tokenizer and video_processor separately to ensure correct behavior.
    """
    def __init__(self, processor: ProcessorMixin):
        self.processor = processor

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        features = [f for f in features if f is not None]
        if not features:
            return {}

        # --- THE FINAL FIX: Process each component of each sample separately ---
        # First, process all texts in one batch call to the tokenizer
        texts = [f['text'] for f in features]
        text_inputs = self.processor.tokenizer(
            texts,
            padding='longest',
            return_tensors='pt'
        )

        # Then, process each video individually to handle different resolutions
        video_inputs_list = []
        for feature in features:
            frames = feature['frames']
            # The video processor expects a list of videos, even if it's just one.
            # It also expects the input to be a list of numpy arrays or a single numpy array.
            video_input = self.processor.video_processor(
                videos=[np.array(frames)],
                return_tensors="pt"
            )
            video_inputs_list.append(video_input)
        
        # Manually collate the results from the individual video processing calls
        # We assume pixel_values_videos is the key, as returned by the video processor
        batch_pixel_values = torch.cat([vi['pixel_values_videos'] for vi in video_inputs_list])
        
        # Fix: image_grid_thw should be [batch_size, 3] not [num_frames, 3]
        # Each video should have one grid_thw entry representing the total dimensions
        batch_image_grid_thw = []
        for vi in video_inputs_list:
            # Get the grid dimensions for this video
            video_grid_thw = vi['video_grid_thw']
            # Sum up the temporal dimension to get total frames
            total_frames = video_grid_thw[:, 0].sum().item()
            # Get spatial dimensions (should be the same for all frames)
            h, w = video_grid_thw[0, 1], video_grid_thw[0, 2]
            # Create a single entry for this video
            batch_image_grid_thw.append(torch.tensor([total_frames, h, w]))
        
        batch_image_grid_thw = torch.stack(batch_image_grid_thw)
        # --- END OF FIX ---

        # Combine into the final batch dictionary
        inputs = {
            'input_ids': text_inputs.input_ids,
            'attention_mask': text_inputs.attention_mask,
            'pixel_values': batch_pixel_values,
            'image_grid_thw': batch_image_grid_thw
        }

        # Create labels for loss calculation
        labels = inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        
        return inputs