# src/models/custom_qwen3vl.py

from typing import Optional, Union, Tuple, List

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from transformers import Qwen3VLForConditionalGeneration, Qwen3VLConfig
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast
from .tslanet import TSLANet


class CustomQwen3VLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    """
    This class is an enhancement of Qwen3VLForConditionalGeneration.
    It integrates three key innovations:
    1. Sequence-Time Embedding: Adds absolute timestamp information directly to visual tokens. [cite: 16, 111, 115, 125]
    2. Absolute-Time Tokens: Handled by a custom processor, this model is designed to receive 
       and understand these special tokens. [cite: 17, 112, 164]
    3. TSLANet for Feature Compression: Uses a TSLANet-inspired model to process and compress 
       the sequence of visual features, allowing for more frames to be processed efficiently. [cite: 18, 73]
    """
    def __init__(self, config: Qwen3VLConfig):
        super().__init__(config)
        
        # --- Innovation 3: TSLANet Feature Compressor ---
        vision_hidden_size = config.vision_config.out_hidden_size
        self.tslanet_compressor = TSLANet(
            input_dim=vision_hidden_size,
            num_layers=2,
            compression_ratio=4
        )
        
        # --- Innovation 1: Sequence-Time Embedding ---
        max_video_seconds = 3600
        self.absolute_time_embed = nn.Embedding(max_video_seconds, vision_hidden_size)
        
        # IMPORTANT: Initialize time embedding weights to zero as suggested by VTG-LLM paper [cite: 129]
        nn.init.zeros_(self.absolute_time_embed.weight)

        # Buffer to store which timestamps were seen during training for test-time interpolation 
        self.register_buffer('trained_timestamps', torch.zeros(max_video_seconds, dtype=torch.bool))


    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        frame_timestamps: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, Qwen3VLCausalLMOutputWithPast]:
        
        # During training, update the buffer of seen timestamps
        if self.training and frame_timestamps is not None:
            unique_timestamps = torch.unique(frame_timestamps.flatten())
            valid_timestamps = unique_timestamps[unique_timestamps < self.absolute_time_embed.num_embeddings]
            self.trained_timestamps[valid_timestamps] = True
        
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.model.language_model.embed_tokens(input_ids)

        image_embeds = None
        if pixel_values is not None:
            # Use torch.no_grad() for the vision encoder if you want to freeze it during fine-tuning
            with torch.no_grad():
                raw_image_embeds_tuple, _ = self.model.get_image_features(pixel_values, image_grid_thw)
            
            image_embeds = torch.cat(raw_image_embeds_tuple, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            
            # --- Innovation 1: Sequence-Time Embedding (BEFORE TSLANet compression) ---
            # This block will run if `frame_timestamps` are provided (e.g., during inference/eval),
            # but will be skipped during training if your dataset doesn't provide it.
            if frame_timestamps is not None:
                clamped_timestamps = frame_timestamps.clamp(max=self.absolute_time_embed.num_embeddings - 1)
                
                # Get the base time embeddings
                time_embeddings_flat = self.absolute_time_embed(clamped_timestamps.flatten())
                time_embeddings = time_embeddings_flat.view(*clamped_timestamps.shape, -1)
                
                # --- Test-Time Interpolation Logic (from your code) ---
                if not self.training:
                    trained_indices = self.trained_timestamps.nonzero(as_tuple=True)[0]
                    
                    if len(trained_indices) > 1:
                        # Iterate over each item in the batch
                        for b_idx in range(clamped_timestamps.shape[0]):
                            for i, t in enumerate(clamped_timestamps[b_idx]):
                                if not self.trained_timestamps[t]:
                                    right_indices = trained_indices[trained_indices > t]
                                    t_r = right_indices[0] if len(right_indices) > 0 else trained_indices[-1]

                                    left_indices = trained_indices[trained_indices < t]
                                    t_l = left_indices[-1] if len(left_indices) > 0 else trained_indices[0]
                                    
                                    if t_l == t_r:
                                        interpolated_embed = self.absolute_time_embed(t_l)
                                    else:
                                        # Apply linear interpolation as in VTG-LLM paper [cite: 147, 148, 149, 150, 151]
                                        weight_r = (t - t_l).float() / (t_r - t_l).float()
                                        weight_l = 1 - weight_r
                                        
                                        embed_l = self.absolute_time_embed(t_l)
                                        embed_r = self.absolute_time_embed(t_r)
                                        
                                        interpolated_embed = weight_l * embed_l + weight_r * embed_r
                                    
                                    time_embeddings[b_idx, i] = interpolated_embed

                # Expand time embeddings to match the number of patches per frame
                patches_per_frame = (image_grid_thw[:, 1] * image_grid_thw[:, 2] // (self.model.visual.spatial_merge_size ** 2)).long()
                
                # Reshape time_embeddings to match patches_per_frame structure if needed
                # Assuming one-to-one mapping from frame_timestamps to image_grid_thw entries
                expanded_time_embeddings = torch.repeat_interleave(time_embeddings.view(-1, time_embeddings.shape[-1]), patches_per_frame.view(-1), dim=0)
                
                image_embeds = image_embeds + expanded_time_embeddings
            
            # --- Innovation 3: TSLANet Feature Compression (AFTER time embedding) ---
            # Store original sequence length for later use
            original_seq_len = image_embeds.shape[0]
            
            image_embeds = image_embeds.unsqueeze(0)
            processed_image_embeds = self.tslanet_compressor(image_embeds)
            image_embeds = processed_image_embeds.squeeze(0)
            
            # Update image_grid_thw to match the compressed sequence length
            # Calculate the new sequence length after TSLANet compression
            compression_ratio = self.tslanet_compressor.compression_ratio
            new_seq_len = original_seq_len // compression_ratio
            if original_seq_len % compression_ratio != 0:
                new_seq_len += 1
            
            # Update image_grid_thw to reflect the compressed sequence
            batch_size = image_grid_thw.shape[0]
            new_image_grid_thw = torch.zeros(batch_size, 3, dtype=image_grid_thw.dtype, device=image_grid_thw.device)
            
            # Calculate new grid dimensions
            for i in range(batch_size):
                # Get original dimensions
                t, h, w = image_grid_thw[i]
                # Calculate new temporal dimension after compression
                new_t = new_seq_len
                # Keep spatial dimensions the same
                new_image_grid_thw[i] = torch.tensor([new_t, h, w], dtype=image_grid_thw.dtype, device=image_grid_thw.device)
            
            # Update the image_grid_thw parameter for subsequent processing
            image_grid_thw = new_image_grid_thw

            # Merge visual features into text embeddings
            image_mask, _ = self.model.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # Pass combined embeddings to the language model
        outputs = self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.text_config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )