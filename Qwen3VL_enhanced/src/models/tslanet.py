# src/models/tslanet.py

import torch
import torch.nn as nn

class AdaptiveSpectralBlock(nn.Module):
    """
    Adaptive Spectral Block as described in the TSLANet paper.
    It performs processing in the frequency domain to capture both
    long-term and short-term dependencies and adaptively removes noise.
    [cite_start][cite: 411, 455, 535, 549]
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

        # [cite_start]Learnable filters for global and local frequency information [cite: 575]
        self.global_filter = nn.Parameter(torch.empty(1, hidden_size, 1))
        self.local_filter = nn.Parameter(torch.empty(1, hidden_size, 1))
        nn.init.xavier_uniform_(self.global_filter)
        nn.init.xavier_uniform_(self.local_filter)

        # [cite_start]Trainable threshold for adaptive noise removal [cite: 564, 565]
        self.adaptive_threshold = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # x shape: (batch_size, seq_len, hidden_size)
        
        # Move to frequency domain using FFT
        # We process along the sequence length dimension (dim=1)
        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')
        
        # [cite_start]Calculate power spectrum to identify dominant frequencies [cite: 563]
        power_spectrum = x_fft.abs() ** 2
        
        # [cite_start]Adaptive noise filtering [cite: 558, 569]
        # Create a mask based on the learnable threshold
        threshold_val = torch.quantile(power_spectrum, self.adaptive_threshold.clamp(0, 1))
        mask = (power_spectrum > threshold_val).float()
        
        x_fft_filtered = x_fft * mask.unsqueeze(-1) # Add channel dim for broadcasting
        
        # [cite_start]Apply learnable filters in frequency domain [cite: 577, 578]
        # [cite_start]This is equivalent to circular convolution in time domain [cite: 581]
        x_global_filtered = x_fft * self.global_filter
        x_local_filtered = x_fft_filtered * self.local_filter
        
        # [cite_start]Integrate features [cite: 580]
        x_integrated_fft = x_global_filtered + x_local_filtered
        
        # Return to time domain using IFFT
        x_out = torch.fft.irfft(x_integrated_fft, n=x.size(1), dim=1, norm='ortho')
        
        return x_out


class InteractiveConvBlock(nn.Module):
    """
    Interactive Convolutional Block as described in the TSLANet paper.
    Uses parallel convolutions with different kernel sizes to capture features
    at different scales and encourages interaction between them.
    [cite_start][cite: 412, 590, 591]
    """
    def __init__(self, in_channels, out_channels, kernel_size1=3, kernel_size2=5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size1, padding='same')
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size2, padding='same')
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.gelu = nn.GELU()

    def forward(self, x):
        # x shape: (batch_size, seq_len, hidden_size)
        # Conv1d expects (batch_size, hidden_size, seq_len)
        x = x.permute(0, 2, 1)

        # [cite_start]Parallel convolutions [cite: 591]
        a1 = self.gelu(self.conv1(x))
        a2 = self.gelu(self.conv2(x))
        
        # [cite_start]Additive interaction and final convolution [cite: 604, 605]
        out = self.conv3(a1 + a2)
        
        # Permute back to (batch_size, seq_len, hidden_size)
        return out.permute(0, 2, 1)

class TSLANetLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.spectral_block = AdaptiveSpectralBlock(hidden_size)
        self.conv_block = InteractiveConvBlock(hidden_size, hidden_size)

    def forward(self, x):
        # Apply spectral block with residual connection
        x = x + self.spectral_block(self.norm1(x))
        # Apply conv block with residual connection
        x = x + self.conv_block(self.norm2(x))
        return x

class TSLANet(nn.Module):
    """
    A lightweight network for processing time series data, inspired by TSLANet.
    It's used here to process a sequence of video frame features.
    """
    def __init__(self, input_dim, num_layers=2, compression_ratio=4):
        super().__init__()
        self.input_dim = input_dim
        self.layers = nn.ModuleList([TSLANetLayer(input_dim) for _ in range(num_layers)])
        
        # A simple linear layer for token compression/aggregation after feature extraction.
        # It compresses the sequence length by a given ratio.
        self.compressor = nn.Linear(input_dim * compression_ratio, input_dim)
        self.compression_ratio = compression_ratio

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_dim)
        Returns:
            torch.Tensor: Processed tensor of shape (batch_size, new_seq_len, input_dim)
        """
        # Feature extraction through TSLANet layers
        for layer in self.layers:
            x = layer(x)
        
        # Compression step
        batch_size, seq_len, dim = x.shape
        
        # Ensure sequence length is divisible by the ratio
        if seq_len % self.compression_ratio != 0:
            pad_len = self.compression_ratio - (seq_len % self.compression_ratio)
            x = nn.functional.pad(x, (0, 0, 0, pad_len))
            seq_len = x.shape[1]

        x = x.reshape(batch_size, seq_len // self.compression_ratio, dim * self.compression_ratio)
        x = self.compressor(x)
        
        return x