"""
Improved U-Net Model for Brain Tumor Segmentation
With BatchNormalization, Dropout, and enhanced architecture to reduce false positives
"""

import torch
import torch.nn as nn
from collections import OrderedDict


class ConvBlock(nn.Module):
    """Enhanced Convolutional Block with BatchNorm and Dropout"""
    
    def __init__(self, in_channels, out_channels, dropout_rate=0.2, kernel_size=3, padding=1):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            dropout_rate: Dropout rate for regularization
            kernel_size: Size of convolutional kernel
            padding: Padding for convolution
        """
        super(ConvBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                               padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout2d(p=dropout_rate)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, 
                               padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout2d(p=dropout_rate)
    
    def forward(self, x):
        """Forward pass"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        return x


class UpConvBlock(nn.Module):
    """Upsampling Block with Deconvolution"""
    
    def __init__(self, in_channels, out_channels, dropout_rate=0.2):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            dropout_rate: Dropout rate
        """
        super(UpConvBlock, self).__init__()
        
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout_rate)
    
    def forward(self, x):
        """Forward pass"""
        x = self.up(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class ImprovedUNet(nn.Module):
    """
    Improved U-Net for Brain Tumor Segmentation
    - Batch Normalization in all layers
    - Dropout for regularization
    - Enhanced architecture with more feature maps
    - Global Average Pooling option
    """
    
    def __init__(self, in_channels=3, out_channels=1, init_features=32, 
                 dropout_rate=0.2, use_gap=False):
        """
        Args:
            in_channels: Number of input channels (3 for RGB)
            out_channels: Number of output channels (1 for binary segmentation)
            init_features: Initial number of feature maps
            dropout_rate: Dropout rate for all layers
            use_gap: Whether to use GlobalAveragePooling before final layer
        """
        super(ImprovedUNet, self).__init__()
        
        self.use_gap = use_gap
        self.init_features = init_features
        
        # ============== ENCODER (Downsampling) ==============
        
        # Encoder Block 1: 224x224 -> 112x112
        self.enc1 = ConvBlock(in_channels, init_features, dropout_rate)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder Block 2: 112x112 -> 56x56
        self.enc2 = ConvBlock(init_features, init_features * 2, dropout_rate)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder Block 3: 56x56 -> 28x28
        self.enc3 = ConvBlock(init_features * 2, init_features * 4, dropout_rate)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder Block 4: 28x28 -> 14x14
        self.enc4 = ConvBlock(init_features * 4, init_features * 8, dropout_rate)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============== BOTTLENECK ==============
        
        # Bottleneck: 14x14
        self.bottleneck = ConvBlock(init_features * 8, init_features * 16, dropout_rate)
        
        # ============== DECODER (Upsampling) ==============
        
        # Decoder Block 4: 14x14 -> 28x28
        self.up4 = UpConvBlock(init_features * 16, init_features * 8, dropout_rate)
        self.dec4 = ConvBlock(init_features * 16, init_features * 8, dropout_rate)
        
        # Decoder Block 3: 28x28 -> 56x56
        self.up3 = UpConvBlock(init_features * 8, init_features * 4, dropout_rate)
        self.dec3 = ConvBlock(init_features * 8, init_features * 4, dropout_rate)
        
        # Decoder Block 2: 56x56 -> 112x112
        self.up2 = UpConvBlock(init_features * 4, init_features * 2, dropout_rate)
        self.dec2 = ConvBlock(init_features * 4, init_features * 2, dropout_rate)
        
        # Decoder Block 1: 112x112 -> 224x224
        self.up1 = UpConvBlock(init_features * 2, init_features, dropout_rate)
        self.dec1 = ConvBlock(init_features * 2, init_features, dropout_rate)
        
        # ============== FINAL OUTPUT ==============
        
        if self.use_gap:
            # Global Average Pooling + FC layer (reduces false positives)
            self.gap = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(init_features * 1, out_channels)
        else:
            # Standard 1x1 convolution
            self.final_conv = nn.Conv2d(init_features, out_channels, kernel_size=1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights with He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Output tensor of shape (batch, out_channels, height, width)
        """
        
        # ============== ENCODER ==============
        enc1 = self.enc1(x)  # 224x224
        x = self.pool1(enc1)  # 112x112
        
        enc2 = self.enc2(x)  # 112x112
        x = self.pool2(enc2)  # 56x56
        
        enc3 = self.enc3(x)  # 56x56
        x = self.pool3(enc3)  # 28x28
        
        enc4 = self.enc4(x)  # 28x28
        x = self.pool4(enc4)  # 14x14
        
        # ============== BOTTLENECK ==============
        x = self.bottleneck(x)  # 14x14
        
        # ============== DECODER with Skip Connections ==============
        
        # Decoder 4
        x = self.up4(x)  # 28x28
        x = torch.cat([x, enc4], dim=1)  # Skip connection
        x = self.dec4(x)
        
        # Decoder 3
        x = self.up3(x)  # 56x56
        x = torch.cat([x, enc3], dim=1)  # Skip connection
        x = self.dec3(x)
        
        # Decoder 2
        x = self.up2(x)  # 112x112
        x = torch.cat([x, enc2], dim=1)  # Skip connection
        x = self.dec2(x)
        
        # Decoder 1
        x = self.up1(x)  # 224x224
        x = torch.cat([x, enc1], dim=1)  # Skip connection
        x = self.dec1(x)
        
        # ============== FINAL OUTPUT ==============
        if self.use_gap:
            x = self.gap(x)  # Global average pooling
            x = x.view(x.size(0), -1)  # Flatten
            x = self.fc(x)  # Fully connected layer
            x = x.unsqueeze(-1).unsqueeze(-1)  # Reshape back to (B, 1, 1, 1)
            # Interpolate to original size if needed
            x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        else:
            x = self.final_conv(x)
        
        return x


class BinaryClassifierUNet(nn.Module):
    """
    U-Net variant that outputs probability for binary classification
    Better for distinguishing tumor vs normal (reduces false positives)
    """
    
    def __init__(self, in_channels=3, init_features=32, dropout_rate=0.2):
        """
        Args:
            in_channels: Number of input channels
            init_features: Initial number of feature maps
            dropout_rate: Dropout rate
        """
        super(BinaryClassifierUNet, self).__init__()
        
        self.init_features = init_features
        
        # ============== ENCODER ==============
        self.enc1 = ConvBlock(in_channels, init_features, dropout_rate)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = ConvBlock(init_features, init_features * 2, dropout_rate)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = ConvBlock(init_features * 2, init_features * 4, dropout_rate)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc4 = ConvBlock(init_features * 4, init_features * 8, dropout_rate)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============== BOTTLENECK ==============
        self.bottleneck = ConvBlock(init_features * 8, init_features * 16, dropout_rate)
        
        # ============== GLOBAL CONTEXT ==============
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gcp = nn.AdaptiveMaxPool2d((1, 1))
        
        # Classification head
        self.classify = nn.Sequential(
            nn.Linear(init_features * 16 * 2, init_features * 4),
            nn.BatchNorm1d(init_features * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(init_features * 4, 1),
            nn.Sigmoid()  # Binary classification
        )
        
        # ============== DECODER (Segmentation) ==============
        self.up4 = UpConvBlock(init_features * 16, init_features * 8, dropout_rate)
        self.dec4 = ConvBlock(init_features * 16, init_features * 8, dropout_rate)
        
        self.up3 = UpConvBlock(init_features * 8, init_features * 4, dropout_rate)
        self.dec3 = ConvBlock(init_features * 8, init_features * 4, dropout_rate)
        
        self.up2 = UpConvBlock(init_features * 4, init_features * 2, dropout_rate)
        self.dec2 = ConvBlock(init_features * 4, init_features * 2, dropout_rate)
        
        self.up1 = UpConvBlock(init_features * 2, init_features, dropout_rate)
        self.dec1 = ConvBlock(init_features * 2, init_features, dropout_rate)
        
        # Segmentation output
        self.final_conv = nn.Conv2d(init_features, 1, kernel_size=1)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass - returns both classification and segmentation outputs
        
        Returns:
            seg_output: Segmentation mask
            class_output: Binary classification probability
        """
        batch_size = x.size(0)
        
        # ============== ENCODER ==============
        enc1 = self.enc1(x)
        x = self.pool1(enc1)
        
        enc2 = self.enc2(x)
        x = self.pool2(enc2)
        
        enc3 = self.enc3(x)
        x = self.pool3(enc3)
        
        enc4 = self.enc4(x)
        x = self.pool4(enc4)
        
        # ============== BOTTLENECK ==============
        x = self.bottleneck(x)  # (B, 512, 14, 14)
        
        # ============== CLASSIFICATION HEAD ==============
        gap_feat = self.gap(x)  # (B, 512, 1, 1)
        gcp_feat = self.gcp(x)  # (B, 512, 1, 1)
        combined = torch.cat([gap_feat, gcp_feat], dim=1)  # (B, 1024, 1, 1)
        combined = combined.view(batch_size, -1)  # (B, 1024)
        class_output = self.classify(combined)  # (B, 1)
        
        # ============== DECODER ==============
        x = self.up4(x)
        x = torch.cat([x, enc4], dim=1)
        x = self.dec4(x)
        
        x = self.up3(x)
        x = torch.cat([x, enc3], dim=1)
        x = self.dec3(x)
        
        x = self.up2(x)
        x = torch.cat([x, enc2], dim=1)
        x = self.dec2(x)
        
        x = self.up1(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.dec1(x)
        
        seg_output = self.final_conv(x)
        
        return seg_output, class_output
