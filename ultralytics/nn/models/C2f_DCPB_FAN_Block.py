
# =================================================================================
# START: 新增原创模块 FAN_Block 和 C2f_DCPB
# =================================================================================
import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d

# 首先需要确保你已安装了包含DCN的torchvision
# pip install torchvision

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        out = identity * a_w * a_h
        return out

class FAN_Block(nn.Module):
    """
    [CORRECTED & STABILIZED] Fine-grained Adaptive Nexus Block v2.
    This version replaces the potentially unstable DeformableConv2d with a multi-branch
    large-kernel design to stably capture irregular features, while retaining the highly
    effective Coordinate Attention mechanism.
    """
    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        c_ = int(c1 * e) # hidden channels for the bottleneck
        self.cv1 = Conv(c1, c_, 1, 1) # Pointwise bottleneck

        # --- 核心修正代码开始 ---
        # 移除了 DCN，替换为并行的深度可分离卷积，用不同核大小捕捉特征
        
        # 分支1: 3x3 标准深度卷积，捕捉局部细节
        self.dw_conv_small = Conv(c_, c_ // 2, 3, 1, p=1, g=c_ // 2)

        # 分支2: 7x7 大核深度卷积，捕捉大范围的不规则形状和上下文
        self.dw_conv_large = Conv(c_, c_ // 2, 7, 1, p=3, g=c_ // 2)

        # --- 核心修正代码结束 ---
        
        # Fusion and Attention
        # 融合层保持不变，但输入现在是两个分支的结果
        self.fusion = Conv(c_, c_, 1, 1) 
        self.coord_att = CoordAtt(c_, c_) # 继续使用效果出色的坐标注意力
        
        # Final pointwise projection
        self.cv2 = Conv(c_, c2, 1, 1) 
        
        self.add = (c1 == c2)

    def forward(self, x):
        residual = x
        x_bottleneck = self.cv1(x)
        
        # 获取并行分支的输出
        x_small_kernel = self.dw_conv_small(x_bottleneck)
        x_large_kernel = self.dw_conv_large(x_bottleneck)

        # 融合 -> 注意力 -> 输出
        x_fused = self.fusion(torch.cat([x_small_kernel, x_large_kernel], dim=1))
        x_att = self.coord_att(x_fused)
        x_out = self.cv2(x_att)
        
        return residual + x_out if self.add else x_out
    
# =================================================================================
# START: 修正后的原创模块 C2f_DCPB
# =================================================================================

# DCPB 内部辅助类
class DilatedDWConv(nn.Module):
    """
    一个自包含的扩张深度可分离卷积块，以完全模拟带有扩张功能的Conv模块。
    这解决了原始Conv模块不支持dilation参数的问题。
    """
    def __init__(self, c1, c2, k, s, p, d, g):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DCPB(nn.Module):
    """
    [CORRECTED] Dilated Context Pyramid Bottleneck (DCPB).
    Captures multi-scale contextual information efficiently using parallel
    depthwise convolutions with different dilation rates. This version manually
    constructs dilated convolutions to be compatible with the framework.
    """
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1) # 1x1瓶颈，继续使用方便的Conv模块
        
        # 定义每个分支的通道数
        branch_channels = c_ // 4
        
        # --- 核心修正代码开始 ---
        # 我们在这里不再使用不支持 'd' 参数的 Conv(...)
        # 而是直接使用我们上面定义的DilatedDWConv，或者直接用 nn.Sequential
        
        # 分支1: 扩张率为1 (等同于标准卷积)
        self.d_conv1 = Conv(c_, branch_channels, 3, 1, p=1, g=branch_channels) 
        
        # 分支2: 扩张率为2
        self.d_conv2 = DilatedDWConv(c_, branch_channels, k=3, s=1, p=2, d=2, g=branch_channels)
        
        # 分支3: 扩张率为3
        self.d_conv3 = DilatedDWConv(c_, branch_channels, k=3, s=1, p=3, d=3, g=branch_channels)

        # 分支4: 直连分支
        self.identity_branch = Conv(c_, branch_channels, 1, 1)
        
        # --- 核心修正代码结束 ---

        # 融合层
        self.cv2 = Conv(c_, c2, 1, 1) # 将4个分支的结果融合
        self.add = shortcut and c1 == c2

    def forward(self, x):
        residual = x
        x_hidden = self.cv1(x) # 经过1x1瓶颈层
        
        # 将瓶颈后的特征并行送入4个分支
        y1 = self.d_conv1(x_hidden)
        y2 = self.d_conv2(x_hidden)
        y3 = self.d_conv3(x_hidden)
        y4 = self.identity_branch(x_hidden)
        
        fused = torch.cat([y1, y2, y3, y4], dim=1)
        
        output = self.cv2(fused)
        
        return residual + output if self.add else output

class C2f_DCPB(nn.Module):
    """C2f structure with the [CORRECTED] Dilated Context Pyramid Bottleneck (DCPB)."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(DCPB(self.c, self.c, shortcut, g, e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
# =================================================================================
# END: 修正后的原创模块
# =================================================================================