import torch
import torch.nn as nn
class DualConv(nn.Module):
    def __init__(self, in_channels, out_channels, k=3, stride=1, g=4):
        super(DualConv, self).__init__()
        # 新增：打印当前DualConv的参数，排查不匹配问题
        print(f"[DualConv] in_channels={in_channels}, out_channels={out_channels}, groups={g}")
        # 检查是否整除，提前报错并提示
        if out_channels % g != 0:
            raise ValueError(f"out_channels={out_channels} 不能被 groups={g} 整除！请修正参数。")
        # 后续卷积层定义不变
        self.gc = nn.Conv2d(
            in_channels, out_channels, 
            kernel_size=k, 
            stride=stride, 
            padding=k//2, 
            groups=g, 
            bias=False
        )
        self.pwc = nn.Conv2d(
            in_channels, out_channels, 
            kernel_size=1, 
            stride=stride, 
            bias=False
        )