"""
频率分离磨皮 + 滤镜预设 — 算法验证

运行: python test_nodes.py
需要: pip install torch torchvision
"""

import torch
import sys
sys.path.insert(0, ".")

from __init__ import (
    freq_separate, linear_light, edge_map,
    smooth_low_frequency, clean_high_frequency,
    _ks, _gray,
)
from torchvision.transforms.functional import gaussian_blur


def test_roundtrip():
    """频率分离往返 = 完美还原"""
    print("=" * 50); print("1. 频率分离往返")
    B, C, H, W = 1, 3, 256, 256
    x = torch.linspace(0, 1, W).repeat(H, 1)
    base = x.unsqueeze(0).unsqueeze(0).repeat(B, C, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    tex = 0.02 * torch.sin(xx.float()*0.5) * torch.sin(yy.float()*0.5)
    tex = tex.unsqueeze(0).unsqueeze(0).repeat(B, C, 1, 1)
    orig = (base + tex).clamp(0, 1)
    low, high = freq_separate(orig, 10.0)
    recon = linear_light(low, high)
    err = (orig - recon).abs()
    assert err.max() < 0.01
    assert abs(high.mean() - 0.5) < 0.1
    print(f"  最大误差: {err.max():.8f}  ✅\n")


def test_linear():
    """线性光数学"""
    print("=" * 50); print("2. 线性光数学")
    for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r = linear_light(torch.tensor([[[[v]]]]), torch.tensor([[[[0.5]]]]))
        assert abs(r.item() - v) < 1e-6
    print("  ✅\n")


def test_edge():
    """边缘检测"""
    print("=" * 50); print("3. 边缘检测")
    img = torch.zeros(1, 3, 64, 64); img[:,:,:,32:] = 1.0
    e = edge_map(img)
    assert e[:,:,:,31:33].max() > 0.1
    assert e[:,:,:,10:20].mean() < 0.01
    print("  ✅\n")


def test_smooth_low():
    """低频平滑: 应有明显肤色均匀效果"""
    print("=" * 50); print("4. 低频肤色平滑")
    B, C, H, W = 1, 3, 128, 128
    skin = torch.ones(B, C, H, W) * 0.6
    skin[:, 0:1, 40:60, 40:60] += 0.2  # 红斑
    skin[:, 1:2, 70:90, 70:90] -= 0.1  # 暗沉
    skin = skin.clamp(0, 1) + 0.02 * torch.randn_like(skin)
    skin = skin.clamp(0, 1)

    low = gaussian_blur(skin, [_ks(6.0)]*2, [6.0, 6.0])
    smoothed = smooth_low_frequency(low, skin, strength=0.7, edge_protect=0.5)

    patch_before = low[0, 0, 40:60, 40:60].mean()
    patch_after = smoothed[0, 0, 40:60, 40:60].mean()
    assert patch_after < patch_before
    print(f"  红斑区 R 均值: {patch_before:.4f} → {patch_after:.4f} (减弱)")
    print(f"  ✅\n")


def test_clean_high():
    """高频清理: 瑕疵减弱但纹理保留"""
    print("=" * 50); print("5. 高频瑕疵清理")
    B, C, H, W = 1, 3, 64, 64
    high = torch.ones(B, C, H, W) * 0.5
    high[:, :, 30, 30] = 0.7  # 痘痘
    high[:, :, 45, 45] = 0.3  # 黑头
    cleaned = clean_high_frequency(high, cleanup=0.5, texture_keep=1.0)
    assert cleaned[0, 0, 30, 30] < 0.65
    assert cleaned[0, 0, 45, 45] > 0.35
    assert abs(cleaned[0, 0, 10, 10].item() - 0.5) < 0.01
    print(f"  痘痘 0.7→{cleaned[0,0,30,30]:.3f}, 黑头 0.3→{cleaned[0,0,45,45]:.3f}")
    print(f"  ✅\n")


def test_kernel():
    """核大小: 始终奇数且有限"""
    print("=" * 50); print("6. 核大小")
    for sig, exp in [(0.5,3),(1.0,5),(2.5,11),(5.0,21),(10.0,41),(30.0,101)]:
        ks = _ks(sig)
        assert ks == exp and ks % 2 == 1
    print("  ✅\n")


if __name__ == "__main__":
    print("\n🧪 频率分离磨皮 — 算法测试\n")
    test_roundtrip()
    test_linear()
    test_edge()
    test_smooth_low()
    test_clean_high()
    test_kernel()
    print("🎉 全部通过\n")
