"""
ComfyUI BB 频率分离磨皮 + 写真预设 + 写真调色
=============================================
三个节点串联: 磨皮 -> 预设(选风格) -> 调色(精调)

BB 频率分离磨皮   — 高低频原理, 5参数
BB 写真预设       — 13款风格, 1个强度滑块, 快速出片
BB 写真调色       — 19个参数全手动, 对标LR面板
"""

# ============================================================
# NVIDIA cuDNN Conv3D memory bug workaround
# cuDNN 会为 conv3d 分配巨大的内部工作空间(有时是实际需求的10倍+)
# 这在 ComfyUI Video/AnimateDiff 等 3D 卷积场景极易触发 OOM
# ============================================================
import os

# 方案: 限制 cuDNN convolution workspace 上限 (单位: bytes)
# 默认无限制 → cuDNN 可能分配几十 GB 做 algo search，
# 这里限制为 1GB，足够常规 algo 选择且不会 OOM。
_cudnn_limit = os.environ.get("CUDNN_CONV_WORKSPACE_LIMIT")
if _cudnn_limit is None:
    os.environ["CUDNN_CONV_WORKSPACE_LIMIT"] = str(1024 * 1024 * 1024)  # 1 GB

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
import urllib.request
import urllib.parse
import urllib.error
import json
import ssl
from pathlib import Path as _Path
from pathlib import Path as _Path

# 如果 1GB 限制仍然 OOM，取消下面这行的注释来完全禁用 cuDNN：
# torch.backends.cudnn.enabled = False

# 同时建议在 CUDA 设备上关闭 benchmark 模式以避免额外显存分配
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False

# ============================================================
# 基础工具
# ============================================================

def _ks(sigma):
    ks = int(sigma * 4 + 1)
    if ks % 2 == 0: ks += 1
    return min(ks, 101)

def _gray(img):
    if img.shape[1] == 1: return img
    return 0.299*img[:,0:1] + 0.587*img[:,1:2] + 0.114*img[:,2:3]

def edge_map(img):
    gray = _gray(img)
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32,device=img.device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],dtype=torch.float32,device=img.device).view(1,1,3,3)
    e = torch.sqrt(F.conv2d(gray,kx,padding=1)**2 + F.conv2d(gray,ky,padding=1)**2 + 1e-8)
    return e / (e.amax(dim=(2,3),keepdim=True) + 1e-8)

# ============================================================
# 频率分离
# ============================================================

def linear_light(low, high):
    return torch.where(high > 0.5,
        low + 2.0*(high-0.5), low + 2.0*high - 1.0).clamp(0,1)

def freq_separate(img, sigma):
    ks = _ks(sigma)
    low = gaussian_blur(img, [ks,ks], [sigma,sigma])
    high = ((img-low)/2.0 + 0.5).clamp(0,1)
    return low, high

def smooth_low_frequency(low, original, strength, edge_protect):
    if strength <= 0: return low
    B,C,H,W = low.shape
    ks1=_ks(5.0); blur1=gaussian_blur(low,[ks1,ks1],[5.0,5.0])
    stage1=low*(1-strength*0.5)+blur1*strength*0.5
    ks2=_ks(15.0); blur2=gaussian_blur(stage1,[ks2,ks2],[15.0,15.0])
    stage2=stage1*(1-strength*0.6)+blur2*strength*0.6
    e=edge_map(original); e_soft=gaussian_blur(e,[_ks(6.0)]*2,[6.0,6.0])
    ew=(edge_protect*e_soft).clamp(0,1).expand(-1,C,-1,-1)
    result=low*ew+stage2*(1-ew)
    return low*(1-strength)+result*strength

def clean_high_frequency(high, cleanup, texture_keep):
    result=high.clone()
    if cleanup>0:
        sigma=1.0+cleanup*2.0; ks=_ks(sigma)
        cleaned=gaussian_blur(result,[ks,ks],[sigma,sigma])
        result=result*(1-cleanup)+cleaned*cleanup
    return ((result-0.5)*texture_keep+0.5).clamp(0,1)

# ============================================================
# 调色工具
# ============================================================

def _rgb_to_hsl(img):
    r,g,b=img[:,0:1],img[:,1:2],img[:,2:3]
    mx=torch.maximum(torch.maximum(r,g),b); mn=torch.minimum(torch.minimum(r,g),b)
    l=(mx+mn)/2; d=mx-mn
    s=torch.where(d>0,d/(1-torch.abs(2*l-1)+1e-8),torch.zeros_like(d))
    h=torch.zeros_like(r)
    mr=(mx==r)&(d>0); mg=(mx==g)&(d>0); mb=(mx==b)&(d>0)
    h[mr]=((g[mr]-b[mr])/(d[mr]+1e-8))%6
    h[mg]=(b[mg]-r[mg])/(d[mg]+1e-8)+2
    h[mb]=(r[mb]-g[mb])/(d[mb]+1e-8)+4
    h=h/6; return h,s,l

def _hsl_to_rgb(h,s,l):
    c=(1-torch.abs(2*l-1))*s; x=c*(1-torch.abs((h*6)%2-1)); m=l-c/2; h6=h*6
    r=torch.where(h6<1,c,torch.where(h6<2,x,torch.where(h6<3,torch.zeros_like(c),torch.where(h6<4,torch.zeros_like(c),torch.where(h6<5,x,c)))))
    g=torch.where(h6<1,x,torch.where(h6<2,c,torch.where(h6<3,c,torch.where(h6<4,x,torch.where(h6<5,torch.zeros_like(c),torch.zeros_like(c))))))
    b=torch.where(h6<1,torch.zeros_like(c),torch.where(h6<2,torch.zeros_like(c),torch.where(h6<3,x,torch.where(h6<4,c,torch.where(h6<5,c,x)))))
    return torch.cat([(r+m).clamp(0,1),(g+m).clamp(0,1),(b+m).clamp(0,1)],dim=1)

def _vibrance(img, strength):
    if strength==0: return img
    h,s,l=_rgb_to_hsl(img); w=1-s
    return _hsl_to_rgb(h,(s+w*strength*0.5).clamp(0,1),l)

def _dehaze(img, strength):
    if strength<=0: return img
    L=_gray(img); ks=_ks(30.0); Lb=gaussian_blur(L,[ks,ks],[30.0,30.0])
    diff=L-Lb; Lh=L+strength*diff
    h,s,l=_rgb_to_hsl(img)
    return (_hsl_to_rgb(h,s*(1+strength*0.3),l)*(Lh/(L+1e-8))).clamp(0,1)

def _clarity(img, strength, radius=20.0):
    if strength<=0: return img
    L=_gray(img); ks=_ks(radius); Lb=gaussian_blur(L,[ks,ks],[radius,radius])
    diff=L-Lb; wt=1-((L-0.5)*2).abs()
    return (img*((L+strength*diff*wt)/(L+1e-8))).clamp(0,1)

def _sharpen(img, amount, radius, threshold):
    if amount<=0: return img
    L=_gray(img); ks=_ks(radius); Lb=gaussian_blur(L,[ks,ks],[radius,radius])
    diff=L-Lb
    if threshold>0: diff=torch.where(diff.abs()>threshold,diff,torch.zeros_like(diff))
    return (img*((L+amount*diff)/(L+1e-8))).clamp(0,1)

def _grain(img, amount, size, roughness, s_amt, m_amt, h_amt):
    if amount<=0: return img
    B,C,H,W=img.shape; dev=img.device; L=_gray(img)
    grain=torch.zeros(B,1,H,W,device=dev)
    for sc,w in zip([1.0,2.0+size*0.3,4.0+size*0.6],[0.5,0.3,0.2]):
        hs=max(1,int(H/(sc*2))); ws=max(1,int(W/(sc*2)))
        n=torch.randn(B,1,hs,ws,device=dev)
        n=F.interpolate(n,size=(H,W),mode='bilinear',align_corners=False)
        grain=grain+w*n
    grain=grain/(grain.std()+1e-8)
    if roughness>0:
        rn=torch.randn(B,1,H,W,device=dev); rn=rn/(rn.std()+1e-8)
        grain=grain*(1-roughness)+rn*roughness
    sw=((1-L)**2.5)*s_amt; mw=(1-((L-0.5)*2).abs()**2)*m_amt; hw=(L**2.5)*h_amt
    zone=(sw+mw+hw).clamp(0,1)
    return (img+grain*amount*0.04*zone.expand(-1,C,-1,-1)).clamp(0,1)

def _denoise_luma(img, strength, detail):
    if strength<=0: return img
    L=_gray(img); ks=_ks(2.0); Ld=gaussian_blur(L,[ks,ks],[2.0,2.0])
    e=edge_map(img); es=gaussian_blur(e,[_ks(3.0)]*2,[3.0,3.0])
    p=(detail*es).clamp(0,1)
    Lo=Ld*strength*(1-p)+L*(1-strength*(1-p))
    return (img*(Lo/(L+1e-8))).clamp(0,1)

def _denoise_color(img, strength):
    if strength<=0: return img
    h,s,l=_rgb_to_hsl(img)
    sd=gaussian_blur(s,[_ks(3.0)]*2,[3.0,3.0])
    return _hsl_to_rgb(h,s*(1-strength)+sd*strength,l)

# ============================================================
# 13 款写真风格预设
# ============================================================

STYLE_PRESETS = {
    "日系清新": {
        "temp_r":0.95,"temp_b":1.06,"contrast":-10,
        "vibrance":10,"dehaze":-5,"clarity":-8,"sharpen":15,"saturation":-8,
        "shadows_r":0.00,"shadows_g":0.01,"shadows_b":0.04,
        "highlights_r":0.00,"highlights_g":0.00,"highlights_b":0.02,
        "grain_amt":3,"grain_size":3,"grain_rough":0.3,
        "grain_s":0.6,"grain_m":0.3,"grain_h":0.1,
        "dn_luma":5,"dn_detail":0.5,"dn_color":10,"vignette":3,
    },
    "日系宫崎骏": {
        "temp_r":1.02,"temp_b":0.92,"contrast":-5,
        "vibrance":18,"dehaze":-8,"clarity":-5,"sharpen":10,"saturation":-3,
        "shadows_r":0.02,"shadows_g":0.02,"shadows_b":-0.02,
        "highlights_r":0.03,"highlights_g":0.01,"highlights_b":-0.03,
        "grain_amt":5,"grain_size":4,"grain_rough":0.3,
        "grain_s":0.5,"grain_m":0.4,"grain_h":0.2,
        "dn_luma":3,"dn_detail":0.4,"dn_color":8,"vignette":8,
    },
    "奶油肌": {
        "temp_r":1.00,"temp_b":0.97,"contrast":-15,
        "vibrance":5,"dehaze":-10,"clarity":-15,"sharpen":8,"saturation":-10,
        "shadows_r":0.01,"shadows_g":0.00,"shadows_b":-0.01,
        "highlights_r":0.02,"highlights_g":0.01,"highlights_b":0.00,
        "grain_amt":2,"grain_size":2,"grain_rough":0.2,
        "grain_s":0.4,"grain_m":0.2,"grain_h":0.0,
        "dn_luma":10,"dn_detail":0.6,"dn_color":15,"vignette":5,
    },
    "韩系冷白": {
        "temp_r":0.92,"temp_b":1.08,"contrast":-8,
        "vibrance":-5,"dehaze":5,"clarity":-5,"sharpen":20,"saturation":-15,
        "shadows_r":0.00,"shadows_g":0.01,"shadows_b":0.05,
        "highlights_r":-0.01,"highlights_g":0.00,"highlights_b":0.03,
        "grain_amt":0,"grain_size":2,"grain_rough":0.0,
        "grain_s":0.0,"grain_m":0.0,"grain_h":0.0,
        "dn_luma":8,"dn_detail":0.5,"dn_color":12,"vignette":0,
    },
    "日系胶片": {
        "temp_r":1.00,"temp_b":0.94,"contrast":5,
        "vibrance":8,"dehaze":8,"clarity":5,"sharpen":18,"saturation":-5,
        "shadows_r":0.01,"shadows_g":0.00,"shadows_b":0.02,
        "highlights_r":0.02,"highlights_g":0.01,"highlights_b":-0.02,
        "grain_amt":12,"grain_size":4,"grain_rough":0.4,
        "grain_s":0.7,"grain_m":0.4,"grain_h":0.1,
        "dn_luma":3,"dn_detail":0.3,"dn_color":5,"vignette":8,
    },
    "复古港风": {
        "temp_r":1.08,"temp_b":0.84,"contrast":15,
        "vibrance":5,"dehaze":12,"clarity":10,"sharpen":15,"saturation":5,
        "shadows_r":0.00,"shadows_g":-0.03,"shadows_b":0.06,
        "highlights_r":0.05,"highlights_g":0.02,"highlights_b":-0.04,
        "grain_amt":20,"grain_size":6,"grain_rough":0.6,
        "grain_s":0.8,"grain_m":0.5,"grain_h":0.15,
        "dn_luma":0,"dn_detail":0.2,"dn_color":3,"vignette":15,
    },
    "电影感暗调": {
        "temp_r":1.00,"temp_b":1.04,"contrast":20,
        "vibrance":-8,"dehaze":15,"clarity":12,"sharpen":12,"saturation":-20,
        "shadows_r":-0.02,"shadows_g":0.00,"shadows_b":0.08,
        "highlights_r":0.04,"highlights_g":0.01,"highlights_b":-0.05,
        "grain_amt":18,"grain_size":5,"grain_rough":0.5,
        "grain_s":0.7,"grain_m":0.4,"grain_h":0.1,
        "dn_luma":0,"dn_detail":0.2,"dn_color":2,"vignette":22,
    },
    "黑白银调": {
        "temp_r":1.00,"temp_b":1.00,"contrast":10,
        "vibrance":0,"dehaze":5,"clarity":8,"sharpen":18,"saturation":-100,
        "shadows_r":0.00,"shadows_g":0.00,"shadows_b":0.00,
        "highlights_r":0.00,"highlights_g":0.00,"highlights_b":0.00,
        "grain_amt":12,"grain_size":4,"grain_rough":0.4,
        "grain_s":0.6,"grain_m":0.4,"grain_h":0.2,
        "dn_luma":3,"dn_detail":0.3,"dn_color":5,"vignette":10,
    },
    "法式柔焦": {
        "temp_r":1.05,"temp_b":0.90,"contrast":-20,
        "vibrance":12,"dehaze":-15,"clarity":-20,"sharpen":5,"saturation":-10,
        "shadows_r":0.04,"shadows_g":0.01,"shadows_b":-0.04,
        "highlights_r":0.06,"highlights_g":0.02,"highlights_b":-0.03,
        "grain_amt":4,"grain_size":3,"grain_rough":0.25,
        "grain_s":0.5,"grain_m":0.3,"grain_h":0.05,
        "dn_luma":8,"dn_detail":0.5,"dn_color":12,"vignette":12,
    },
    "森系绿调": {
        "temp_r":0.97,"temp_b":0.96,"contrast":-8,
        "vibrance":15,"dehaze":-3,"clarity":-5,"sharpen":12,"saturation":-5,
        "shadows_r":-0.01,"shadows_g":0.04,"shadows_b":0.02,
        "highlights_r":0.01,"highlights_g":0.02,"highlights_b":-0.01,
        "grain_amt":4,"grain_size":3,"grain_rough":0.3,
        "grain_s":0.5,"grain_m":0.3,"grain_h":0.1,
        "dn_luma":5,"dn_detail":0.5,"dn_color":8,"vignette":6,
    },
    "暖棕复古": {
        "temp_r":1.08,"temp_b":0.82,"contrast":-5,
        "vibrance":8,"dehaze":5,"clarity":-3,"sharpen":10,"saturation":-8,
        "shadows_r":0.05,"shadows_g":0.01,"shadows_b":-0.06,
        "highlights_r":0.06,"highlights_g":0.02,"highlights_b":-0.04,
        "grain_amt":15,"grain_size":5,"grain_rough":0.5,
        "grain_s":0.7,"grain_m":0.5,"grain_h":0.1,
        "dn_luma":3,"dn_detail":0.3,"dn_color":5,"vignette":14,
    },
    "清冷蓝调": {
        "temp_r":0.90,"temp_b":1.10,"contrast":5,
        "vibrance":-5,"dehaze":10,"clarity":5,"sharpen":20,"saturation":-12,
        "shadows_r":-0.02,"shadows_g":0.00,"shadows_b":0.08,
        "highlights_r":-0.01,"highlights_g":0.00,"highlights_b":0.05,
        "grain_amt":2,"grain_size":2,"grain_rough":0.2,
        "grain_s":0.4,"grain_m":0.2,"grain_h":0.05,
        "dn_luma":5,"dn_detail":0.5,"dn_color":10,"vignette":5,
    },
    "少女粉调": {
        "temp_r":1.02,"temp_b":0.94,"contrast":-12,
        "vibrance":10,"dehaze":-8,"clarity":-10,"sharpen":8,"saturation":-5,
        "shadows_r":0.03,"shadows_g":-0.01,"shadows_b":-0.02,
        "highlights_r":0.04,"highlights_g":0.01,"highlights_b":-0.01,
        "grain_amt":2,"grain_size":2,"grain_rough":0.2,
        "grain_s":0.4,"grain_m":0.2,"grain_h":0.05,
        "dn_luma":8,"dn_detail":0.6,"dn_color":12,"vignette":8,
    },
}

# ============================================================
# BB 频率分离磨皮
# ============================================================

class FreqSepSkinRetouch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "图像":("IMAGE",),
            "低频模糊半径":("FLOAT",{"default":10.0,"min":1.0,"max":50.0,"step":0.5,"display":"slider"}),
            "肤色平滑强度":("FLOAT",{"default":0.65,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "瑕疵清理强度":("FLOAT",{"default":0.35,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "纹理保留强度":("FLOAT",{"default":0.85,"min":0.0,"max":1.5,"step":0.05,"display":"slider"}),
            "边缘保护":     ("FLOAT",{"default":0.65,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
        },"optional":{"皮肤遮罩":("MASK",)}}
    RETURN_TYPES=("IMAGE","IMAGE","IMAGE")
    RETURN_NAMES=("磨皮结果","低频预览","高频预览")
    FUNCTION="retouch"
    CATEGORY="BB 频率分离磨皮"

    def retouch(self,图像,低频模糊半径,肤色平滑强度,瑕疵清理强度,纹理保留强度,边缘保护,皮肤遮罩=None):
        img=图像.permute(0,3,1,2); B,C,H,W=img.shape
        low,high=freq_separate(img,低频模糊半径)
        low_out=smooth_low_frequency(low,img,肤色平滑强度,边缘保护)
        high_out=clean_high_frequency(high,瑕疵清理强度,纹理保留强度)
        result=linear_light(low_out,high_out)
        if 皮肤遮罩 is not None:
            mask=皮肤遮罩.unsqueeze(1)
            if mask.shape[-2:]!=(H,W): mask=F.interpolate(mask,size=(H,W),mode="bilinear")
            mask=gaussian_blur(mask,[21,21],[5.0,5.0])
            result=result*mask+img*(1-mask)
        return(result.clamp(0,1).permute(0,2,3,1),low_out.permute(0,2,3,1),high_out.permute(0,2,3,1))

# ============================================================
# BB 写真预设 (选风格即用)
# ============================================================

class PortraitStylePreset:
    @classmethod
    def INPUT_TYPES(cls):
        names=list(STYLE_PRESETS.keys())
        return {"required":{
            "图像":("IMAGE",),
            "预设风格":(names,{"default":"日系清新"}),
            "强度":("FLOAT",{"default":0.85,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
        }}
    RETURN_TYPES=("IMAGE",)
    RETURN_NAMES=("调色结果",)
    FUNCTION="apply_preset"
    CATEGORY="BB 频率分离磨皮"

    def apply_preset(self,图像,预设风格,强度):
        img=图像.permute(0,3,1,2); B,C,H,W=img.shape; dev=img.device
        p=STYLE_PRESETS.get(预设风格,STYLE_PRESETS["日系清新"])
        result=img.clone()
        # 白平衡
        tr=1.0+(p["temp_r"]-1.0)*强度; tb=1.0+(p["temp_b"]-1.0)*强度
        wb=torch.tensor([tr,1.0,tb],device=dev).view(1,3,1,1)
        result=(result*wb).clamp(0,1)
        # 对比度
        c=p["contrast"]*强度
        if c!=0:
            L=_gray(result); cc=1.0+c/100; Lc=(L-0.5)*max(cc,0.1)+0.5
            result=(result*(Lc/(L+1e-8))).clamp(0,1)
        # 饱和度
        sv=p["saturation"]*强度/100
        if sv!=0:
            h,s,l=_rgb_to_hsl(result)
            result=_hsl_to_rgb(h,(s*(1+sv)).clamp(0,1),l)
        # 自然饱和度
        vv=p["vibrance"]*强度/100
        if vv!=0: result=_vibrance(result,vv)
        # 去朦胧
        dh=p["dehaze"]*强度/100
        if dh!=0: result=_dehaze(result,dh)
        # 清晰度
        cl=p["clarity"]*强度/100
        if cl!=0: result=_clarity(result,cl)
        # 锐度
        sp=p["sharpen"]*强度/100
        if sp>0: result=_sharpen(result,sp,radius=1.2,threshold=0.003)
        # 降噪
        dc=p["dn_color"]*强度/100
        if dc>0: result=_denoise_color(result,dc)
        dl=p["dn_luma"]*强度/100
        if dl>0: result=_denoise_luma(result,dl,p["dn_detail"])
        # 分离色调
        if any(v!=0 for v in[p["shadows_r"],p["shadows_g"],p["shadows_b"],p["highlights_r"],p["highlights_g"],p["highlights_b"]]):
            L=_gray(result)
            sw=((1-L)**2)*0.5; hw=(L**2)*0.5
            total=sw+hw+1e-8; sw=sw/total; hw=hw/total
            tint=torch.zeros_like(result)
            for ch,v in enumerate([p["shadows_r"],p["shadows_g"],p["shadows_b"]]):
                tint[:,ch:ch+1]=sw*v*强度
            for ch,v in enumerate([p["highlights_r"],p["highlights_g"],p["highlights_b"]]):
                tint[:,ch:ch+1]=tint[:,ch:ch+1]+hw*v*强度
            result=(result+tint).clamp(0,1)
        # 颗粒
        ga=p["grain_amt"]*强度/100
        if ga>0: result=_grain(result,ga,p["grain_size"],p["grain_rough"],p["grain_s"],p["grain_m"],p["grain_h"])
        # 暗角
        vv2=p["vignette"]*强度/100
        if vv2>0:
            yy,xx=torch.meshgrid(torch.linspace(-1,1,H,device=dev),torch.linspace(-1,1,W,device=dev),indexing="ij")
            r=(xx**2+yy**2).sqrt()/1.414
            result=(result*(1.0-vv2*r.clamp(0,1)).unsqueeze(0).unsqueeze(0)).clamp(0,1)
        return(result.clamp(0,1).permute(0,2,3,1),)

# ============================================================
# BB 写真调色 (全手动精细控制)
# ============================================================

class PortraitColorGrade:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "图像":("IMAGE",),
            "对比度":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "色温":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "色调":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "自然饱和度":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "饱和度":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "去朦胧":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "清晰度":("INT",{"default":0,"min":-100,"max":100,"step":1,"display":"slider"}),
            "锐度":("INT",{"default":0,"min":0,"max":200,"step":1,"display":"slider"}),
            "颗粒强度":("INT",{"default":0,"min":0,"max":100,"step":1,"display":"slider"}),
            "颗粒大小":("INT",{"default":3,"min":1,"max":10,"step":1,"display":"slider"}),
            "粗糙度":("FLOAT",{"default":0.3,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "阴影颗粒":("FLOAT",{"default":0.6,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "中间调颗粒":("FLOAT",{"default":0.3,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "高光颗粒":("FLOAT",{"default":0.1,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "明亮度降噪":("INT",{"default":0,"min":0,"max":100,"step":1,"display":"slider"}),
            "细节保护":("FLOAT",{"default":0.5,"min":0.0,"max":1.0,"step":0.05,"display":"slider"}),
            "彩色降噪":("INT",{"default":0,"min":0,"max":100,"step":1,"display":"slider"}),
            "暗角":("INT",{"default":0,"min":0,"max":100,"step":1,"display":"slider"}),
        }}
    RETURN_TYPES=("IMAGE",)
    RETURN_NAMES=("调色结果",)
    FUNCTION="apply_grade"
    CATEGORY="BB 频率分离磨皮"

    def apply_grade(self,图像,对比度,色温,色调,自然饱和度,饱和度,去朦胧,清晰度,锐度,颗粒强度,颗粒大小,粗糙度,阴影颗粒,中间调颗粒,高光颗粒,明亮度降噪,细节保护,彩色降噪,暗角):
        img=图像.permute(0,3,1,2); B,C,H,W=img.shape; dev=img.device
        result=img.clone()
        # 白平衡
        tr=1.0+色温/100; tg=1.0-色调/200; tb=1.0-色温/100
        result=(result*torch.tensor([tr,tg,tb],device=dev).view(1,3,1,1)).clamp(0,1)
        # 对比度
        if 对比度!=0:
            L=_gray(result); c=1.0+对比度/100
            result=(result*(((L-0.5)*max(c,0.1)+0.5)/(L+1e-8))).clamp(0,1)
        # 饱和度
        if 饱和度!=0:
            h,s,l=_rgb_to_hsl(result)
            result=_hsl_to_rgb(h,(s*(1+饱和度/100)).clamp(0,1),l)
        # 自然饱和度
        if 自然饱和度!=0: result=_vibrance(result,自然饱和度/100)
        # 去朦胧
        if 去朦胧!=0: result=_dehaze(result,去朦胧/100)
        # 清晰度
        if 清晰度!=0: result=_clarity(result,清晰度/100)
        # 锐度
        if 锐度>0: result=_sharpen(result,锐度/100,radius=1.2,threshold=0.003)
        # 降噪
        if 彩色降噪>0: result=_denoise_color(result,彩色降噪/100)
        if 明亮度降噪>0: result=_denoise_luma(result,明亮度降噪/100,细节保护)
        # 颗粒
        if 颗粒强度>0: result=_grain(result,颗粒强度/100,颗粒大小,粗糙度,阴影颗粒,中间调颗粒,高光颗粒)
        # 暗角
        if 暗角>0:
            yy,xx=torch.meshgrid(torch.linspace(-1,1,H,device=dev),torch.linspace(-1,1,W,device=dev),indexing="ij")
            r=(xx**2+yy**2).sqrt()/1.414
            result=(result*(1.0-暗角/100*r.clamp(0,1)).unsqueeze(0).unsqueeze(0)).clamp(0,1)
        return(result.clamp(0,1).permute(0,2,3,1),)

# ============================================================
# BB 标签组装器 — 手动分类选择标签
# ============================================================

_CURATED_TAGS = None

def _load_curated_tags():
    global _CURATED_TAGS
    if _CURATED_TAGS is not None:
        return _CURATED_TAGS
    plugin_dir = _Path(__file__).parent
    path = plugin_dir / "curated_tags.json"
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            _CURATED_TAGS = json.load(f)
        print(f"[BB TagComposer] 已加载 {len(_CURATED_TAGS)} 个标签分类")
    else:
        _CURATED_TAGS = {}
    return _CURATED_TAGS

def _make_dropdown(cat_data):
    """从分类数据生成下拉选项: ['不指定', '选项1', '选项2', ...]"""
    options = ["不指定"]
    options.extend(cat_data["tags"].keys())
    return options

class TagComposer:
    """手动分类组装标签 — 按服装/职业/动作/表情/背景等维度挑选"""

    @classmethod
    def INPUT_TYPES(cls):
        cats = _load_curated_tags()
        inputs = {}
        for key, cat in cats.items():
            options = _make_dropdown(cat)
            inputs[cat["name"]] = (options, {"default": "不指定"})
        return {"required": inputs}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Prompt标签", "已选摘要")
    FUNCTION = "compose"
    CATEGORY = "BB 频率分离磨皮"

    def compose(self, **kwargs):
        cats = _load_curated_tags()
        selected_tags = []
        summary_lines = []

        for key, cat in cats.items():
            choice = kwargs.get(cat["name"], "不指定")
            if choice == "不指定" or not choice:
                continue
            tag_str = cat["tags"].get(choice, "")
            if tag_str:
                tags = [t.strip() for t in tag_str.split(",") if t.strip()]
                selected_tags.extend(tags)
                summary_lines.append(f"[{cat['name']}] {choice} → {tag_str}")

        if not selected_tags:
            return ("", "(未选择任何标签)")

        prompt = ", ".join(selected_tags)
        summary = "\n".join(summary_lines)
        print(f"[BB TagComposer] 已选 {len(selected_tags)} 个标签")
        return (prompt, summary)

# ============================================================
# BB 角色/生物选择器
# ============================================================

_SUBJECT_TAGS = None

def _load_subject_tags():
    global _SUBJECT_TAGS
    if _SUBJECT_TAGS is not None:
        return _SUBJECT_TAGS
    plugin_dir = _Path(__file__).parent
    path = plugin_dir / "subject_tags.json"
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            _SUBJECT_TAGS = json.load(f)
        print(f"[BB SubjectSelector] 已加载 {len(_SUBJECT_TAGS)} 个角色分类")
    else:
        _SUBJECT_TAGS = {}
    return _SUBJECT_TAGS

class SubjectSelector:
    """角色/生物选择器 — 选择年龄、亲属关系、体型、发色、眼型、动物、昆虫、幻想生物"""

    @classmethod
    def INPUT_TYPES(cls):
        cats = _load_subject_tags()
        inputs = {}
        for key, cat in cats.items():
            options = _make_dropdown(cat)
            inputs[cat["name"]] = (options, {"default": "不指定"})
        return {"required": inputs}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Prompt标签", "已选摘要")
    FUNCTION = "select_subject"
    CATEGORY = "BB 频率分离磨皮"

    def select_subject(self, **kwargs):
        cats = _load_subject_tags()
        selected_tags = []
        summary_lines = []

        for key, cat in cats.items():
            choice = kwargs.get(cat["name"], "不指定")
            if choice == "不指定" or not choice:
                continue
            tag_str = cat["tags"].get(choice, "")
            if tag_str:
                tags = [t.strip() for t in tag_str.split(",") if t.strip()]
                selected_tags.extend(tags)
                summary_lines.append(f"[{cat['name']}] {choice} → {tag_str}")

        if not selected_tags:
            return ("", "(未选择任何角色标签)")

        prompt = ", ".join(selected_tags)
        summary = "\n".join(summary_lines)
        print(f"[BB SubjectSelector] 已选 {len(selected_tags)} 个标签")
        return (prompt, summary)

# ============================================================
# BB NSFW动作选择器
# ============================================================

_NSFW_ACTIONS = None

def _load_nsfw_actions():
    global _NSFW_ACTIONS
    if _NSFW_ACTIONS is not None:
        return _NSFW_ACTIONS
    plugin_dir = _Path(__file__).parent
    path = plugin_dir / "nsfw_actions.json"
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            _NSFW_ACTIONS = json.load(f)
        total = sum(len(cat["tags"]) for cat in _NSFW_ACTIONS.values())
        print(f"[BB NsfwActionSelector] 已加载 {len(_NSFW_ACTIONS)} 大类 / {total} 个动作")
    else:
        _NSFW_ACTIONS = {}
    return _NSFW_ACTIONS

class NsfwActionSelector:
    """NSFW动作选择器 — 251个NSFW动作/体位/玩法，按13大类组织"""

    @classmethod
    def INPUT_TYPES(cls):
        cats = _load_nsfw_actions()
        inputs = {}
        for key, cat in cats.items():
            options = _make_dropdown(cat)
            inputs[cat["name"]] = (options, {"default": "不指定"})
        return {"required": inputs}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Prompt标签", "已选摘要")
    FUNCTION = "select_nsfw"
    CATEGORY = "BB 频率分离磨皮"

    def select_nsfw(self, **kwargs):
        cats = _load_nsfw_actions()
        selected_tags = []
        summary_lines = []

        for key, cat in cats.items():
            choice = kwargs.get(cat["name"], "不指定")
            if choice == "不指定" or not choice:
                continue
            tag_str = cat["tags"].get(choice, "")
            if tag_str:
                tags = [t.strip() for t in tag_str.split(",") if t.strip()]
                selected_tags.extend(tags)
                summary_lines.append(f"[{cat['name']}] {choice} → {tag_str}")

        if not selected_tags:
            return ("", "(未选择任何NSFW标签)")

        prompt = ", ".join(selected_tags)
        summary = "\n".join(summary_lines)
        print(f"[BB NsfwActionSelector] 已选 {len(selected_tags)} 个标签")
        return (prompt, summary)


# ============================================================
# BB 概念Prompt选择器
# ============================================================

_PROMPTS = None


def _load_prompts():
    global _PROMPTS
    if _PROMPTS is not None:
        return _PROMPTS
    _PROMPTS = {}
    import os as _os
    path = _os.path.join(_os.path.dirname(__file__), "cn_prompts.json")
    if _os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            _PROMPTS = json.load(f)
        total = sum(len(v) for v in _PROMPTS.values())
        print(f"[BB Prompts] Loaded {len(_PROMPTS)} categories, {total} prompts")
    return _PROMPTS


class ConceptPromptSelector:
    """概念Prompt选择器 — 按分类编号选择预设prompt，0=跳过，1~N=选第N条"""

    @classmethod
    def INPUT_TYPES(cls):
        prompts = _load_prompts()
        required = {
            "选择方式": (["手动编号", "全部随机"], {"default": "手动编号"}),
            "随机种子": ("INT", {"default": 42, "min": 0, "max": 999999, "step": 1,
                               "tooltip": "全部随机模式下的随机种子"}),
        }
        if prompts:
            for cn_name in prompts:
                nmax = len(prompts[cn_name])
                required[cn_name] = ("INT", {"default": 0, "min": 0, "max": nmax, "step": 1,
                                             "tooltip": f"0=跳过, 1~{nmax}=选第N条"})
        return {"required": required}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("合并Prompt", "按类详情")
    FUNCTION = "select_prompts"
    CATEGORY = "BB 频率分离磨皮"

    def select_prompts(self, **kwargs):
        prompts = _load_prompts()
        import random

        mode = kwargs.get("选择方式", "手动编号")
        seed = kwargs.get("随机种子", 42)

        selected_prompts = []
        detail_sections = []

        if mode == "全部随机":
            rng = random.Random(seed)
            for cn_name in prompts:
                idx = rng.randint(0, len(prompts[cn_name]) - 1)
                full_prompt = prompts[cn_name][idx].replace(" ", ", ")
                selected_prompts.append(full_prompt)
                detail_sections.append(f"【{cn_name} #{idx+1}】\n{full_prompt}")
        else:
            for cn_name in prompts:
                val = kwargs.get(cn_name, 0)
                if val <= 0:
                    continue
                idx = val - 1
                if 0 <= idx < len(prompts[cn_name]):
                    full_prompt = prompts[cn_name][idx].replace(" ", ", ")
                    selected_prompts.append(full_prompt)
                    detail_sections.append(f"【{cn_name} #{idx+1}】\n{full_prompt}")

        if not selected_prompts:
            return ("", "(全部跳过)")

        combined = "\n".join(selected_prompts)
        detail = "\n\n".join(detail_sections)
        print(f"[BB PromptSelect] {len(selected_prompts)}/{len(prompts)} categories, mode={mode}")
        return (combined, detail)


# ============================================================
# 注册
# ============================================================

NODE_CLASS_MAPPINGS={
    "BB_FreqSepSkinRetouch":FreqSepSkinRetouch,
    "BB_PortraitStylePreset":PortraitStylePreset,
    "BB_PortraitColorGrade":PortraitColorGrade,
    "BB_TagComposer":TagComposer,
    "BB_SubjectSelector":SubjectSelector,
    "BB_NsfwActionSelector":NsfwActionSelector,
    "BB_ConceptPromptSelector":ConceptPromptSelector,
}
NODE_DISPLAY_NAME_MAPPINGS={
    "BB_FreqSepSkinRetouch":"BB 频率分离磨皮",
    "BB_PortraitStylePreset":"BB 写真预设",
    "BB_PortraitColorGrade":"BB 写真调色",
    "BB_TagComposer":"BB 标签组装器",
    "BB_SubjectSelector":"BB 角色选择器",
    "BB_NsfwActionSelector":"BB NSFW动作选择",
    "BB_ConceptPromptSelector":"BB 概念Prompt选择",
}
