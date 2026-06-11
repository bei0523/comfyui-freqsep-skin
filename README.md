# ComfyUI BB 频率分离磨皮 + 写真滤镜预设

两个节点，串联使用：

```
Load Image → BB ✨ 频率分离磨皮 → BB 🎨 写真滤镜 → Output
```

## BB ✨ 频率分离磨皮 (高低频+质感还原)

基于 Photoshop 高低频原理，8步完整质感管线：分离→低频平滑→高频清瑕→线性光合并→胎毛还原→微对比度→颗粒补充→高光压制。

## BB 🎨 写真滤镜预设 (9类31款)

### 预设列表

| 分类 | 预设 | 关键词 |
|------|------|--------|
| **1.醒图·日系清透** | 富士NC | 清透冷白皮/淡淡青调/微颗粒 |
| | 富士CC | 低饱和/中对比/青灰阴影 |
| | 醒春 | 提亮通透/柔和雾感/阴天窗边 |
| | 花椿 | 淡雅胶片/肤色柔和/日杂少女 |
| | 冰夏 | 冷调清透/降低饱和/干净冷感 |
| | 散文LOMO | 低饱和灰绿/森系文艺 |
| | 冷白原生 | 干净透亮/保留细节/绒毛友好 |
| **2.醒图·少女清透** | 白开水 | 极净透/低对比/无颗粒/纯欲韩系 |
| | 奶油雾面 | 柔化毛孔绒毛/肤色软糯 |
| | 原生肌 | 保留肤质/自然提亮/高级肖像 |
| | 柔光甜妹 | 轻微提亮/少女感 |
| | 卡梅尔浅用 | 暖调通透/气色好/日系甜姐 |
| **3.VSCO·日系清透** | A6 | 清新柔和/肤色自然/轻微褪色 |
| | AL1 | 冷调清透/提亮肤色/低饱和 |
| | G3 | 冷调绿/偏蓝/森林户外 |
| | F2 | 富士感/青调通透/颗粒细腻 |
| **4.VSCO·少女清透** | C1 | 明亮干净/轻微暖调/少女通透 |
| | V3 | 柔和暖调/提亮肤色/温柔治愈 |
| | S2 | 低饱和/柔焦雾感/白开水少女 |
| **5.Dazz·复古CCD** | FXN R | 富士清透/晴天直出/微颗粒 |
| | CPM35 | 柔和旧质感/暖调温柔/日常少女 |
| | D Funs | 冷调颗粒/海边/夏日日系 |
| **6.一甜相机** | 日系清透 | 轻薄治愈/低饱和/柔和提亮 |
| | 韩系白 | 冷白皮/通透雾感/少女纯欲 |
| **7.复古港风** | 经典卡梅尔 | 阴影青绿/高光橙褐/强颗粒 |
| | 柔焦轻复古 | 暖调/阴影微青/日常港风 |
| **8.电影感暗调** | 灰调暗调 | 灰棕调/蓝青阴影暖高光/故事感 |
| | 情绪暗调 | 强冷暖对比/暗部深蓝/戏剧张力 |
| **9.黑白质感** | 经典银调 | 中性灰阶/经典肖像 |
| | 高对比 | 强烈明暗/戏剧感 |
| | 暖棕复古 | 暖调棕褐/怀旧艺术 |

### 快速挑选指南

| 需求 | 推荐预设 |
|------|---------|
| 保留绒毛 + 日系干净 | 醒图·富士NC / 冷白原生 / VSCO·A6 |
| 白开水/纯欲少女 | 醒图·白开水 / 奶油雾面 / VSCO·S2 |
| 阴天/窗边日系 | 醒图·醒春 / 花椿 / Dazz·FXN R |
| 日杂/温柔治愈 | 醒图·散文LOMO / 卡梅尔浅用 / VSCO·V3 |

### 参数

| 参数 | 说明 | 建议值 |
|------|------|--------|
| 滤镜预设 | 下拉选择 | — |
| 强度 | 整体强度 | 0.6-0.9 |
| 颗粒追加 | 额外叠加胶片颗粒 | 0-0.25 |

### 底层参数

每个预设由 7 个参数定义: 白平衡(RGB增益) + 色调曲线(4点) + 对比度 + 饱和度 + 分离色调(阴影/高光) + 颗粒 + 暗角

## 安装

```
ComfyUI/custom_nodes/comfyui-freqsep-skin/__init__.py
```

## BB 🔍 Danbooru标签搜索

输入关键词, 调用 Danbooru API 搜索匹配的完整标签, 输出可直接接 CLIP Text Encode 的 prompt 字符串。

```
BB Danbooru标签搜索 → CLIP Text Encode (正面)
```

| 参数 | 说明 |
|------|------|
| 搜索关键词 | 支持部分匹配, 如搜 "skin" 返回 pale_skin / soft_skin 等 |
| 返回数量 | 返回标签数量 (5-100) |
| 排序方式 | count=按使用量 / date=按更新 / name=按名称 |
| 标签类别 | 全部 / general / artist / copyright / character / meta |

两个输出:
- **Prompt标签**: 逗号分隔 `tag1, tag2, ...` 直接接 CLIP
- **详细列表**: 带分类和 post 数量, 可接 ShowText 查看

## BB 📦 离线标签库

本地搜索 93908 个 Danbooru 标签（含全部 NSFW），**无需网络、秒出结果**。

数据来源: [BetaDoggo/danbooru-tag-list](https://github.com/BetaDoggo/danbooru-tag-list) (Illustrious V1.0)

```
BB 离线标签库 → CLIP Text Encode (正面)
```

| 参数 | 说明 |
|------|------|
| 搜索关键词 | 子串匹配, 如搜 "pussy" 返回所有相关标签 |
| 返回数量 | 5-200, 默认 30 |
| 排序方式 | count=按使用量 / name=按名称 |
| 标签类别 | 全部 / general / artist / copyright / character / meta |

三个输出:
- **Prompt标签**: 逗号分隔, 直接接 CLIP
- **详细列表**: 带类别、使用量、别名
- **匹配总数**: 总共命中多少标签

### 更新标签库

标签库文件 `danbooru_tags.json` (93k tags, ~2.5MB) 已预置。如需更新, 在代理开启时运行:

```bash
python_embeded\python.exe -c "
import urllib.request, ssl, csv, io, json
proxy = urllib.request.ProxyHandler({'http':'http://127.0.0.1:17897','https':'http://127.0.0.1:17897'})
opener = urllib.request.build_opener(proxy, urllib.request.HTTPSHandler(context=ssl.create_default_context()))
url = 'https://github.com/BetaDoggo/danbooru-tag-list/releases/download/Model-Tags/IllustriousV1.0_underscore.csv'
data = opener.open(urllib.request.Request(url, headers={'User-Agent':'BB/1.0'}), timeout=60).read()
tags = {}
for row in csv.reader(io.StringIO(data.decode())):
    if len(row) >= 3:
        tags[row[0]] = {'category': {0:'general',1:'artist',3:'copyright',4:'character',5:'meta'}.get(int(row[1]),'general'), 'post_count': int(row[2]), 'aliases': row[3] if len(row)>3 else ''}
with open('danbooru_tags.json','w',encoding='utf-8') as f:
    json.dump(tags, f, ensure_ascii=False)
print(f'{len(tags)} tags saved')
"
```

## 安装

复制即用，仅依赖 PyTorch + torchvision（ComfyUI 自带）。
