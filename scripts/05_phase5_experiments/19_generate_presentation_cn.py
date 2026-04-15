from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
COPY_ROOT = Path('/home/syyyy/桌面/codex_text (副本)')
OUT_DIR = ROOT / 'outputs'
ASSET_DIR = OUT_DIR / 'presentation_assets'
OUTPUT_PPTX = OUT_DIR / 'SA-CCR_项目汇报_完整版.pptx'
OUTPUT_NOTES = OUT_DIR / 'SA-CCR_项目汇报_讲稿.txt'
TEMPLATE_PPTX = COPY_ROOT / 'outputs' / 'SA-CCR_学术报告_中文版.pptx'

SLIDE_W = 12192000
SLIDE_H = 6858000
EMU = 914400
BLUE = '0B5FA5'
LIGHT_BLUE = 'EAF3FB'
DARK = '1E293B'
GRAY = '475569'
LIGHT_GRAY = 'F8FAFC'
MID_GRAY = 'CBD5E1'
ACCENT = '0F766E'
RED = 'B42318'
GREEN = '166534'
ORANGE = 'C2410C'
PURPLE = '6D28D9'

NS_CT = {'ct': 'http://schemas.openxmlformats.org/package/2006/content-types'}
NS_REL = {'rel': 'http://schemas.openxmlformats.org/package/2006/relationships'}


def configure_matplotlib_fonts() -> None:
    candidates = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    ]
    for path in candidates:
        if Path(path).exists():
            fm.fontManager.addfont(path)
            prop = fm.FontProperties(fname=path)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['axes.unicode_minus'] = False
            return


def inch(v: float) -> int:
    return int(v * EMU)


def choose_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    common = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]
    for path in candidates + common:
        if path and Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def current_or_copy(rel: str) -> Path:
    p = ROOT / rel
    if p.exists():
        return p
    q = COPY_ROOT / rel
    if q.exists():
        return q
    raise FileNotFoundError(rel)


def load_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(current_or_copy(rel))


def ensure_assets_dir() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)


def create_dataset_scope_figure(out_path: Path) -> None:
    ensure_assets_dir()
    img = Image.new('RGB', (1600, 900), 'white')
    draw = ImageDraw.Draw(img)
    title_font = choose_font([], 54)
    big_font = choose_font([], 86)
    sub_font = choose_font([], 34)
    tiny_font = choose_font([], 24)

    draw.text((80, 45), '数据规模与评测范围', font=title_font, fill='#0B5FA5')
    draw.line((80, 120, 1520, 120), fill='#0B5FA5', width=4)

    cards = [
        ('100', '上游论文', '覆盖乳酸发酵及相关生物制造文献'),
        ('9703', '解析后 chunk', '论文切分后的基础上下文单元'),
        ('2971', '高置信片段', '经过抽取、规整与过滤后保留'),
        ('22', 'Gold 事件', '10 篇论文构成事件级评测集'),
    ]

    positions = [
        (90, 180, 690, 430),
        (820, 180, 1420, 430),
        (90, 490, 690, 740),
        (820, 490, 1420, 740),
    ]
    colors = ['#EAF3FB', '#EEF9F1', '#FFF6E9', '#F4EEFF']
    accent = ['#0B5FA5', '#166534', '#C2410C', '#6D28D9']

    for (num, label, desc), (x1, y1, x2, y2), bg, ac in zip(cards, positions, colors, accent):
        draw.rounded_rectangle((x1, y1, x2, y2), radius=26, fill=bg, outline=ac, width=4)
        draw.text((x1 + 34, y1 + 28), num, font=big_font, fill=ac)
        draw.text((x1 + 34, y1 + 130), label, font=sub_font, fill='#111827')
        draw.text((x1 + 34, y1 + 185), desc, font=tiny_font, fill='#475569')

    footer = 'Pairwise 公平比较划分: train/dev/test = 182 / 121 / 193；正样本 = 101 / 37 / 15'
    draw.rounded_rectangle((120, 790, 1480, 855), radius=18, fill='#F8FAFC', outline='#CBD5E1', width=2)
    draw.text((150, 808), footer, font=tiny_font, fill='#334155')
    img.save(out_path)


def create_phase_flowchart(out_path: Path) -> None:
    ensure_assets_dir()
    img = Image.new('RGB', (1800, 1000), 'white')
    draw = ImageDraw.Draw(img)
    title_font = choose_font([], 58)
    phase_font = choose_font([], 34)
    body_font = choose_font([], 24)
    small_font = choose_font([], 20)

    draw.text((70, 40), 'SA-CCR 五阶段总流程', font=title_font, fill='#0B5FA5')
    draw.text((70, 108), '从文献解析到事件级结果、图表与论文资产的完整研究流程', font=body_font, fill='#475569')
    draw.line((70, 145, 1730, 145), fill='#0B5FA5', width=4)

    phases = [
        ('Phase 1', '文献解析与片段抽取', 'PDF/Markdown → chunk 切分\nLLM 抽取 fragment\n字段规整与质量过滤', '#EAF3FB', '#0B5FA5'),
        ('Phase 2', 'Pairwise 链接学习', '结构特征 + 实体特征\nteacher pseudo / event-silver\nLightGBM 半监督训练', '#EEF9F1', '#166534'),
        ('Phase 3', '冲突约束聚类', 'anchor gate\nhard strain/substrate conflict\nUnion-Find 贪婪合并', '#FFF6E9', '#C2410C'),
        ('Phase 4', '事件导出与归一化', 'segment_topk 支持块选择\n质量评分与异常检测\npred event registry 导出', '#F4EEFF', '#6D28D9'),
        ('Phase 5', '评测、图表与论文资产', '主结果 / 消融 / 显著性\n校准 / 排序 / 泛化分析\nTex / PDF / Word / PPT 产出', '#FFF1F2', '#B42318'),
    ]

    x_positions = [60, 405, 750, 1095, 1440]
    box_w, box_h = 300, 520
    top = 220

    for idx, ((phase, title, body, bg, ac), x) in enumerate(zip(phases, x_positions), start=1):
        draw.rounded_rectangle((x, top, x + box_w, top + box_h), radius=28, fill=bg, outline=ac, width=5)
        draw.rounded_rectangle((x + 18, top + 18, x + 120, top + 76), radius=14, fill=ac)
        draw.text((x + 32, top + 28), phase, font=small_font, fill='white')
        draw.text((x + 24, top + 110), title, font=phase_font, fill='#111827')
        yy = top + 195
        for line in body.split('\n'):
            draw.text((x + 24, yy), line, font=body_font, fill='#334155')
            yy += 50
        if idx < len(phases):
            y = top + box_h // 2
            draw.line((x + box_w + 10, y, x + box_w + 85, y), fill='#94A3B8', width=8)
            draw.polygon([(x + box_w + 85, y), (x + box_w + 58, y - 18), (x + box_w + 58, y + 18)], fill='#94A3B8')

    footer = '输入: 文献与 chunk | 中间产物: pairwise score / cluster membership | 输出: pred events / tables / figures / manuscripts / PPT'
    draw.rounded_rectangle((90, 830, 1710, 905), radius=20, fill='#F8FAFC', outline='#CBD5E1', width=2)
    draw.text((120, 852), footer, font=body_font, fill='#334155')
    img.save(out_path)


def create_ablation_figure(out_path: Path) -> None:
    ensure_assets_dir()
    ext = load_csv('outputs/tables/table_extended_ablation_results.csv')
    profile = load_csv('outputs/tables/table_saccr_profile_tradeoff.csv')

    main_strict = float(profile.loc[profile['profile'] == 'strict_profile', 'strict_f1'].iloc[0])
    main_relaxed = float(profile.loc[profile['profile'] == 'strict_profile', 'relaxed_f1'].iloc[0])
    balanced_strict = float(profile.loc[profile['profile'] == 'balanced_profile', 'strict_f1'].iloc[0])
    balanced_relaxed = float(profile.loc[profile['profile'] == 'balanced_profile', 'relaxed_f1'].iloc[0])

    def val(method: str, col: str) -> float:
        return float(ext.loc[ext['method'] == method, col].iloc[0])

    labels = ['StrictProfile', 'No Anchor Gate', 'Only Same-Chunk', 'No Conflict Split']
    strict_vals = [
        main_strict,
        val('ab_no_anchor_gate', 'strict_f1'),
        val('ab_only_same_chunk_gate', 'strict_f1'),
        val('ab_no_conflict', 'strict_f1'),
    ]
    closure_vals = [
        float(profile.loc[profile['profile'] == 'strict_profile', 'closure_rate'].iloc[0]),
        val('ab_no_anchor_gate', 'closure_rate'),
        val('ab_only_same_chunk_gate', 'closure_rate'),
        val('ab_no_conflict', 'closure_rate'),
    ]

    plt.figure(figsize=(14, 6), dpi=200)
    ax1 = plt.subplot(1, 2, 1)
    colors = ['#0B5FA5', '#B42318', '#C2410C', '#6D28D9']
    bars = ax1.bar(labels, strict_vals, color=colors)
    ax1.set_title('关键结构消融对 Strict F1 的影响', fontsize=13)
    ax1.set_ylim(0, max(strict_vals) * 1.25)
    ax1.set_ylabel('Strict F1')
    ax1.grid(axis='y', linestyle='--', alpha=0.3)
    ax1.tick_params(axis='x', rotation=18)
    for b, v in zip(bars, strict_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    ax2 = plt.subplot(1, 2, 2)
    x = range(2)
    width = 0.28
    ax2.bar([i - width / 2 for i in x], [main_strict, balanced_strict], width=width, color='#0B5FA5', label='Strict F1')
    ax2.bar([i + width / 2 for i in x], [main_relaxed, balanced_relaxed], width=width, color='#0F766E', label='Relaxed F1')
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(['StrictProfile', 'BalancedProfile'])
    ax2.set_title('推荐配置的精确率-覆盖率权衡', fontsize=13)
    ax2.set_ylim(0, max(main_relaxed, balanced_relaxed) * 1.25)
    ax2.grid(axis='y', linestyle='--', alpha=0.3)
    ax2.legend(frameon=False)
    for i, v in enumerate([main_strict, balanced_strict]):
        ax2.text(i - width / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
    for i, v in enumerate([main_relaxed, balanced_relaxed]):
        ax2.text(i + width / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()


def create_error_breakdown_figure(out_path: Path) -> None:
    ensure_assets_dir()
    labels = ['Strict 命中', '近似命中', '完全失配']
    vals = [12, 5, 5]
    colors = ['#166534', '#C2410C', '#B42318']
    plt.figure(figsize=(8, 5), dpi=200)
    bars = plt.bar(labels, vals, color=colors)
    plt.title('Gold 事件匹配结果分解 (n=22)', fontsize=13)
    plt.ylabel('事件数')
    plt.ylim(0, 14)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.2, str(v), ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()


def copy_or_link_asset(src_rel: str, dest_name: str) -> Path:
    ensure_assets_dir()
    src = current_or_copy(src_rel)
    dest = ASSET_DIR / dest_name
    shutil.copyfile(src, dest)
    return dest


def build_assets() -> dict[str, Path]:
    ensure_assets_dir()
    assets = {}
    assets['dataset_scope'] = ASSET_DIR / 'figure_dataset_scope.png'
    create_dataset_scope_figure(assets['dataset_scope'])

    assets['flowchart'] = ASSET_DIR / 'figure_phase_pipeline_overview.png'
    create_phase_flowchart(assets['flowchart'])

    assets['ablation'] = ASSET_DIR / 'figure_ablation_tradeoff.png'
    create_ablation_figure(assets['ablation'])

    assets['error'] = ASSET_DIR / 'figure_error_breakdown.png'
    create_error_breakdown_figure(assets['error'])

    assets['main'] = copy_or_link_asset('outputs/figures/figure_main_comparison.png', 'figure_main_comparison.png')
    assets['roc'] = copy_or_link_asset('outputs/figures/figure_pairwise_roc_curve.png', 'figure_pairwise_roc_curve.png')
    assets['pr'] = copy_or_link_asset('outputs/figures/figure_pairwise_pr_curve.png', 'figure_pairwise_pr_curve.png')
    assets['calibration'] = copy_or_link_asset('outputs/figures/figure_confidence_calibration.png', 'figure_confidence_calibration.png')
    assets['generalization'] = copy_or_link_asset('outputs/figures/figure_generalization_combined.png', 'figure_generalization_combined.png')
    return assets


def add_png_content_type(content_types_path: Path) -> None:
    tree = ET.parse(content_types_path)
    root = tree.getroot()
    existing = {el.attrib.get('Extension') for el in root.findall('ct:Default', NS_CT)}
    if 'png' not in existing:
        ET.SubElement(root, '{%s}Default' % NS_CT['ct'], {'Extension': 'png', 'ContentType': 'image/png'})
    tree.write(content_types_path, encoding='UTF-8', xml_declaration=True)


def make_presentation_xml(num_slides: int) -> str:
    slide_entries = ''.join(
        f'<p:sldId id="{256 + i}" r:id="rId{14 + i}"/>' for i in range(num_slides)
    )
    return (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" autoCompressPictures="0">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147484112" r:id="rId4"/></p:sldMasterIdLst>'
        '<p:notesMasterIdLst><p:notesMasterId r:id="rId6"/></p:notesMasterIdLst>'
        '<p:handoutMasterIdLst><p:handoutMasterId r:id="rId7"/></p:handoutMasterIdLst>'
        f'<p:sldIdLst>{slide_entries}</p:sldIdLst>'
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '<p:defaultTextStyle>'
        '<a:defPPr><a:defRPr lang="zh-CN"/></a:defPPr>'
        '<a:lvl1pPr marL="0" algn="l" defTabSz="914400" rtl="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1">'
        '<a:defRPr sz="1800" kern="1200"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
        '<a:latin typeface="Aptos"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Aptos"/></a:defRPr></a:lvl1pPr>'
        '</p:defaultTextStyle>'
        '</p:presentation>'
    )


def make_presentation_rels(num_slides: int) -> str:
    pre = [
        ('rId1', 'customXml', '../customXml/item1.xml'),
        ('rId2', 'customXml', '../customXml/item2.xml'),
        ('rId3', 'customXml', '../customXml/item3.xml'),
        ('rId4', 'slideMaster', 'slideMasters/slideMaster1.xml'),
        ('rId6', 'notesMaster', 'notesMasters/notesMaster1.xml'),
        ('rId7', 'handoutMaster', 'handoutMasters/handoutMaster1.xml'),
        ('rId8', 'presProps', 'presProps.xml'),
        ('rId9', 'viewProps', 'viewProps.xml'),
        ('rId10', 'theme', 'theme/theme1.xml'),
        ('rId11', 'tableStyles', 'tableStyles.xml'),
        ('rId12', 'http://schemas.microsoft.com/office/2015/10/relationships/revisionInfo', 'revisionInfo.xml'),
        ('rId13', 'http://schemas.microsoft.com/office/2018/10/relationships/authors', 'authors.xml'),
    ]
    rel_lines = []
    for rid, typ, target in pre:
        rel_type = typ if typ.startswith('http') else f'http://schemas.openxmlformats.org/officeDocument/2006/relationships/{typ}'
        rel_lines.append(f'<Relationship Id="{rid}" Type="{rel_type}" Target="{target}"/>')
    for i in range(num_slides):
        rel_lines.append(
            f'<Relationship Id="rId{14 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/slide{i + 1}.xml"/>'
        )
    return (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + ''.join(rel_lines) +
        '</Relationships>'
    )


def clean_content_types(content_types_path: Path, num_slides: int) -> None:
    tree = ET.parse(content_types_path)
    root = tree.getroot()
    for el in list(root.findall('ct:Override', NS_CT)):
        part = el.attrib.get('PartName', '')
        if part.startswith('/ppt/slides/slide'):
            name = part.split('slide')[-1].split('.xml')[0]
            try:
                idx = int(name)
            except ValueError:
                continue
            if idx > num_slides:
                root.remove(el)
    # ensure slide overrides 1..num_slides exist
    existing = {el.attrib.get('PartName') for el in root.findall('ct:Override', NS_CT)}
    for i in range(1, num_slides + 1):
        part = f'/ppt/slides/slide{i}.xml'
        if part not in existing:
            ET.SubElement(root, '{%s}Override' % NS_CT['ct'], {
                'PartName': part,
                'ContentType': 'application/vnd.openxmlformats-officedocument.presentationml.slide+xml'
            })
    tree.write(content_types_path, encoding='UTF-8', xml_declaration=True)
    add_png_content_type(content_types_path)


def font_rpr(size_pt: int, color: str = DARK, bold: bool = False, font: str = 'Aptos', ea_font: str = 'Microsoft YaHei', mono: bool = False) -> str:
    sz = size_pt * 100
    latin = 'Courier New' if mono else font
    ea = ea_font if not mono else 'Microsoft YaHei'
    b = ' b="1"' if bold else ''
    return (
        f'<a:rPr lang="zh-CN" sz="{sz}"{b}>'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'<a:latin typeface="{latin}"/><a:ea typeface="{ea}"/><a:cs typeface="{latin}"/>'
        f'</a:rPr>'
    )


def paragraph(text: str, size: int = 20, color: str = DARK, bold: bool = False, align: str = 'l', mono: bool = False) -> str:
    esc = escape(text)
    rpr = font_rpr(size, color=color, bold=bold, mono=mono)
    end = font_rpr(size, color=color, bold=bold, mono=mono).replace('a:rPr', 'a:endParaRPr')
    return f'<a:p><a:pPr algn="{align}"/>' + f'<a:r>{rpr}<a:t>{esc}</a:t></a:r>{end}</a:p>'


def textbox(shape_id: int, x: int, y: int, cx: int, cy: int, paragraphs_xml: str,
            fill: str | None = None, line: str | None = None, name: str = 'TextBox') -> str:
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    line_xml = f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
    return (
        '<p:sp>'
        '<p:nvSpPr>'
        f'<p:cNvPr id="{shape_id}" name="{escape(name)} {shape_id}"/>'
        '<p:cNvSpPr txBox="1"/>'
        '<p:nvPr/>'
        '</p:nvSpPr>'
        '<p:spPr>'
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="roundRect"><a:avLst/></a:prstGeom>'
        f'{fill_xml}{line_xml}'
        '</p:spPr>'
        '<p:txBody>'
        '<a:bodyPr wrap="square" lIns="91440" tIns="68580" rIns="91440" bIns="68580" anchor="t"><a:spAutoFit/></a:bodyPr>'
        '<a:lstStyle/>'
        f'{paragraphs_xml}'
        '</p:txBody>'
        '</p:sp>'
    )


def rect(shape_id: int, x: int, y: int, cx: int, cy: int, fill: str, name: str = 'Rect') -> str:
    return (
        '<p:sp>'
        '<p:nvSpPr>'
        f'<p:cNvPr id="{shape_id}" name="{escape(name)} {shape_id}"/>'
        '<p:cNvSpPr/><p:nvPr/>'
        '</p:nvSpPr>'
        '<p:spPr>'
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        '<a:ln><a:noFill/></a:ln>'
        '</p:spPr>'
        '<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>'
        '</p:sp>'
    )


def picture(shape_id: int, x: int, y: int, cx: int, cy: int, rid: str, name: str = 'Picture') -> str:
    return (
        '<p:pic>'
        '<p:nvPicPr>'
        f'<p:cNvPr id="{shape_id}" name="{escape(name)} {shape_id}"/>'
        '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>'
        '<p:nvPr/>'
        '</p:nvPicPr>'
        '<p:blipFill>'
        f'<a:blip r:embed="{rid}"/>'
        '<a:stretch><a:fillRect/></a:stretch>'
        '</p:blipFill>'
        '<p:spPr>'
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        '</p:spPr>'
        '</p:pic>'
    )


def make_slide(shapes: list[str]) -> str:
    return (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/>'
        + ''.join(shapes) +
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def title_shapes(title: str, subtitle: str | None = None, page_no: int | None = None) -> list[str]:
    shapes: list[str] = []
    sid = 2
    shapes.append(rect(sid, 0, 0, SLIDE_W, inch(0.18), BLUE, 'TopBar')); sid += 1
    shapes.append(textbox(sid, inch(0.55), inch(0.32), inch(10.8), inch(0.65), paragraph(title, size=24, color=DARK, bold=True), name='Title')); sid += 1
    if subtitle:
        shapes.append(textbox(sid, inch(0.58), inch(0.88), inch(11.0), inch(0.35), paragraph(subtitle, size=11, color=GRAY), name='Subtitle')); sid += 1
    if page_no is not None:
        shapes.append(textbox(sid, inch(12.35), inch(0.25), inch(0.5), inch(0.3), paragraph(str(page_no), size=10, color=GRAY, align='r'), name='PageNo')); sid += 1
    shapes.append(rect(sid, inch(0.55), inch(1.08), inch(1.2), inch(0.035), BLUE, 'TitleRule'))
    return shapes


def slide_rels(layout_target: str, image_targets: list[str]) -> str:
    rels = [
        f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="{layout_target}"/>'
    ]
    for idx, target in enumerate(image_targets, start=2):
        rels.append(
            f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
        )
    return (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + ''.join(rels) + '</Relationships>'
    )


def build_slides(assets: dict[str, Path]) -> tuple[list[str], list[str], list[str]]:
    main_table = load_csv('outputs/tables/table_main_results.csv')
    pairwise = load_csv('outputs/tables/table_pairwise_model_comparison.csv')
    sig = load_csv('outputs/tables/table_statistical_significance.csv')
    conf = load_csv('outputs/tables/table_confidence_bins.csv')
    ranking = load_csv('outputs/tables/table_ranking_analysis.csv')
    loo_json = json.loads(current_or_copy('outputs/phase5/generalization/generalization_summary.json').read_text(encoding='utf-8'))
    domain_curve = load_csv('outputs/phase5/generalization/domain_adaptation_curve.csv')

    sa = main_table.loc[main_table['method'] == 'sa_ccr'].iloc[0]
    hm = main_table.loc[main_table['method'] == 'heuristic_merge'].iloc[0]
    semisup = pairwise.loc[(pairwise['model_name'] == 'lightgbm_semisup') & (pairwise['split'] == 'test')].iloc[0]
    sig_strict = sig.loc[(sig['baseline_method'] == 'heuristic_merge') & (sig['metric'] == 'strict_f1')].iloc[0]
    sig_relaxed = sig.loc[(sig['baseline_method'] == 'heuristic_merge') & (sig['metric'] == 'relaxed_f1')].iloc[0]
    high_bin = conf.loc[conf['confidence_bin'] == '0.8-1.0'].iloc[0]
    top5 = ranking.loc[ranking['top_k'] == 5].iloc[0]

    slide_xmls: list[str] = []
    slide_rels_xml: list[str] = []
    notes: list[str] = []

    # Slide 1
    shapes = [rect(2, 0, 0, SLIDE_W, SLIDE_H, 'FFFFFF', 'Bg')]
    shapes.append(rect(3, inch(0.55), inch(0.9), inch(0.22), inch(3.9), BLUE, 'AccentBar'))
    shapes.append(textbox(4, inch(1.05), inch(1.15), inch(10.9), inch(1.8),
                          paragraph('SA-CCR：结构感知与冲突约束驱动的', size=28, color=DARK, bold=True) +
                          paragraph('科学文献跨片段实验事件重建', size=30, color=DARK, bold=True),
                          name='CoverTitle'))
    shapes.append(textbox(5, inch(1.08), inch(3.25), inch(9.8), inch(1.0),
                          paragraph('项目汇报 PPT', size=18, color=BLUE, bold=True) +
                          paragraph('覆盖最新实验、图表、泛化分析与论文资产', size=16, color=GRAY) +
                          paragraph('自动生成日期：2026-04-15', size=14, color=GRAY),
                          fill='F8FAFC', line='CBD5E1', name='CoverSub'))
    shapes.append(textbox(6, inch(10.45), inch(5.95), inch(2.2), inch(0.5), paragraph('第 1 页', size=11, color=GRAY, align='r'), name='Page'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第1页 封面\n建议时长：20秒\n讲稿：这部分先用一句话定义项目。SA-CCR 不是单纯的抽取模型，而是一套从文献解析、片段抽取、链接、聚类到事件导出的完整重建框架。今天重点汇报三件事：任务是什么、方法为什么有效、实验结果说明了什么。\n')

    # Slide 2
    shapes = title_shapes('研究背景与问题定义', '为什么需要做跨片段实验事件重建', 2)
    left = (
        paragraph('研究背景', size=18, color=BLUE, bold=True) +
        paragraph('• 同一实验事件的信息分散在摘要、方法、结果和表格中', size=16, color=DARK) +
        paragraph('• 人工整合成本高，难以支撑规模化知识库构建', size=16, color=DARK) +
        paragraph('• 传统字段抽取只能拿到碎片，难以恢复完整实验单元', size=16, color=DARK)
    )
    right = (
        paragraph('核心难点', size=18, color=ORANGE, bold=True) +
        paragraph('• 语义碎片化：同一变量跨段描述、跨章节出现', size=16, color=DARK) +
        paragraph('• 弱监督噪声：伪标签来源不同，可靠性不同', size=16, color=DARK) +
        paragraph('• 全局一致性：pairwise 高分不等于事件级合理合并', size=16, color=DARK) +
        paragraph('• 评价张力：strict 边界精度与 relaxed 覆盖率往往冲突', size=16, color=DARK)
    )
    shapes.append(textbox(6, inch(0.7), inch(1.45), inch(5.75), inch(4.2), left, fill='F8FAFC', line='CBD5E1'))
    shapes.append(textbox(7, inch(6.85), inch(1.45), inch(5.75), inch(4.2), right, fill='FFF7ED', line='FED7AA'))
    shapes.append(textbox(8, inch(0.95), inch(6.0), inch(11.7), inch(0.65),
                          paragraph('任务定义：输入为同一论文的片段集合，输出为“事件级支持块 + 结构化字段”的完整实验记录。', size=16, color=DARK, bold=True),
                          fill='EAF3FB', line='BFDBFE'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第2页 研究背景与问题定义\n建议时长：1分钟\n讲稿：这一页要明确任务场景。现有科学论文里的实验信息并不是连续描述的，条件和结果常常分散在不同段落甚至不同章节。项目要解决的不是句级字段识别，而是把这些片段重新组织成事件级实验记录。主要难点包括碎片化、弱监督噪声、聚类一致性和 strict 与 relaxed 指标之间的张力。\n')

    # Slide 3
    shapes = title_shapes('数据规模与评测设置', '上游大语料 + 下游事件级精标评测集', 3)
    shapes.append(picture(6, inch(0.55), inch(1.45), inch(5.8), inch(4.8), 'rId2', 'DatasetFigure'))
    right_text = (
        paragraph('当前数据与协议', size=18, color=BLUE, bold=True) +
        paragraph('• 上游语料：100 篇论文，9703 个 chunk，2971 个高置信片段，覆盖 98 篇论文', size=16, color=DARK) +
        paragraph('• 事件级评测集：10 篇论文，22 个 gold 事件', size=16, color=DARK) +
        paragraph('• Pairwise 公平比较：train/dev/test = 182 / 121 / 193', size=16, color=DARK) +
        paragraph('• 测试正样本仅 15 对，说明任务具有低资源和高结构依赖特征', size=16, color=DARK) +
        paragraph('• 评价指标：strict / relaxed F1、closure、over-merge、under-merge', size=16, color=DARK)
    )
    shapes.append(textbox(7, inch(6.7), inch(1.55), inch(5.55), inch(4.9), right_text, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image100.png']))
    notes.append('第3页 数据规模与评测设置\n建议时长：1分钟\n讲稿：这里要把数据分成两层讲。第一层是上游大语料，用来支撑 LLM 抽取、候选构建和弱监督扩展。第二层是下游精标事件级评测集，用来严谨评估重建质量。测试正样本很少，意味着这个任务本质上是低资源的，因此结构先验和样本效率非常关键。\n')

    # Slide 4
    shapes = title_shapes('Phase1 到 Phase5 的总流程', '从文献解析到图表、论文与汇报资产的完整链条', 4)
    shapes.append(picture(6, inch(0.55), inch(1.35), inch(12.2), inch(5.3), 'rId2', 'Pipeline'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image101.png']))
    notes.append('第4页 五阶段总流程\n建议时长：1分钟\n讲稿：这页是总框架图。Phase1 做文献解析和片段抽取，Phase2 做 pairwise 链接学习，Phase3 做冲突约束聚类，Phase4 做事件导出和归一化，Phase5 则是评测、图表和论文资产生成。也就是说，这个项目不是一个孤立模型，而是一条完整研究流水线。\n')

    # Slide 5
    shapes = title_shapes('方法核心与创新点', '结构感知、加权半监督、冲突约束与分段式证据选择', 5)
    cards = [
        ('结构感知 Pairwise 链接', ['same_chunk / chunk_distance', 'same_anchor / same_strain / same_substrate', 'condition-result complementarity'], 'EAF3FB', BLUE),
        ('伪标签来源差异化加权', ['gold、teacher pseudo、event-silver pseudo 分开赋权', '冲突伪标签做裁剪和冲突裁决', '提升训练稳定性与边界质量'], 'EEF9F1', GREEN),
        ('冲突约束聚类', ['anchor gate 限制高风险连接', 'hard strain/substrate conflict 拆分不合理簇', '避免生物学上错误合并'], 'FFF7ED', ORANGE),
        ('事件导出与 segment_topk', ['按连续段选择支持块', '平衡证据覆盖与边界精度', '输出质量评分与保留判定'], 'F4EEFF', PURPLE),
    ]
    sid = 6
    pos = [(0.65, 1.55), (6.65, 1.55), (0.65, 4.0), (6.65, 4.0)]
    for (title, lines, fill, accent_color), (x, y) in zip(cards, pos):
        body = paragraph(title, size=17, color=accent_color, bold=True)
        for line in lines:
            body += paragraph(f'• {line}', size=15, color=DARK)
        shapes.append(textbox(sid, inch(x), inch(y), inch(5.1), inch(1.85), body, fill=fill, line='CBD5E1'))
        sid += 1
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第5页 方法核心与创新点\n建议时长：1分20秒\n讲稿：这里把方法拆成四个真正有贡献的部分。第一是结构感知链接，不只看语义，还显式建模结构关系。第二是伪标签来源加权，这是方法里最有辨识度的创新点。第三是冲突约束聚类，确保事件结果在菌株和底物层面保持一致。第四是 segment_topk，用来控制支持块边界，避免一味扩大证据范围。\n')

    # Slide 6
    shapes = title_shapes('核心数学建模', '创新公式集中在加权训练目标、聚类约束与证据段选择', 6)
    formula_block = (
        paragraph('1) 加权训练目标', size=18, color=BLUE, bold=True) +
        paragraph('L(theta) = sum_n w_n * BCE(y_n, p_n)', size=16, color=DARK, mono=True) +
        paragraph('2) Event-silver 正伪标签权重（核心创新）', size=18, color=BLUE, bold=True) +
        paragraph('w_E+ = clip(0.12 + 0.18*min(c,6)/6 + 0.10*a + 0.08*u + 0.08*d + 0.17*s - 0.06*I(c>=8), 0.12, 0.60)', size=13, color=DARK, mono=True) +
        paragraph('3) 候选边过滤', size=18, color=BLUE, bold=True) +
        paragraph('E* = {(i,j) | p_ij >= tau, dist_ij <= D, g_ij = 1}', size=16, color=DARK, mono=True) +
        paragraph('4) 分段式支持块选择', size=18, color=BLUE, bold=True) +
        paragraph('Gamma* = argmax [n_res, n_anchor, sum s_ch, max s_ch, -span, -|Gamma-k|]', size=15, color=DARK, mono=True)
    )
    explain_block = (
        paragraph('变量解释', size=18, color=ORANGE, bold=True) +
        paragraph('• c: 候选簇规模；a: 同锚点；u: 同块；d: 条件-结果互补；s: 当前链接分数', size=16, color=DARK) +
        paragraph('• tau=0.65, D=6；最终边集受阈值、距离和结构门控共同控制', size=16, color=DARK) +
        paragraph('• segment_topk 不是简单保留所有支持块，而是选择最优连续证据段', size=16, color=DARK) +
        paragraph('• 这一页要强调：创新不在 LightGBM 本身，而在权重、约束和导出策略的组合', size=16, color=DARK)
    )
    shapes.append(textbox(6, inch(0.65), inch(1.55), inch(7.4), inch(4.95), formula_block, fill='F8FAFC', line='CBD5E1'))
    shapes.append(textbox(7, inch(8.25), inch(1.55), inch(4.4), inch(4.95), explain_block, fill='FFF7ED', line='FED7AA'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第6页 核心数学建模\n建议时长：1分20秒\n讲稿：这页重点只讲四个式子。第一个是总损失函数，说明样本权重是整个训练目标的一部分。第二个是 event-silver 正伪标签权重，这是你要突出的方法创新。第三个是候选边过滤，表明聚类前有结构门控。第四个是支持块选择目标，它解释了为什么模型可以在边界精度和覆盖之间做权衡。\n')

    # Slide 7
    shapes = title_shapes('主结果：事件级重建性能', 'SA-CCR 在 strict 与 relaxed 两个核心指标上均明显优于主要基线', 7)
    shapes.append(picture(6, inch(0.55), inch(1.45), inch(7.4), inch(4.6), 'rId2', 'MainComparison'))
    right = (
        paragraph('关键结果', size=18, color=BLUE, bold=True) +
        paragraph(f'• SA-CCR: strict F1 = {sa["strict_f1"]:.4f}', size=16, color=DARK) +
        paragraph(f'• SA-CCR: relaxed F1 = {sa["relaxed_f1"]:.4f}', size=16, color=DARK) +
        paragraph(f'• SA-CCR: closure = {sa["closure_rate"]:.4f}', size=16, color=DARK) +
        paragraph(f'• 相对 HeuristicMerge: strict +{sa["strict_f1"] - hm["strict_f1"]:.4f}', size=16, color=GREEN, bold=True) +
        paragraph(f'• 相对 HeuristicMerge: relaxed +{sa["relaxed_f1"] - hm["relaxed_f1"]:.4f}', size=16, color=GREEN, bold=True) +
        paragraph(f'• 统计支持: strict p={sig_strict["p_one_sided_improvement"]:.4f}, relaxed p={sig_relaxed["p_one_sided_improvement"]:.4f}', size=15, color=DARK)
    )
    shapes.append(textbox(7, inch(8.2), inch(1.55), inch(4.4), inch(4.7), right, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image102.png']))
    notes.append('第7页 主结果\n建议时长：1分钟\n讲稿：这里直接给核心结论。SA-CCR 在事件级 strict F1 和 relaxed F1 上都优于 HeuristicMerge。strict F1 提升约 0.20，relaxed F1 提升约 0.25，而且都有统计支持。讲这一页时要强调：改进不是局部偶然波动，而是在跨论文配对检验下仍成立。\n')

    # Slide 8
    shapes = title_shapes('Pairwise 层结果：链接器本身已经很强', '事件级误差更多来自聚类与边界选择，而不是 pairwise 完全分不开', 8)
    shapes.append(picture(6, inch(0.6), inch(1.4), inch(5.8), inch(3.1), 'rId2', 'ROC'))
    shapes.append(picture(7, inch(6.8), inch(1.4), inch(5.8), inch(3.1), 'rId3', 'PR'))
    summary = (
        paragraph('公平比较结论', size=18, color=BLUE, bold=True) +
        paragraph(f'• LightGBM-SemiSup(test): P={semisup["precision"]:.4f}, R={semisup["recall"]:.4f}, F1={semisup["f1"]:.4f}', size=16, color=DARK) +
        paragraph(f'• ROC-AUC={semisup["roc_auc"]:.4f}, PR-AUC={semisup["pr_auc"]:.4f}', size=16, color=DARK) +
        paragraph('• 说明链接层排序和判别能力已经很扎实', size=16, color=DARK) +
        paragraph('• 因此后续优化重点应放在 cluster 边界、冲突拆分和事件导出', size=16, color=DARK)
    )
    shapes.append(textbox(8, inch(0.75), inch(4.85), inch(11.9), inch(1.35), summary, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image103.png', '../media/image104.png']))
    notes.append('第8页 Pairwise 层结果\n建议时长：1分钟\n讲稿：这一页非常重要，因为它能解释系统误差来自哪里。半监督链接器在同一测试划分上已经达到 0.9655 的 F1，这意味着 pairwise 层不是主要短板。真正更难的是如何把局部高分链接组织成全局合理的事件簇，并且把支持块边界裁得足够准。\n')

    # Slide 9
    shapes = title_shapes('结构消融与配置权衡', 'Anchor gate 和 conflict split 是维持性能与闭包质量的关键组件', 9)
    shapes.append(picture(6, inch(0.6), inch(1.4), inch(7.25), inch(4.8), 'rId2', 'Ablation'))
    txt = (
        paragraph('关键观察', size=18, color=BLUE, bold=True) +
        paragraph('• 去掉 anchor gate 后 strict F1 降到 0.1678，说明实体锚点是一阶结构偏置', size=16, color=DARK) +
        paragraph('• 去掉 conflict split 后 closure 降到 0.4595，说明冲突拆分对簇一致性不可替代', size=16, color=DARK) +
        paragraph('• StrictProfile 更适合边界精确优先；BalancedProfile 更适合事件覆盖优先', size=16, color=DARK) +
        paragraph('• 这说明系统不是“单一最优配置”，而是存在可控应用取舍', size=16, color=DARK)
    )
    shapes.append(textbox(7, inch(8.05), inch(1.55), inch(4.45), inch(4.75), txt, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image105.png']))
    notes.append('第9页 消融与配置权衡\n建议时长：1分10秒\n讲稿：这页用来回答“方法为什么有效”。最强结论有两条：第一，anchor gate 一去掉，strict F1 就明显下滑；第二，conflict split 一去掉，closure 直接掉很多。说明你的改进不是靠调参堆出来的，而是结构模块本身有贡献。同时，strict 和 balanced 两套配置给了你面对不同应用场景的调节空间。\n')

    # Slide 10
    shapes = title_shapes('置信度校准与人机协同价值', '高置信事件更可靠，适合 Top-K 优先审核与知识库构建流程', 10)
    shapes.append(picture(6, inch(0.6), inch(1.4), inch(7.0), inch(4.7), 'rId2', 'Calibration'))
    txt = (
        paragraph('可用性结论', size=18, color=BLUE, bold=True) +
        paragraph(f'• 高置信区间(0.8-1.0) relaxed 命中率 = {high_bin["relaxed_hit_rate"]:.4f}', size=16, color=DARK) +
        paragraph(f'• Top-5 候选事件 relaxed 命中率 = {top5["relaxed_hit_rate"]:.4f}', size=16, color=DARK) +
        paragraph('• 分数不仅用于自动重建，也适合“先审高价值候选”', size=16, color=DARK) +
        paragraph('• 对实际部署而言，这一点比单纯报 F1 更有工程意义', size=16, color=DARK)
    )
    shapes.append(textbox(7, inch(8.0), inch(1.6), inch(4.55), inch(4.6), txt, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image106.png']))
    notes.append('第10页 置信度校准与人机协同\n建议时长：50秒\n讲稿：这里要强调工程落地价值。高置信分箱和 Top-K 排序都显示，模型输出的分数是有意义的，因此系统不仅能自动产出事件，还能把最值得人工审核的候选优先呈现出来。这个能力对于低资源领域非常关键，因为它能显著降低人工复核成本。\n')

    # Slide 11
    shapes = title_shapes('泛化与样本效率', '跨论文排序能力强，少样本适应快，但固定阈值下存在阈值敏感性', 11)
    shapes.append(picture(6, inch(0.55), inch(1.35), inch(12.0), inch(4.45), 'rId2', 'Generalization'))
    domain_100 = float(domain_curve.loc[domain_curve['n_target_samples'] == 100, 'f1_score'].iloc[0])
    domain_200 = float(domain_curve.loc[domain_curve['n_target_samples'] == 200, 'f1_score'].iloc[0])
    domain_500 = float(domain_curve.loc[domain_curve['n_target_samples'] == 500, 'f1_score'].iloc[0])
    bottom = (
        paragraph(f'• Leave-One-Out 平均 AUC = {loo_json["leave_one_out"]["mean_auc"]:.3f}：说明模型对候选对的排序能力强', size=15, color=DARK) +
        paragraph(f'• 默认阈值下平均 F1 = {loo_json["leave_one_out"]["mean_f1"]:.3f}：说明跨论文时需要阈值校准', size=15, color=DARK) +
        paragraph(f'• 目标域样本 100 / 200 / 500 时，F1 = {domain_100:.3f} / {domain_200:.3f} / {domain_500:.3f}', size=15, color=DARK)
    )
    shapes.append(textbox(7, inch(0.75), inch(5.95), inch(11.7), inch(0.55), bottom, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image107.png']))
    notes.append('第11页 泛化与样本效率\n建议时长：1分钟\n讲稿：这页的表述要严格。不要直接说泛化 F1 很高，因为默认阈值下 F1 很低。正确的说法是：跨论文 AUC 很高，说明排序能力可以迁移；同时领域自适应曲线显示，加入少量目标域样本后性能提升非常快。这支撑了“样本效率高、可少样本迁移”的结论。\n')

    # Slide 12
    shapes = title_shapes('误差分析与当前主要瓶颈', '主要问题是边界外扩/收缩，而不是完全找不到相关事件', 12)
    shapes.append(picture(6, inch(0.7), inch(1.65), inch(4.8), inch(3.7), 'rId2', 'ErrorBreakdown'))
    err_text = (
        paragraph('误差分解', size=18, color=BLUE, bold=True) +
        paragraph('• 22 个 gold 事件中：strict 命中 12 个，relaxed 命中 17 个', size=16, color=DARK) +
        paragraph('• strict 失败中，近似命中 5 个，完全失配 5 个', size=16, color=DARK) +
        paragraph('• 近似命中可再分为边界外扩 2 个、边界收缩 3 个', size=16, color=DARK) +
        paragraph('• 结论：当前瓶颈是跨块边界裁剪不够准，而不是完全检索不到事件', size=16, color=DARK, bold=True) +
        paragraph('• 下一步优化方向：自适应阈值、更强负约束、发酵模式等更细粒度特征', size=16, color=DARK)
    )
    shapes.append(textbox(7, inch(5.9), inch(1.45), inch(6.55), inch(4.7), err_text, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', ['../media/image108.png']))
    notes.append('第12页 误差分析\n建议时长：1分钟\n讲稿：这里的重点是口径。你要说明当前系统并不是经常完全失败，更多时候是“找到了对的事件，但边界没裁准”。这比单纯说 F1 不高更准确，也更有利于后续论文讨论，因为它指出了下一步最合理的优化方向。\n')

    # Slide 13
    shapes = title_shapes('项目产出与可交付物', '当前仓库已经覆盖代码、表格、图像、双语论文和汇报资产', 13)
    left = (
        paragraph('工程与实验资产', size=18, color=BLUE, bold=True) +
        paragraph('• 完整代码链路：Phase1 到 Phase5 脚本、配置和结果目录', size=16, color=DARK) +
        paragraph('• 结果表：主结果、扩展消融、显著性、配置权衡、置信度、Top-K', size=16, color=DARK) +
        paragraph('• 图像：主结果、ROC/PR、校准、泛化、流程图、误差分解', size=16, color=DARK) +
        paragraph('• 可复现输出：pred event registry、cluster membership、anomaly report', size=16, color=DARK)
    )
    right = (
        paragraph('论文与汇报资产', size=18, color=ORANGE, bold=True) +
        paragraph('• 中文/英文主稿：TeX、PDF、Word', size=16, color=DARK) +
        paragraph('• 方法、引言、实验设置、结果讨论均已拆分成独立章节文件', size=16, color=DARK) +
        paragraph('• 现已补充新版 PPT 与逐页讲稿，可直接用于组会/答辩汇报', size=16, color=DARK) +
        paragraph('• 适合下一步继续做投稿整理、图表精修和参考文献补全', size=16, color=DARK)
    )
    shapes.append(textbox(6, inch(0.7), inch(1.55), inch(5.85), inch(4.7), left, fill='F8FAFC', line='CBD5E1'))
    shapes.append(textbox(7, inch(6.8), inch(1.55), inch(5.85), inch(4.7), right, fill='FFF7ED', line='FED7AA'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第13页 项目产出与可交付物\n建议时长：40秒\n讲稿：这一页用来体现工程成熟度。现在这个项目已经不只是实验脚本，而是完整研究资产：有方法、有数据、有结果表、有图、有中英文主稿，也有汇报材料。这样讲的好处是能把工作定位为一项完整研究工程，而不是零散试验。\n')

    # Slide 14
    shapes = title_shapes('结论与汇报口径', '建议对外统一强调“结构化重建框架”而不是“单点模型”', 14)
    conclusion = (
        paragraph('结论 1', size=18, color=BLUE, bold=True) +
        paragraph('SA-CCR 将片段抽取、链接、冲突聚类和事件导出统一为完整事件重建框架。', size=16, color=DARK) +
        paragraph('结论 2', size=18, color=BLUE, bold=True) +
        paragraph('主结果显示 strict / relaxed 两个核心指标均优于主要启发式基线，且有统计支持。', size=16, color=DARK) +
        paragraph('结论 3', size=18, color=BLUE, bold=True) +
        paragraph('新增泛化与样本效率实验说明该方法适合低资源科学文献场景。', size=16, color=DARK) +
        paragraph('建议口径', size=18, color=ORANGE, bold=True) +
        paragraph('对外汇报时要突出：创新点在“伪标签加权 + 结构门控 + 冲突约束 + 分段证据选择”的组合，而不是基础分类器本身。', size=16, color=DARK)
    )
    shapes.append(textbox(6, inch(0.95), inch(1.55), inch(11.2), inch(4.9), conclusion, fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第14页 结论与汇报口径\n建议时长：50秒\n讲稿：结尾要回到整体定位。这个项目最适合被表述成“面向科学文献知识重建的结构化框架”，而不是一个单独分类器。真正能支撑论文和答辩的，是主结果、消融、显著性、泛化和工程可交付物形成的闭环。\n')

    # Slide 15
    shapes = [rect(2, 0, 0, SLIDE_W, SLIDE_H, 'FFFFFF', 'Bg')]
    shapes.append(rect(3, 0, 0, SLIDE_W, inch(0.18), BLUE, 'TopBar'))
    shapes.append(textbox(4, inch(1.0), inch(1.9), inch(10.8), inch(1.4), paragraph('感谢聆听', size=30, color=DARK, bold=True, align='c') + paragraph('Questions?', size=24, color=BLUE, bold=True, align='c'), name='Thanks'))
    shapes.append(textbox(5, inch(3.1), inch(4.2), inch(7.0), inch(0.8), paragraph('PPT、图表与逐页讲稿已同步生成到 outputs/ 目录。', size=16, color=GRAY, align='c'), fill='F8FAFC', line='CBD5E1'))
    slide_xmls.append(make_slide(shapes))
    slide_rels_xml.append(slide_rels('../slideLayouts/slideLayout59.xml', []))
    notes.append('第15页 Q&A\n建议时长：10秒\n讲稿：最后一页简洁收束即可，提示提问。\n')

    return slide_xmls, slide_rels_xml, notes


def write_notes(notes: list[str]) -> None:
    lines = ['SA-CCR 项目汇报讲稿', '生成日期：2026-04-15', '']
    lines.extend(notes)
    OUTPUT_NOTES.write_text('\n'.join(lines), encoding='utf-8')


def generate_pptx(slide_xmls: list[str], slide_rels_xml: list[str], image_files: list[Path]) -> None:
    if not TEMPLATE_PPTX.exists():
        raise FileNotFoundError(f'Template not found: {TEMPLATE_PPTX}')

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        with zipfile.ZipFile(TEMPLATE_PPTX, 'r') as zf:
            zf.extractall(tmpdir)

        # Update package structure.
        (tmpdir / 'ppt' / 'presentation.xml').write_text(make_presentation_xml(len(slide_xmls)), encoding='utf-8')
        (tmpdir / 'ppt' / '_rels' / 'presentation.xml.rels').write_text(make_presentation_rels(len(slide_xmls)), encoding='utf-8')
        clean_content_types(tmpdir / '[Content_Types].xml', len(slide_xmls))

        slides_dir = tmpdir / 'ppt' / 'slides'
        slide_rels_dir = slides_dir / '_rels'
        media_dir = tmpdir / 'ppt' / 'media'
        slide_rels_dir.mkdir(parents=True, exist_ok=True)
        media_dir.mkdir(parents=True, exist_ok=True)

        for idx, (xml, rel_xml) in enumerate(zip(slide_xmls, slide_rels_xml), start=1):
            (slides_dir / f'slide{idx}.xml').write_text(xml, encoding='utf-8')
            (slide_rels_dir / f'slide{idx}.xml.rels').write_text(rel_xml, encoding='utf-8')

        image_name_map = [f'image{100 + i}.png' for i in range(len(image_files))]
        for src, name in zip(image_files, image_name_map):
            shutil.copyfile(src, media_dir / name)

        with zipfile.ZipFile(OUTPUT_PPTX, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(tmpdir.rglob('*')):
                if path.is_file():
                    zf.write(path, path.relative_to(tmpdir))


def main() -> None:
    configure_matplotlib_fonts()
    assets = build_assets()
    slide_xmls, slide_rels_xml, notes = build_slides(assets)
    image_files = [
        assets['dataset_scope'],
        assets['flowchart'],
        assets['main'],
        assets['roc'],
        assets['pr'],
        assets['ablation'],
        assets['calibration'],
        assets['generalization'],
        assets['error'],
    ]
    generate_pptx(slide_xmls, slide_rels_xml, image_files)
    write_notes(notes)
    print(f'PPT generated: {OUTPUT_PPTX}')
    print(f'Notes generated: {OUTPUT_NOTES}')


if __name__ == '__main__':
    main()
