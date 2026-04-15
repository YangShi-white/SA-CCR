from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape
import zipfile

import pandas as pd


ROOT = Path.cwd()
OUT_DIR = ROOT / "docs/paper_assets"

MAIN_TABLE = ROOT / "outputs/tables/table_main_results.csv"
PAIRWISE_TABLE = ROOT / "outputs/tables/table_pairwise_model_comparison.csv"
TRADEOFF_TABLE = ROOT / "outputs/tables/table_saccr_profile_tradeoff.csv"
SIG_TABLE = ROOT / "outputs/tables/table_statistical_significance.csv"
CONF_BINS = ROOT / "outputs/tables/table_confidence_bins.csv"

FIG_MAIN = ROOT / "outputs/figures/figure_main_comparison.png"
FIG_ROC = ROOT / "outputs/figures/figure_pairwise_roc_curve.png"
FIG_PR = ROOT / "outputs/figures/figure_pairwise_pr_curve.png"
FIG_CAL = ROOT / "outputs/figures/figure_confidence_calibration.png"

OUT_DOCX_CN = OUT_DIR / "manuscript_cn.docx"
OUT_DOCX_EN = OUT_DIR / "manuscript_en.docx"


def fmt(x, n=4) -> str:
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)


def load_metrics():
    main = pd.read_csv(MAIN_TABLE)
    pair = pd.read_csv(PAIRWISE_TABLE)
    trade = pd.read_csv(TRADEOFF_TABLE)
    sig = pd.read_csv(SIG_TABLE)
    conf = pd.read_csv(CONF_BINS)

    sa = main[main["method"] == "sa_ccr"].iloc[0].to_dict()
    hm = main[main["method"] == "heuristic_merge"].iloc[0].to_dict()
    cl = main[main["method"] == "chunk_local"].iloc[0].to_dict()
    ns = main[main["method"] == "no_structure"].iloc[0].to_dict()

    pair_fair = pair[
        pair["model_name"].isin(
            ["logistic_regression", "lightgbm_baseline_on_semisup_split", "lightgbm_semisup"]
        )
        & (pair["split"] == "test")
    ].copy()

    strict_profile = trade[trade["profile"] == "strict_profile"].iloc[0].to_dict()
    balanced_profile = trade[trade["profile"] == "balanced_profile"].iloc[0].to_dict()

    sig_hm = sig[
        (sig["baseline_method"] == "heuristic_merge")
        & (sig["metric"].isin(["strict_f1", "relaxed_f1"]))
    ].copy()

    return {
        "sa": sa,
        "hm": hm,
        "cl": cl,
        "ns": ns,
        "pair_fair": pair_fair,
        "strict_profile": strict_profile,
        "balanced_profile": balanced_profile,
        "sig_hm": sig_hm,
        "conf": conf,
    }


@dataclass
class DocxBuilder:
    title: str
    body: list[str] = field(default_factory=list)
    rels: list[str] = field(default_factory=list)
    media: list[tuple[str, bytes]] = field(default_factory=list)
    rid_counter: int = 1
    img_counter: int = 1
    draw_id: int = 1

    def _next_rid(self) -> str:
        rid = f"rId{self.rid_counter}"
        self.rid_counter += 1
        return rid

    def add_heading(self, text: str, level: int = 1):
        size = {1: "34", 2: "28", 3: "24"}.get(level, "24")
        p = (
            "<w:p>"
            "<w:r><w:rPr><w:b/><w:sz w:val=\"{size}\"/><w:szCs w:val=\"{size}\"/></w:rPr>"
            "<w:t xml:space=\"preserve\">{text}</w:t></w:r>"
            "</w:p>"
        ).format(size=size, text=escape(text))
        self.body.append(p)

    def add_paragraph(self, text: str, bold: bool = False, center: bool = False):
        rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
        jc = "<w:pPr><w:jc w:val=\"center\"/></w:pPr>" if center else ""
        p = f"<w:p>{jc}<w:r>{rpr}<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r></w:p>"
        self.body.append(p)

    def add_blank(self):
        self.body.append("<w:p/>")

    def add_table(self, rows: list[list[str]], col_width: int = 1800):
        ncol = len(rows[0]) if rows else 0
        grid = "".join(f"<w:gridCol w:w=\"{col_width}\"/>" for _ in range(ncol))
        tbl = [
            "<w:tbl>",
            "<w:tblPr><w:tblBorders>"
            "<w:top w:val=\"single\" w:sz=\"8\"/><w:left w:val=\"single\" w:sz=\"8\"/>"
            "<w:bottom w:val=\"single\" w:sz=\"8\"/><w:right w:val=\"single\" w:sz=\"8\"/>"
            "<w:insideH w:val=\"single\" w:sz=\"8\"/><w:insideV w:val=\"single\" w:sz=\"8\"/>"
            "</w:tblBorders></w:tblPr>",
            f"<w:tblGrid>{grid}</w:tblGrid>",
        ]
        for r, row in enumerate(rows):
            tbl.append("<w:tr>")
            for cell in row:
                rpr = "<w:rPr><w:b/></w:rPr>" if r == 0 else ""
                tbl.append(
                    f"<w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{col_width}\"/></w:tcPr>"
                    "<w:p><w:r>"
                    f"{rpr}<w:t xml:space=\"preserve\">{escape(str(cell))}</w:t>"
                    "</w:r></w:p></w:tc>"
                )
            tbl.append("</w:tr>")
        tbl.append("</w:tbl>")
        self.body.append("".join(tbl))

    def add_image(self, path: Path, caption: str, width_inch: float = 5.8):
        if not path.exists():
            self.add_paragraph(f"[Missing image] {path}")
            return
        rid = self._next_rid()
        image_name = f"image{self.img_counter}.png"
        self.img_counter += 1
        self.media.append((image_name, path.read_bytes()))
        self.rels.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{image_name}"/>'
        )
        cx = int(width_inch * 914400)
        cy = int(width_inch * 0.62 * 914400)
        docpr_id = self.draw_id
        self.draw_id += 1
        pic = f"""
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>
<wp:inline distT="0" distB="0" distL="0" distR="0" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
  <wp:extent cx="{cx}" cy="{cy}"/>
  <wp:docPr id="{docpr_id}" name="Picture{docpr_id}"/>
  <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
    <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
      <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
        <pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{image_name}"/><pic:cNvPicPr/></pic:nvPicPr>
        <pic:blipFill><a:blip r:embed="{rid}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
        <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
      </pic:pic>
    </a:graphicData>
  </a:graphic>
</wp:inline>
</w:drawing></w:r></w:p>
"""
        self.body.append(pic)
        self.add_paragraph(caption, center=True)

    def build(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document
 xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
 xmlns:v="urn:schemas-microsoft-com:vml"
 xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:w10="urn:schemas-microsoft-com:office:word"
 xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"
 xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"
 xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk"
 xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
 mc:Ignorable="w14 wp14">
  <w:body>
    {''.join(self.body)}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"""

        rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdDocProps" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
  <Relationship Id="rIdCoreProps" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rIdOfficeDoc" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

        doc_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
""" + "".join(self.rels) + "\n</Relationships>"

        content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

        core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>{escape(self.title)}</dc:title>
  <dc:creator>Codex Assistant</dc:creator>
  <cp:lastModifiedBy>Codex Assistant</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{created}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{created}</dcterms:modified>
</cp:coreProperties>"""

        app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Office Word</Application>
</Properties>"""

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("docProps/core.xml", core_xml)
            zf.writestr("docProps/app.xml", app_xml)
            for name, blob in self.media:
                zf.writestr(f"word/media/{name}", blob)


def build_main_table_cn(m):
    return [
        ["方法", "strict F1", "relaxed F1", "closure", "over-merge", "under-merge"],
        ["ChunkLocal", fmt(m["cl"]["strict_f1"]), fmt(m["cl"]["relaxed_f1"]), fmt(m["cl"]["closure_rate"]), fmt(m["cl"]["over_merge_rate"]), fmt(m["cl"]["under_merge_rate"])],
        ["HeuristicMerge", fmt(m["hm"]["strict_f1"]), fmt(m["hm"]["relaxed_f1"]), fmt(m["hm"]["closure_rate"]), fmt(m["hm"]["over_merge_rate"]), fmt(m["hm"]["under_merge_rate"])],
        ["NoStructure", fmt(m["ns"]["strict_f1"]), fmt(m["ns"]["relaxed_f1"]), fmt(m["ns"]["closure_rate"]), fmt(m["ns"]["over_merge_rate"]), fmt(m["ns"]["under_merge_rate"])],
        ["SA-CCR", fmt(m["sa"]["strict_f1"]), fmt(m["sa"]["relaxed_f1"]), fmt(m["sa"]["closure_rate"]), fmt(m["sa"]["over_merge_rate"]), fmt(m["sa"]["under_merge_rate"])],
    ]


def build_main_table_en(m):
    return [
        ["Method", "strict F1", "relaxed F1", "closure", "over-merge", "under-merge"],
        ["ChunkLocal", fmt(m["cl"]["strict_f1"]), fmt(m["cl"]["relaxed_f1"]), fmt(m["cl"]["closure_rate"]), fmt(m["cl"]["over_merge_rate"]), fmt(m["cl"]["under_merge_rate"])],
        ["HeuristicMerge", fmt(m["hm"]["strict_f1"]), fmt(m["hm"]["relaxed_f1"]), fmt(m["hm"]["closure_rate"]), fmt(m["hm"]["over_merge_rate"]), fmt(m["hm"]["under_merge_rate"])],
        ["NoStructure", fmt(m["ns"]["strict_f1"]), fmt(m["ns"]["relaxed_f1"]), fmt(m["ns"]["closure_rate"]), fmt(m["ns"]["over_merge_rate"]), fmt(m["ns"]["under_merge_rate"])],
        ["SA-CCR", fmt(m["sa"]["strict_f1"]), fmt(m["sa"]["relaxed_f1"]), fmt(m["sa"]["closure_rate"]), fmt(m["sa"]["over_merge_rate"]), fmt(m["sa"]["under_merge_rate"])],
    ]


def build_pairwise_rows(m):
    rows = [["Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    name_map = {
        "logistic_regression": "Logistic Regression",
        "lightgbm_baseline_on_semisup_split": "LightGBM Baseline",
        "lightgbm_semisup": "LightGBM-SemiSup",
    }
    for _, r in m["pair_fair"].iterrows():
        rows.append(
            [
                name_map.get(r["model_name"], r["model_name"]),
                fmt(r["precision"]),
                fmt(r["recall"]),
                fmt(r["f1"]),
                fmt(r["roc_auc"]),
                fmt(r["pr_auc"]),
            ]
        )
    return rows


def build_tradeoff_rows(m, cn: bool):
    header = ["配置", "strict F1", "relaxed F1", "closure", "over-merge", "under-merge"] if cn else ["Profile", "strict F1", "relaxed F1", "closure", "over-merge", "under-merge"]
    return [
        header,
        ["StrictProfile", fmt(m["strict_profile"]["strict_f1"]), fmt(m["strict_profile"]["relaxed_f1"]), fmt(m["strict_profile"]["closure_rate"]), fmt(m["strict_profile"]["over_merge_rate"]), fmt(m["strict_profile"]["under_merge_rate"])],
        ["BalancedProfile", fmt(m["balanced_profile"]["strict_f1"]), fmt(m["balanced_profile"]["relaxed_f1"]), fmt(m["balanced_profile"]["closure_rate"]), fmt(m["balanced_profile"]["over_merge_rate"]), fmt(m["balanced_profile"]["under_merge_rate"])],
    ]


def build_sig_rows(m, cn: bool):
    header = ["指标", "均值增量", "95% CI", "单侧 p", "Cohen's d"] if cn else ["Metric", "mean delta", "95% CI", "one-sided p", "Cohen's d"]
    rows = [header]
    for _, r in m["sig_hm"].iterrows():
        metric = "strict F1" if r["metric"] == "strict_f1" else "relaxed F1"
        rows.append(
            [
                metric,
                f"+{fmt(r['mean_delta_for_improvement'])}",
                f"[{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}]",
                fmt(r["p_one_sided_improvement"]),
                fmt(r["cohens_d"]),
            ]
        )
    return rows


def build_conf_rows(m, cn: bool):
    header = ["置信区间", "事件数", "平均置信度", "relaxed 命中率"] if cn else ["confidence bin", "events", "avg. confidence", "relaxed hit rate"]
    rows = [header]
    for _, r in m["conf"].iterrows():
        rows.append(
            [
                str(r["confidence_bin"]),
                str(int(r["n_events"])),
                fmt(r["avg_confidence_score"]),
                fmt(r["relaxed_hit_rate"]),
            ]
        )
    return rows


def build_cn_docx(m):
    title = "SA-CCR：结构感知与冲突约束驱动的乳酸发酵文献跨段实验事件重建"
    b = DocxBuilder(title=title)
    b.add_heading(title, level=1)
    b.add_paragraph("摘要", bold=True)
    b.add_paragraph(
        "针对乳酸发酵文献中实验信息跨段分散、难以直接形成可复用知识单元的问题，本文提出 SA-CCR。"
        f"在 10 篇论文、22 个 gold 事件上，balanced 配置达到 strict F1={fmt(m['sa']['strict_f1'])}、"
        f"relaxed F1={fmt(m['sa']['relaxed_f1'])}、closure rate={fmt(m['sa']['closure_rate'])}，"
        f"相较 HeuristicMerge 在 strict 和 relaxed F1 上分别提升 {fmt(m['sa']['strict_f1'] - m['hm']['strict_f1'])} 和 {fmt(m['sa']['relaxed_f1'] - m['hm']['relaxed_f1'])}。"
    )
    b.add_paragraph("关键词：跨段事件重建；文献挖掘；半监督链接；冲突约束聚类；乳酸发酵")
    b.add_blank()

    b.add_heading("1 引言", level=2)
    b.add_paragraph("发酵工艺文献中的实验信息通常分散在摘要、方法、结果、图表说明和讨论段落中，单句或单段抽取难以恢复完整事件。本文将任务定义为跨段实验事件重建，即将同一论文内分散的片段进行链接、聚类并导出事件级结构化记录。")
    b.add_paragraph("与仅依赖局部规则的方法不同，SA-CCR 同时关注弱监督可用性、结构一致性和事件级输出质量，面向知识沉淀与工艺检索等场景。")

    b.add_heading("2 相关工作", level=2)
    b.add_paragraph("现有工作主要集中在片段级字段抽取、文档级信息聚合以及弱监督扩样三条路线。前两类方法难以同时兼顾跨段覆盖与事件边界控制，后一类方法则容易受到伪标签噪声影响。")
    b.add_paragraph("本文的核心出发点是将 source-aware pseudo labeling、结构门控和冲突约束整合到统一重建框架中。")

    b.add_heading("3 方法", level=2)
    b.add_paragraph("SA-CCR 包含四个阶段：LLM 片段抽取、半监督 pairwise 链接、冲突约束聚类、事件导出与质量筛选。")
    b.add_paragraph("Pairwise 链接使用加权二分类目标，对 gold、teacher pseudo 和 event-silver pseudo 采用差异化权重；聚类阶段采用 anchor gate 与 hard conflict；事件导出阶段使用 segment_topk 抑制长距离噪声支持块。")
    b.add_paragraph("关键公式包括：L(theta)=sum_n w_n * BCE(y_n, p_n)；事件质量评分 Q(e) 由片段数、块数、产率/时间/收率/接种量等字段完整性共同决定。")

    b.add_heading("4 实验设置", level=2)
    b.add_paragraph("上游语料包含 100 篇论文、9703 个 chunk；经过片段抽取与过滤后保留 2971 个高置信片段，覆盖 98 篇论文。事件级评测集包含 10 篇论文和 22 个 gold 事件。")
    b.add_paragraph("半监督 pairwise 公平划分包含 train/dev/test 共 182/121/193 个片段对；事件级基线包括 ChunkLocal、HeuristicMerge 和 NoStructure。本文同时报告 strict/relaxed 指标、closure、over-merge、under-merge、95% CI 和配对置换检验结果。")

    b.add_heading("5 结果与讨论", level=2)
    b.add_paragraph("5.1 主结果", bold=True)
    b.add_table(build_main_table_cn(m))
    b.add_paragraph("SA-CCR 在 strict F1 和 relaxed F1 上均显著优于主要基线，说明结构先验与冲突约束对事件级重建有效。")
    b.add_image(FIG_MAIN, "图1 SA-CCR 与主基线总体对比", width_inch=5.8)

    b.add_paragraph("5.2 Pairwise 公平比较", bold=True)
    b.add_table(build_pairwise_rows(m))
    b.add_paragraph("LightGBM-SemiSup 在相同测试划分上达到最高 F1，并在不降低召回的情况下将精度提升至 1.0000。")
    b.add_image(FIG_ROC, "图2 Pairwise ROC 曲线", width_inch=5.3)
    b.add_image(FIG_PR, "图3 Pairwise PR 曲线", width_inch=5.3)

    b.add_paragraph("5.3 配置取舍与统计支持", bold=True)
    b.add_table(build_tradeoff_rows(m, cn=True))
    b.add_table(build_sig_rows(m, cn=True))
    b.add_paragraph("StrictProfile 更适合边界精确优先的场景，BalancedProfile 更适合覆盖优先的场景。相对 HeuristicMerge，strict 和 relaxed F1 的提升均获得统计支持。")

    b.add_paragraph("5.4 置信度与可用性", bold=True)
    b.add_table(build_conf_rows(m, cn=True))
    b.add_paragraph("高置信候选的 relaxed 命中率明显更高，说明输出分数可直接用于“自动抽取 + 人工复核”的排序式工作流。")
    b.add_image(FIG_CAL, "图4 事件置信度校准曲线", width_inch=5.5)

    b.add_heading("6 结论", level=2)
    b.add_paragraph("本文提出 SA-CCR，用于乳酸发酵文献中的跨段实验事件重建。结果表明，伪标签来源加权、结构门控、冲突拆分和分段式支持块选择能够形成稳定互补。")
    b.add_paragraph("后续仍需进一步抑制 over-merge，并在更大规模、跨语种、跨领域语料上验证框架的泛化能力。")
    b.build(OUT_DOCX_CN)


def build_en_docx(m):
    title = "SA-CCR: Structure-Aware Cross-Chunk Reconstruction with Conflict Constraints for Experimental Event Recovery from Lactic Acid Fermentation Literature"
    b = DocxBuilder(title=title)
    b.add_heading(title, level=1)
    b.add_paragraph("Abstract", bold=True)
    b.add_paragraph(
        "This paper proposes SA-CCR for reconstructing experimental events from fragmented evidence in lactic acid fermentation literature. "
        f"On a benchmark of 10 papers and 22 gold events, the balanced configuration achieves strict F1={fmt(m['sa']['strict_f1'])}, "
        f"relaxed F1={fmt(m['sa']['relaxed_f1'])}, and closure rate={fmt(m['sa']['closure_rate'])}, "
        f"improving over HeuristicMerge by {fmt(m['sa']['strict_f1'] - m['hm']['strict_f1'])} strict-F1 points and {fmt(m['sa']['relaxed_f1'] - m['hm']['relaxed_f1'])} relaxed-F1 points."
    )
    b.add_paragraph("Index Terms: cross-chunk event reconstruction; literature mining; semi-supervised linking; conflict-constrained clustering; lactic acid fermentation")
    b.add_blank()

    b.add_heading("1 Introduction", level=2)
    b.add_paragraph("Experimental evidence in fermentation papers is typically dispersed across abstracts, methods, results, figure captions, and discussion sections. Recovering complete event-level knowledge therefore requires document-level linking rather than local extraction alone.")
    b.add_paragraph("SA-CCR is designed to support this setting by combining weak supervision, structure-aware linking, and event-level evidence control in a single pipeline.")

    b.add_heading("2 Related Work", level=2)
    b.add_paragraph("Relevant work mainly falls into fragment-level extraction, document-level aggregation, and weakly supervised learning. Existing methods usually handle only part of the problem and often lack explicit event-level consistency constraints.")
    b.add_paragraph("The proposed method bridges this gap with source-aware pseudo-label weighting, anchor-based gating, conflict-constrained clustering, and segment-wise support selection.")

    b.add_heading("3 Methodology", level=2)
    b.add_paragraph("SA-CCR contains four stages: LLM-based fragment extraction, semi-supervised pairwise linking, conflict-constrained clustering, and event export with quality filtering.")
    b.add_paragraph("The linker is trained with a weighted BCE objective. Gold labels, teacher pseudo labels, and event-silver pseudo labels are assigned different reliability weights. Downstream clustering applies anchor gating and hard conflict constraints, while support chunks are selected with segment_topk.")
    b.add_paragraph("The event quality score Q(e) further controls final output quality using fragment counts, chunk counts, and the presence of key result-related slots.")

    b.add_heading("4 Experimental Setup", level=2)
    b.add_paragraph("The upstream corpus contains 100 papers and 9703 chunks. After extraction and filtering, 2971 high-confidence fragments are retained from 98 papers. The event-level benchmark contains 10 papers and 22 gold events.")
    b.add_paragraph("The fair semi-supervised pairwise split contains 182/121/193 train/dev/test pairs. Event-level baselines include ChunkLocal, HeuristicMerge, and NoStructure. We report strict/relaxed metrics, closure, over-merge, under-merge, confidence intervals, and paired permutation tests.")

    b.add_heading("5 Results and Discussion", level=2)
    b.add_paragraph("5.1 Main Results", bold=True)
    b.add_table(build_main_table_en(m))
    b.add_paragraph("SA-CCR substantially improves event-level accuracy over all major baselines, especially on strict and relaxed F1.")
    b.add_image(FIG_MAIN, "Figure 1. Overall comparison between SA-CCR and major baselines", width_inch=5.8)

    b.add_paragraph("5.2 Fair Pairwise Comparison", bold=True)
    b.add_table(build_pairwise_rows(m))
    b.add_paragraph("LightGBM-SemiSup achieves the best F1 on the shared test split and improves precision without reducing recall.")
    b.add_image(FIG_ROC, "Figure 2. Pairwise ROC curve", width_inch=5.3)
    b.add_image(FIG_PR, "Figure 3. Pairwise PR curve", width_inch=5.3)

    b.add_paragraph("5.3 Profile Trade-off and Statistical Support", bold=True)
    b.add_table(build_tradeoff_rows(m, cn=False))
    b.add_table(build_sig_rows(m, cn=False))
    b.add_paragraph("The strict profile is more suitable for exact boundary recovery, whereas the balanced profile is more suitable for coverage-oriented settings. The gains over HeuristicMerge are statistically supported on both strict and relaxed F1.")

    b.add_paragraph("5.4 Confidence and Practical Use", bold=True)
    b.add_table(build_conf_rows(m, cn=False))
    b.add_paragraph("Higher-confidence candidates are substantially more reliable, which makes the confidence score directly useful for ranking-based human review workflows.")
    b.add_image(FIG_CAL, "Figure 4. Calibration of event-level confidence scores", width_inch=5.5)

    b.add_heading("6 Conclusion", level=2)
    b.add_paragraph("SA-CCR provides an end-to-end solution for cross-chunk experimental event reconstruction in lactic acid fermentation literature. The combination of source-aware pseudo-label weighting, structural gating, conflict splitting, and segment-wise support selection yields clear event-level gains.")
    b.add_paragraph("Future work should focus on stronger suppression of risky cross-chunk links, strict-boundary refinement, and broader evaluation on larger multilingual and cross-domain corpora.")
    b.build(OUT_DOCX_EN)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    build_cn_docx(m)
    build_en_docx(m)
    print(f"written: {OUT_DOCX_CN}")
    print(f"written: {OUT_DOCX_EN}")


if __name__ == "__main__":
    main()
