"""Create one editable RL results slide using the supplied deck's page 92."""

import argparse
import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


def replace_text(shape, text):
    first = True
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            run.text = text if first else ""
            first = False


def format_cell(cell, text, bold=False, delta=None):
    cell.text = ""
    cell.margin_left = Inches(.025)
    cell.margin_right = Inches(.025)
    cell.margin_top = Inches(.035)
    cell.margin_bottom = Inches(.035)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.fill.solid()
    cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
    paragraph = cell.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Palatino Linotype"
    run.font.size = Pt(12)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    if delta is not None:
        change = paragraph.add_run()
        change.text = f" ({delta:+.2f}%)"
        change.font.name = "Palatino Linotype"
        change.font.size = Pt(11.5)
        change.font.color.rgb = RGBColor.from_string("548235" if delta < 0 else "D62728" if delta > 0 else "000000")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--reference", type=Path, default=Path("E:/资料/组会记录/华为在线时序预测-yyj.pptx"))
    parser.add_argument("--metrics", type=Path,
                        default=root / "reports/ettm1_rl_supervised_20261206/figures/policy_metrics.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = pd.read_csv(args.metrics)
    deck = Presentation(args.reference)
    selected = deck.slides._sldIdLst[91]
    for slide_id in list(deck.slides._sldIdLst):
        if slide_id is not selected:
            deck.part.drop_rel(slide_id.rId)
            deck.slides._sldIdLst.remove(slide_id)
    slide = deck.slides[0]
    for shape in list(slide.shapes):
        if shape.has_table:
            slide.shapes._spTree.remove(shape._element)
        elif shape.has_text_frame:
            if shape.shape_id == 3:
                replace_text(shape, "强化学习更新决策的预测性能比较")
            elif shape.shape_id == 8:
                replace_text(shape, "ETTm1，context=96，horizon=24，0–20%离线训练，20–40%历史训练与验证，40–100%在线测试")
            elif shape.shape_id == 4:
                replace_text(shape, "12/6/2026")
            elif shape.shape_id == 5:
                replace_text(shape, "1")
    for method, left in (("onenet", .4166667), ("fsnet", 4.6388889), ("dsof", 8.8611111)):
        subset = metrics[(metrics.method == method) & (metrics.family == "RL")]
        baseline = subset.iloc[0]
        frozen_mae = baseline.frozen_mae
        frozen = json.loads((Path(baseline.baseline_directory) / "frozen/summary.json").read_text(encoding="utf-8"))
        values = [("Native", baseline.native_mae, baseline.native_mse),
                  ("Frozen", frozen_mae, frozen["mse"])]
        values.extend((row.label.replace("MLP", "RL"), row.mae, row.mse) for row in subset.itertuples())
        table = slide.shapes.add_table(5, 3, Inches(left), Inches(2.2222222), Inches(4.0555556), Inches(2.92)).table
        for column, width in zip(table.columns, (1.0555556, 1.5, 1.5)):
            column.width = Inches(width)
        for index, header in enumerate(("Method", "MAE", "MSE")):
            format_cell(table.cell(0, index), header, bold=True)
        best_mae = min(value[1] for value in values)
        best_mse = min(value[2] for value in values)
        for index, (label, mae, mse) in enumerate(values, 1):
            format_cell(table.cell(index, 0), label)
            format_cell(table.cell(index, 1), f"{mae:.5f}", bold=mae == best_mae,
                        delta=100 * (mae / baseline.native_mae - 1))
            format_cell(table.cell(index, 2), f"{mse:.5f}", bold=mse == best_mse,
                        delta=100 * (mse / baseline.native_mse - 1))
        for row_index, row in enumerate(table.rows):
            row.height = Inches(.44 if row_index == 0 else .62)
            for cell in row.cells:
                properties = cell._tc.get_or_add_tcPr()
                for side in ("L", "R", "T", "B"):
                    line = OxmlElement(f"a:ln{side}")
                    line.set("w", "15240" if row_index in (0, 4) else "7620")
                    if side == "T" and row_index == 0 or side == "B" and row_index in (0, 2, 4):
                        fill = OxmlElement("a:solidFill")
                        color = OxmlElement("a:srgbClr")
                        color.set("val", "000000" if row_index in (0, 4) else "B0B0B0")
                        fill.append(color)
                        line.append(fill)
                    else:
                        line.append(OxmlElement("a:noFill"))
                    properties.insert(("L", "R", "T", "B").index(side), line)
    for top, text in ((5.62, "括号为相对 Native 的误差变化，负值表示改善。每组最小值加粗。"),
                      (6.0, "FSNet 的 Native、Frozen 统一采用监督学习实验结果。")):
        shape = slide.shapes.add_textbox(Inches(.75), Inches(top), Inches(11.9), Inches(.32))
        paragraph = shape.text_frame.paragraphs[0]
        run = paragraph.add_run()
        run.text = text
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(15)
        run.font.color.rgb = RGBColor.from_string("444444")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    deck.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
