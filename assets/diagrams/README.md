# PopContrast · Figure 2

[English PDF](popcontrast_overview.pdf) · [English preview](popcontrast_overview.png) · [中文 PDF](popcontrast_overview_zh.pdf) · [中文预览](popcontrast_overview_zh.png)

The upper panel estimates item references and prefix offsets from the same training histories. The lower panel traces the two decisions for a new shopper. Ordinary search would keep p and q, losing the shared path to the headphones and book. Forecasting keeps p and v. Once their identifiers are complete, calibration gives the headphones the second slot.

The worked example uses beam width two and a geometric reference with strength 0.5. Scores are illustrative and rounded. In the experiments, the correction strength comes from validation users.

The manuscript source archive includes the editable bilingual TikZ code in figures/overview/overview.tex, a transparent sheet of flat icons in figures/overview/icons.png, and the numerical check in analysis/overview_type.py. From the manuscript directory, run **make overview** to regenerate both PDFs and **make verify** to check the arithmetic and panel spacing. The figure uses Comic Neue for English labels, Fandol Kai for Chinese and TeX Gyre Pagella Math for formulas. The publication builder reads the English PDF and PNG from this folder.
