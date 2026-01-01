# The paper's source

`main.tex` compiles with `pdflatex`, `bibtex`, `pdflatex` twice. Every empirical number is a macro, `\F{key}`, defined in `facts_dec15.tex`, `facts_restored_v3.tex` or `facts_static.tex`; the first two are written by `code/paper_build/`. Files named `tab_d15_*`, `tab_v5_*`, `tab_v6_*`, `tab_y_*` and `tab_r3_*` are generated too. Comments have been removed from the source, and facts the paper doesn't print have been left out.

`WHERE_EVERYTHING_COMES_FROM.md` maps every table and figure to the result files behind it.
