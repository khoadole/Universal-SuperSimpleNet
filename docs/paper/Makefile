# Makefile for WACV 2026 LaTeX Template

LATEX   ?= pdflatex
BIBTEX  ?= bibtex
LATEXMK ?= latexmk
FLAGS   := -interaction=nonstopmode -halt-on-error

MAIN     := main
REBUTTAL := rebuttal

AUX_EXTS := aux bbl blg brf log out toc fls fdb_latexmk synctex.gz lof lot nav snm

.PHONY: all main rebuttal quick watch clean distclean help

all: main

main: $(MAIN).pdf

$(MAIN).pdf: $(wildcard sec/*.tex)

rebuttal: $(REBUTTAL).pdf

%.pdf: %.tex main.bib preamble.tex wacv.sty
	$(LATEX) $(FLAGS) $*.tex
	-$(BIBTEX) $*
	$(LATEX) $(FLAGS) $*.tex
	$(LATEX) $(FLAGS) $*.tex
	$(LATEX) $(FLAGS) $*.tex

quick:
	$(LATEX) $(FLAGS) $(MAIN).tex

watch:
	$(LATEXMK) -pdf -pvc $(MAIN).tex

clean:
	rm -f $(foreach ext,$(AUX_EXTS),$(MAIN).$(ext) $(REBUTTAL).$(ext))
	rm -f sec/*.aux

distclean: clean
	rm -f $(MAIN).pdf $(REBUTTAL).pdf

help:
	@echo "Available targets:"
	@echo "  make / make main  - Build main.pdf (pdflatex + bibtex + 2x pdflatex)"
	@echo "  make rebuttal     - Build rebuttal.pdf"
	@echo "  make quick        - Single pdflatex pass for main.tex"
	@echo "  make watch        - Continuous build using latexmk"
	@echo "  make clean        - Remove auxiliary build files"
	@echo "  make distclean    - Remove auxiliary files and generated PDFs"
