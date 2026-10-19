MAINDOC = memoria
FINALPDF = TFM_SANZTORNERO-XIMO.pdf
DOCS = $(wildcard *.tex secciones/*.tex tablas/*.tex algoritmos/*.tex figuras/*.tex)
DVIFILE = $(patsubst %,%.dvi,$(MAINDOC))
PSFILE = $(patsubst %,%.ps,$(MAINDOC))
PDFFILE = $(patsubst %,%.pdf,$(MAINDOC))
TEXCODE = $(patsubst code/%.cc, code/%.tex, $(wildcard code/*.cc))

all:  $(FINALPDF)

$(FINALPDF): $(PDFFILE)
	cp $(PDFFILE) $(FINALPDF)

$(DVIFILE): $(TEXCODE) ${DOCS}
$(PDFFILE): $(TEXCODE) ${DOCS}

code/%.tex: code/%.cc
	cpp2latex -h -s 0 -t 4 $< > code/$*.tex
	#lgrind -i -lc -t 4 $< > code/$*.tex

%.pdf: %.tex
	pdflatex --shell-escape -interaction=nonstopmode -halt-on-error $*
	makeglossaries $*
	bibtex $*
	pdflatex --shell-escape -interaction=nonstopmode -halt-on-error $*
	pdflatex --shell-escape -interaction=nonstopmode -halt-on-error $*

%.dvi: %.tex
	latex  $*
	bibtex $*
	latex  $*
	latex  $*

%.ps: %.dvi
	dvips $< -o $@

#%.pdf: %.ps
#	ps2pdf -dMaxSubsetPct=100 -dCompatibilityLevel=1.2 -dSubsetFonts=true -dEmbedAllFonts=true $<

clean:
	@rm -f *.bbl *.blg *.dvi *~ *.ps *.aux *.log *.pdf *.bak *.toc *.lof *.lot *.out
