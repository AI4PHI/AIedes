# Compiling the manuscript and the Supporting Information

Everything needed is in this directory. Run:

```bash
cd paper
./build.sh          # both documents
./build.sh main     # manuscript only
./build.sh SI       # Supporting Information only
```

The script uses TeX Live 2024 (default `/usr/local/texlive/2024/bin/x86_64-linux`), which provides `xelatex`,
`bibtex` and `biber` 2.20. Override the location with `TEXBIN=/path/to/bin
./build.sh` if TeX Live moves.

Bibliographies: `main.tex` uses `bibtex` with `elsarticle-num`, so the sequence
is xelatex, bibtex, xelatex, xelatex. `SI.tex` uses `biblatex`, so the sequence
is xelatex, biber, xelatex, xelatex. The script runs both and then reports the
page count and the number of undefined-reference warnings per document.

The outputs are written to:

```text
paper/main.pdf
paper/SI.pdf
```

A clean run reports zero undefined references.

Tectonic (`tectonic --keep-logs main.tex`) also compiles `main.tex`, but not `SI.tex`
(its cached BibLaTeX needs Biber 2.17); use `./build.sh` for the SI.
