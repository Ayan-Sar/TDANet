Makefile for TDANet documentation
==================================

build/html: source/*.rst source/conf.py
	sphinx-build -b html source build/html

clean:
	rm -rf build/

.PHONY: html clean

html:
	sphinx-build -b html source build/html
	@echo "Documentation built: build/html/index.html"
