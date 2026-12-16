# ObsSplat documentation (VitePress). Requires Node.js >= 20.
# Sources live in source/, the static site is written to build/html and is
# published at https://docs.latrixlabs.com/obssplat/.
NPM ?= npm
# Directory served at /obssplat/ for `make publish` (CI: a gh-pages checkout).
SITE ?= build/site/obssplat
# release: v<major.minor>/ plus the site root; dev: dev/.
CHANNEL ?= release

.PHONY: help install html dev preview publish clean

help:
	@echo "make html     build the static site into build/html (fails on dead links)"
	@echo "make dev      live-reload server at http://localhost:5173/obssplat/"
	@echo "make preview  serve build/html locally"
	@echo "make publish  place this version in the versioned site tree (SITE=, CHANNEL=release|dev)"
	@echo "make clean    remove build output and caches"

node_modules: package.json package-lock.json
	$(NPM) ci
	@touch node_modules

install: node_modules

html: node_modules
	$(NPM) run build

dev: node_modules
	$(NPM) run dev

preview: node_modules
	$(NPM) run preview

publish: node_modules
	node scripts/publish.mjs $(CHANNEL) --site $(SITE)

clean:
	rm -rf build .vitepress/cache
