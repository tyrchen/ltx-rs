build:
	@cargo build --workspace

build-release:
	@cargo build --workspace --release

info:
	@cargo run --release --bin ltfx -- info

download:
	@cargo run --release --bin ltfx -- download

serve:
	@cargo run --release --bin ltfx -- serve

bench:
	@cargo run --release --bin ltfx -- bench

bench-metal3:
	@cargo run --release --bin ltfx -- bench --metal3

check:
	@cargo check --workspace --all-targets

fmt:
	@cargo fmt --all

lint:
	@cargo fmt --all -- --check
	@cargo clippy --workspace --all-targets -- -D warnings

test:
	@cargo test --workspace

doc:
	@RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

ci: lint test doc

VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1)
RELEASE_TAG := v$(VERSION)
RELEASE_PKG := ltfx-$(RELEASE_TAG)-aarch64-apple-darwin
SIGN_IDENTITY ?= Developer ID Application: Tian Chen (P5YL2MWHJ8)

package-macos:
	@MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release --locked --bin ltfx
	@BIN_PATH=$$(cargo metadata --format-version=1 --no-deps | python3 -c "import json,sys,os; print(os.path.join(json.load(sys.stdin)['target_directory'], 'release', 'ltfx'))"); \
	ACTUAL_MINOS=$$(otool -l "$$BIN_PATH" | awk '/minos/{print $$2; exit}'); \
	echo "Built binary minos=$$ACTUAL_MINOS (target <= 14.0)"; \
	rm -rf "dist/$(RELEASE_PKG)" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"; \
	mkdir -p "dist/$(RELEASE_PKG)"; \
	cp "$$BIN_PATH" "dist/$(RELEASE_PKG)/ltfx"; \
	cp LICENSE.md README.md README.zh-CN.md "dist/$(RELEASE_PKG)/"; \
	chmod +x "dist/$(RELEASE_PKG)/ltfx"; \
	if [ -n "$(SIGN_IDENTITY)" ] && security find-identity -v -p codesigning 2>/dev/null | grep -Fq "$(SIGN_IDENTITY)"; then \
		echo "Signing dist/$(RELEASE_PKG)/ltfx with: $(SIGN_IDENTITY)"; \
		codesign --force --options runtime --timestamp --sign "$(SIGN_IDENTITY)" "dist/$(RELEASE_PKG)/ltfx"; \
		codesign --verify --deep --strict --verbose=2 "dist/$(RELEASE_PKG)/ltfx"; \
	fi; \
	(cd dist && COPYFILE_DISABLE=1 tar -czf "$(RELEASE_PKG).tar.gz" "$(RELEASE_PKG)" && shasum -a 256 "$(RELEASE_PKG).tar.gz" > "$(RELEASE_PKG).tar.gz.sha256"); \
	ls -lh "dist/$(RELEASE_PKG)/ltfx" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"

publish-release: package-macos
	@git diff --quiet || { echo "Working tree is dirty; commit changes before publishing a release." >&2; exit 1; }
	@git rev-parse "$(RELEASE_TAG)" >/dev/null 2>&1 && { echo "Tag $(RELEASE_TAG) already exists; bump version first." >&2; exit 1; } || true
	@git tag -a "$(RELEASE_TAG)" -m "Release $(RELEASE_TAG)"
	@git push origin "$(RELEASE_TAG)"
	@gh release create "$(RELEASE_TAG)" \
		"dist/$(RELEASE_PKG).tar.gz" \
		"dist/$(RELEASE_PKG).tar.gz.sha256" \
		--title "$(RELEASE_TAG)" \
		--generate-notes
	@gh api "repos/tyrchen/ltx-rs/releases?per_page=10" > docs/releases.json
	@echo "Published $(RELEASE_TAG) and refreshed docs/releases.json"

.PHONY: build build-release info download serve bench bench-metal3 check fmt lint test doc ci package-macos publish-release
