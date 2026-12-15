# Linux release for distribution and the harness launcher. Never install an unchecked build.
TARGET := $(shell uname -m)-unknown-linux-musl
DIR := $(or $(CARGO_TARGET_DIR),target)
BIN := $(DIR)/$(TARGET)/release/connectome-web

.PHONY: release check-static
release:
	cargo build --release --locked --target $(TARGET) --target-dir "$(DIR)" -p connectome-web
	@mkdir -p "$(DIR)/release"
	@set -eu; out="$(DIR)/release/connectome-web"; tmp=$$(mktemp "$$out.XXXXXX"); \
	trap 'rm -f "$$tmp"' EXIT; \
	install -m755 "$(BIN)" "$$tmp"; \
	$(MAKE) check-static BIN="$$tmp"; \
	mv -f "$$tmp" "$$out"; echo "Static release: $$out"

check-static:
	@set -eu; info=$$(LC_ALL=C readelf -lW -d "$(BIN)"); \
	case "$$info" in *INTERP*|*NEEDED*) echo "Refusing dynamically linked $(BIN)" >&2; exit 1;; esac
