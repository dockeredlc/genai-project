#!/usr/bin/env bash
# Builds TA-WSP.app, a Mac window around the team UI, and installs it in ~/Applications so it opens from
# Spotlight, Launchpad or the Dock like any other app. Opening it starts the UI server; Quit stops it.
# Run once per Mac, and again after moving the project folder:
#
#   bash scripts/make_app.sh            # build and install
#   bash scripts/make_app.sh --dock     # ...and keep it in the Dock
#   bash scripts/make_app.sh --open     # ...and open it
#
# Needs macOS, the project's .venv (uv sync) and the Xcode command line tools (xcode-select --install).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd -P)
DOCK=0; OPEN=0
for a in "$@"; do
  case "$a" in
    --dock) DOCK=1 ;;
    --open) OPEN=1 ;;
    *) echo "unknown option $a (use --dock, --open)"; exit 2 ;;
  esac
done
[[ "$(uname)" == Darwin ]] || { echo "The app is for macOS. Elsewhere run: .venv/bin/tawsp ui"; exit 1; }
[[ -x .venv/bin/tawsp ]] || { echo "No .venv yet: run 'uv sync' first."; exit 1; }
command -v swiftc >/dev/null || { echo "Needs the Xcode command line tools: xcode-select --install"; exit 1; }

DEST="${TAWSP_APP_DIR:-$HOME/Applications}/TA-WSP.app"
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT
APP="$BUILD/TA-WSP.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

echo "building the app..."
swiftc -O -swift-version 5 -o "$APP/Contents/MacOS/TA-WSP" app/macos/TAWSP.swift -framework Cocoa -framework WebKit
swiftc -O -swift-version 5 -o "$BUILD/make_icon" app/macos/make_icon.swift -framework Cocoa
"$BUILD/make_icon" "$BUILD/icon.png"
ICONSET="$BUILD/AppIcon.iconset"
mkdir "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z "$s" "$s" "$BUILD/icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s * 2)) $((s * 2)) "$BUILD/icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

xml_repo=$(printf '%s' "$REPO" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>TA-WSP</string>
  <key>CFBundleDisplayName</key><string>TA-WSP</string>
  <key>CFBundleIdentifier</key><string>local.tawsp.ui</string>
  <key>CFBundleExecutable</key><string>TA-WSP</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>$(git rev-parse --short HEAD 2>/dev/null || echo 1)</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>NSHumanReadableCopyright</key><string>TA-WSP team UI for 10-423/623/723</string>
  <key>TAWSPRepo</key><string>$xml_repo</string>
</dict>
</plist>
EOF
codesign --force --sign - "$APP" >/dev/null 2>&1 || true

if pgrep -x TA-WSP >/dev/null; then  # quit the old copy properly, so it stops its server
  echo "quitting the running TA-WSP app..."
  osascript -e 'tell application id "local.tawsp.ui" to quit' >/dev/null 2>&1 || true
  for _ in $(seq 1 50); do pgrep -x TA-WSP >/dev/null || break; sleep 0.2; done
  OPEN=1
fi
mkdir -p "$(dirname "$DEST")"
[[ -d "$DEST" ]] && rm -rf "$DEST"
ditto "$APP" "$DEST"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$DEST" || true
mdimport "$DEST" >/dev/null 2>&1 || true
echo "installed: $DEST (project: $REPO)"

if [[ $DOCK == 1 ]]; then
  if defaults read com.apple.dock persistent-apps 2>/dev/null | grep -q "TA-WSP.app"; then
    echo "already in the Dock"
  else
    defaults write com.apple.dock persistent-apps -array-add "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>$DEST</string><key>_CFURLStringType</key><integer>0</integer></dict></dict></dict>"
    killall Dock
    echo "added to the Dock"
  fi
fi
[[ $OPEN == 1 ]] && open "$DEST"
exit 0
