#!/bin/zsh
# Build the stand-alone Cautious Giggle Mac app and its installer pack.
#
#   mac_app/build.sh            -> mac_app/dist/Cautious Giggle.app
#                                  mac_app/dist/Cautious-Giggle-<ver>.pkg   (installs to /Applications + Desktop shortcut)
#                                  mac_app/dist/Cautious-Giggle-<ver>.dmg   (app, installer, Applications link, read-me)
#   mac_app/build.sh install    also installs the app to ~/Applications and puts a shortcut on the Desktop
#
# The app runs this project folder (baked in as CGProjectRoot; on another Mac it asks for the folder once).
set -e
HERE="${0:A:h}"
ROOT="${HERE:h}"
VER="1.0.3"
BUILD="$(date +%Y%m%d%H%M)"
NAME="Cautious Giggle"
ID="com.cautiousgiggle.app"
OUT="$HERE/dist"
APP="$OUT/$NAME.app"
PY="$ROOT/.venv/bin/python"; [[ -x $PY ]] || PY=python3

print "▸ logo"
"$PY" "$HERE/make_logo.py" "$HERE/build" >/dev/null

print "▸ compile"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -O -target arm64-apple-macos13.0 "$HERE/CautiousGiggle.swift" -o "$HERE/build/CautiousGiggle-arm64" \
  -framework AppKit -framework WebKit
swiftc -O -target x86_64-apple-macos13.0 "$HERE/CautiousGiggle.swift" -o "$HERE/build/CautiousGiggle-x86_64" \
  -framework AppKit -framework WebKit
lipo -create "$HERE/build/CautiousGiggle-arm64" "$HERE/build/CautiousGiggle-x86_64" -output "$APP/Contents/MacOS/CautiousGiggle"
cp "$HERE/build/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
cp "$HERE/build/logo_1024.png" "$APP/Contents/Resources/logo.png"
cat > "$APP/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>$ID</string>
  <key>CFBundleExecutable</key><string>CautiousGiggle</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VER</string>
  <key>CFBundleVersion</key><string>$BUILD</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.finance</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>Cautious Giggle trading desk. Local use only.</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>CGProjectRoot</key><string>$ROOT</string>
</dict></plist>
PL
print -n "APPL????" > "$APP/Contents/PkgInfo"
codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || true

print "▸ installer package"
STAGE="$HERE/build/pkgroot"; SCRIPTS="$HERE/build/pkgscripts"
rm -rf "$STAGE" "$SCRIPTS"; mkdir -p "$STAGE/Applications" "$SCRIPTS"
ditto "$APP" "$STAGE/Applications/$NAME.app"
cat > "$SCRIPTS/postinstall" <<'SH'
#!/bin/zsh
# Desktop shortcut and the project location for the person installing (the installer itself runs as root).
U=$(stat -f%Su /dev/console)
[[ -z $U || $U == root ]] && exit 0
H=$(dscl . -read /Users/$U NFSHomeDirectory | awk '{print $2}')
APP="/Applications/Cautious Giggle.app"
L="$H/Desktop/Cautious Giggle"
[[ -L $L || ! -e $L ]] && { rm -f "$L"; ln -s "$APP" "$L"; chown -h "$U" "$L"; }
touch "$APP"
exit 0
SH
chmod +x "$SCRIPTS/postinstall"
pkgbuild --root "$STAGE" --scripts "$SCRIPTS" --identifier "$ID.pkg" --version "$VER" --install-location / \
  "$HERE/build/component.pkg" >/dev/null
cat > "$HERE/build/distribution.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>$NAME</title>
  <welcome file="welcome.html" mime-type="text/html"/>
  <conclusion file="conclusion.html" mime-type="text/html"/>
  <background file="logo.png" alignment="bottomleft" scaling="proportional"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64,x86_64"/>
  <domains enable_localSystem="true"/>
  <choices-outline><line choice="app"/></choices-outline>
  <choice id="app" title="$NAME"><pkg-ref id="$ID.pkg"/></choice>
  <pkg-ref id="$ID.pkg" version="$VER" onConclusion="none">component.pkg</pkg-ref>
</installer-gui-script>
XML
RES="$HERE/build/pkgres"; rm -rf "$RES"; mkdir -p "$RES"
cp "$HERE/build/logo_mark.png" "$RES/logo.png"
cat > "$RES/welcome.html" <<'H'
<html><body style="font-family:-apple-system;font-size:13px">
<h2>Cautious Giggle</h2>
<p>This installs the <b>Cautious Giggle</b> control panel in your Applications folder and puts a shortcut on your Desktop.</p>
<p>The app shows the live dashboard and lets you start and stop the trading bot. It never starts trading on its own.</p>
<p>It runs the bot from your <b>cautious-giggle</b> project folder. On a new Mac, run <b>Set Up</b> in that folder first
(it installs Python, the packages and your keys).</p>
</body></html>
H
cat > "$RES/conclusion.html" <<'H'
<html><body style="font-family:-apple-system;font-size:13px">
<h2>Ready</h2>
<p>Open <b>Cautious Giggle</b> from your Desktop or Applications. If the project lives on an external drive, plug it in first.</p>
</body></html>
H
PKG="$OUT/Cautious-Giggle-$VER.pkg"
productbuild --distribution "$HERE/build/distribution.xml" --resources "$RES" --package-path "$HERE/build" "$PKG" >/dev/null

print "▸ disk image"
DMGSRC="$HERE/build/dmg"; rm -rf "$DMGSRC"; mkdir -p "$DMGSRC"
ditto "$APP" "$DMGSRC/$NAME.app"
cp "$PKG" "$DMGSRC/Install $NAME.pkg"
ln -s /Applications "$DMGSRC/Applications"
cp "$HERE/build/AppIcon.icns" "$DMGSRC/.VolumeIcon.icns"
cat > "$DMGSRC/Read Me.txt" <<T
Cautious Giggle $VER

Install, either way:
  1. Double-click "Install $NAME.pkg" (installs to Applications and adds a Desktop shortcut), or
  2. Drag "$NAME" onto the Applications folder.

First time on this Mac: run "Set Up" inside the cautious-giggle project folder. It installs Python, the
packages, Ollama + Gemma, and asks for your Jev and Exness keys (saved only on this Mac).

Using it: the window shows the live dashboard. The toolbar shows whether the bot is running and on which
account (demo / live), with Start Bot and Stop Bot. Starting always asks first. Stopping leaves open
positions with their stop and target at the broker. The bot keeps running after you quit the app.

If the project folder is on an external drive, plug it in before opening the app. To point the app at
another folder: Cautious Giggle menu -> Change Project Folder.
T
DMG="$OUT/Cautious-Giggle-$VER.dmg"
rm -f "$DMG" "$HERE/build/rw.dmg"
hdiutil create -quiet -volname "$NAME" -srcfolder "$DMGSRC" -fs HFS+ -format UDRW "$HERE/build/rw.dmg"
MNT=$(hdiutil attach -nobrowse -noverify -noautoopen "$HERE/build/rw.dmg" | awk -F'\t' '/\/Volumes\//{print $NF}')
command -v SetFile >/dev/null && SetFile -a C "$MNT" 2>/dev/null || xcrun SetFile -a C "$MNT" 2>/dev/null || true
hdiutil detach -quiet "$MNT"
hdiutil convert -quiet "$HERE/build/rw.dmg" -format UDZO -o "$DMG"
rm -f "$HERE/build/rw.dmg"

if [[ $1 == install ]]; then
  print "▸ install for $USER"
  mkdir -p ~/Applications
  OLD=~/Applications/"$NAME.app"
  if [[ -d $OLD && -f $OLD/Contents/MacOS/applet ]]; then        # the earlier Chrome-window launcher: keep it
    rm -rf ~/Applications/"$NAME (browser launcher).app"
    mv "$OLD" ~/Applications/"$NAME (browser launcher).app"
  fi
  # Never delete or rewrite the bundle a running keeper was started from: macOS can kill a process whose app
  # files are replaced under it (2026-12-13: reinstalling while the bot ran took its keeper down, leaving the bot
  # with nobody to restart it). Move the old bundle aside instead; the running keeper keeps its own files.
  if [[ -d $OLD ]]; then
    ASIDE="$HERE/build/replaced"; mkdir -p "$ASIDE"
    find "$ASIDE" -maxdepth 1 -name "*.app" -mtime +7 -exec rm -rf {} + 2>/dev/null
    mv "$OLD" "$ASIDE/$NAME-$(date +%Y%m%d-%H%M%S).app"
  fi
  ditto "$APP" "$OLD"
  if pgrep -f "$NAME.app/Contents/MacOS/CautiousGiggle --keeper" >/dev/null; then
    print "  note: the bot's keeper is still the previous build; Stop Bot and Start Bot once to switch it over"
  fi
  for L in ~/Desktop/"$NAME.app" ~/Desktop/"$NAME"; do [[ -L $L ]] && rm -f "$L"; done
  ln -s "$OLD" ~/Desktop/"$NAME"
  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$OLD" 2>/dev/null || true
  touch "$OLD"
fi
print "✓ $APP\n✓ $PKG\n✓ $DMG"
