#!/bin/zsh
# Build the minimal Qwen4 test app for a device (iphoneos) and sign it; never installs anything.
# usage: tools/ios/build_app.sh OUT_DIR [PROFILE.mobileprovision]
#   1. zig lib dir with the iOS Io.Threaded fix, 2. zig-out/ios/libtfqwen4.a, 3. xcodegen + xcodebuild (unsigned),
#   4. codesign with the profile's team, the Apple Development identity and the app's entitlements. The
#   com.apple.developer.kernel.increased-memory-limit entitlement is signed in only when the profile grants it
#   (an explicit App ID with the Increased Memory Limit capability); a wildcard profile gets a build without it,
#   and the script says so.
set -eu
repo=${0:A:h:h:h}
out=${1:?OUT_DIR}; profile=${2:-}
zig=${ZIG:-$HOME/zig/zig-aarch64-macos-0.17.0/zig}
mkdir -p "$out"
"$repo/tools/ios/zig_lib_ios.sh" "$("$zig" env | sed -n 's/.*"lib_dir": "\(.*\)".*/\1/p;s/.*\.lib_dir = "\(.*\)".*/\1/p' | head -1)" "$out/zig-lib-ios" >/dev/null
(cd "$repo" && nice "$zig" build qwen4-app-lib -Dios-zig-lib="$out/zig-lib-ios")
(cd "$repo/tools/ios/TFQwen4Test" && xcodegen generate --quiet)
nice xcodebuild -quiet -project "$repo/tools/ios/TFQwen4Test/TFQwen4Test.xcodeproj" -scheme TFQwen4Test -configuration Release \
  -sdk iphoneos -destination 'generic/platform=iOS' -derivedDataPath "$out/dd" CODE_SIGNING_ALLOWED=NO build
app=$out/TFQwen4Test.app
ditto "$out/dd/Build/Products/Release-iphoneos/TFQwen4Test.app" "$app"
if [ -z "$profile" ]; then
  for p in "$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"/*.mobileprovision "$HOME/Library/MobileDevice/Provisioning Profiles"/*.mobileprovision(N); do
    security cms -D -i "$p" > "$out/profile.plist" 2>/dev/null || continue
    id=$(/usr/libexec/PlistBuddy -c 'Print Entitlements:application-identifier' "$out/profile.plist" || true)
    plat=$(/usr/libexec/PlistBuddy -c 'Print Platform:0' "$out/profile.plist" 2>/dev/null || true)
    dev=$(/usr/libexec/PlistBuddy -c 'Print Entitlements:get-task-allow' "$out/profile.plist" 2>/dev/null || echo false)
    case "$id" in *.com.thinkoff.tfqwen4test) profile=$p; break;; esac
    [ "$plat" = iOS ] && [ "$dev" = true ] && case "$id" in *.\*) profile=${profile:-$p};; esac
  done
fi
[ -n "$profile" ] || { echo "no iOS development profile found" >&2; exit 1; }
security cms -D -i "$profile" > "$out/profile.plist"
team=$(/usr/libexec/PlistBuddy -c 'Print TeamIdentifier:0' "$out/profile.plist")
cp "$profile" "$app/embedded.mobileprovision"
ent=$out/entitlements.plist
/usr/libexec/PlistBuddy -x -c "Add :application-identifier string $team.com.thinkoff.tfqwen4test" \
  -c "Add :com.apple.developer.team-identifier string $team" -c "Add :get-task-allow bool true" "$ent.tmp" >/dev/null
if /usr/libexec/PlistBuddy -c 'Print Entitlements:com.apple.developer.kernel.increased-memory-limit' "$out/profile.plist" >/dev/null 2>&1; then
  /usr/libexec/PlistBuddy -c 'Add :com.apple.developer.kernel.increased-memory-limit bool true' "$ent.tmp"
  echo "signing with com.apple.developer.kernel.increased-memory-limit"
else
  echo "WARNING: $(/usr/libexec/PlistBuddy -c 'Print Name' "$out/profile.plist") does not grant com.apple.developer.kernel.increased-memory-limit; signing without it" >&2
fi
mv "$ent.tmp" "$ent"
identity=$(security find-identity -v -p codesigning | awk -v t="$team" '/Apple Development/ {print $2; exit}')
codesign --force --sign "$identity" --entitlements "$ent" --generate-entitlement-der "$app"
codesign --verify --strict "$app"
codesign -d --entitlements - "$app"
echo "signed: $app"
echo "install (needs the owner's OK): xcrun devicectl device install app --device <DEVICE_UDID> '$app'"
