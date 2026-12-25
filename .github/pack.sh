#!/usr/bin/env bash
# Packs ./xMiner with its scripts, and checks that the program in the package works.
#
#   .github/pack.sh NAME VERSION
#
# creates dist/NAME.tar.gz (NAME.zip on Windows) with the folder xMiner-VERSION.
set -euo pipefail

name=$1
folder=xMiner-$2
cd "$(dirname "$0")/.."

fail() {
	echo "::error title=Package::$name: $*"
	exit 1
}

exe=xMiner archive=$name.tar.gz
if [ "$(uname -s)" != Linux ] && [ "$(uname -s)" != Darwin ]; then
	exe=xMiner.exe archive=$name.zip
fi
rm -rf dist
mkdir -p "dist/$folder" dist/unpacked
cat $exe > "dist/$folder/$exe"
chmod +x "dist/$folder/$exe"
cd dist

script() {
	if [ $exe = xMiner.exe ]; then
		printf 'xMiner.exe %s\r\npause\r\n' "$2" > "$folder/$1.bat"
	else
		printf '#!/bin/sh\n./xMiner %s\n' "$2" > "$folder/$1.sh"
		chmod +x "$folder/$1.sh"
	fi
}
script solo_mining '-pool=ws://127.0.0.1:8546'
script pool_mining '-user=username -pass=password -pool=wss://pool-address.com:port'
script opencl_info '-info -all'
script benchmark '-mock -all'

if [ $exe = xMiner.exe ]; then
	7z a -tzip "$archive" "$folder" > /dev/null
	7z x -ounpacked "$archive" > /dev/null
else
	sync
	tar -czf "$archive" "$folder"
	tar -xzf "$archive" -C unpacked
fi

# Only the unpacked program counts, because this is what people get
packed=unpacked/$folder/$exe
cmp "../$exe" "$packed" || fail "the program in the package is damaged"
"./$packed" -h || fail "the program in the package does not start"
if [ "$(uname -s)" = Darwin ]; then
	# Without MACOSX_DEPLOYMENT_TARGET, it only runs on the macOS version of this computer or later
	oldest=$(otool -l "$packed" | awk '$1 == "minos" || ($1 == "version" && old) { print $2; exit } /LC_VERSION_MIN_MACOSX/ { old = 1 }')
	echo "Oldest macOS: $oldest"
	[ "$oldest" = "${MACOSX_DEPLOYMENT_TARGET:-}" ] || fail "needs macOS $oldest instead of ${MACOSX_DEPLOYMENT_TARGET:-(not set)}"
fi
rm -rf "$folder" unpacked
echo "Created dist/$archive"
