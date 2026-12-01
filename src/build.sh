#!/bin/bash
set -e
cd "$(dirname "$0")"
npx esbuild src/app.js --bundle --minify --format=esm --outfile=site/app.js --log-level=warning
cp src/index.html site/index.html
mkdir -p site/libs/basis site/assets/basis
cp node_modules/three/examples/jsm/libs/basis/basis_transcoder.js node_modules/three/examples/jsm/libs/basis/basis_transcoder.wasm site/libs/basis/
cp node_modules/three/examples/jsm/libs/basis/basis_transcoder.js node_modules/three/examples/jsm/libs/basis/basis_transcoder.wasm site/assets/basis/
echo "built site/index.html $(wc -c < site/index.html) + app.js $(wc -c < site/app.js)"
