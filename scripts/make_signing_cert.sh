#!/bin/bash
# One-time: create a self-signed code-signing identity "VoxType Local Signing" in the
# login keychain, so rebuilt apps keep the same signature and macOS keeps the
# Accessibility / Microphone permissions. macOS may ask for your login password once.
set -euo pipefail
NAME="VoxType Local Signing"
if security find-certificate -c "$NAME" >/dev/null 2>&1; then echo "already exists"; exit 0; fi
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/cfg" <<CFG
[req]
distinguished_name=dn
x509_extensions=ext
prompt=no
[dn]
CN=$NAME
[ext]
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,codeSigning
basicConstraints=critical,CA:false
CFG
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$T/cfg" -keyout "$T/k.pem" -out "$T/c.pem" 2>/dev/null
openssl pkcs12 -export -legacy -inkey "$T/k.pem" -in "$T/c.pem" -out "$T/id.p12" -passout pass:voxtype 2>/dev/null \
  || openssl pkcs12 -export -inkey "$T/k.pem" -in "$T/c.pem" -out "$T/id.p12" -passout pass:voxtype
security import "$T/id.p12" -k ~/Library/Keychains/login.keychain-db -P voxtype -T /usr/bin/codesign
echo "created '$NAME'"
